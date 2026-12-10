"""MVlite 识别：通过 gRPC 请求 MVlite（我们自己的视觉软件），它拍照、识别，返回点云和工件的抓取点。

接口定义在 vision/matching/mvlite.proto（两边共用一份），mvlite_pb2*.py 是由它生成的代码，改了 .proto 要重新生成：
    python -m grpc_tools.protoc -I. --python_out=. --grpc_python_out=. vision/matching/mvlite.proto

一次识别：调用 Detect（流式返回）→ 把各条消息里的点云片段、工件拼起来 →
    点云做成 Frame（match() 之后放在 self.frame，主界面显示它），
    工件做成 Match：pose = 工件位姿，extra["grasps"] = 抓取位姿列表（4x4，和 pose 同一坐标系），
    extra["points"] = 工件模型点（相机坐标系，有的话叠加显示）。
抓取点由 MVlite 给，不用我们工件库里的抓取点（vision/pick.py）。

配置 config 的 matcher.mvlite：host、port（默认 50051）、timeout_s。
"""
from __future__ import annotations

import numpy as np

from app.config import cfg
from vision.camera.base import Frame
from vision.matching.base import Match, MatchError, Matcher

MAX_MESSAGE = 64 * 1024 * 1024      # 单条消息最大 64 MB（gRPC 默认 4 MB；MVlite 一般会分块发）


def _matrix(pose) -> np.ndarray:
    m = np.asarray(pose.m, dtype=float)
    if m.size != 16:
        raise MatchError(f"MVlite 发来的位姿不是 16 个数（{m.size} 个）")
    return m.reshape(4, 4)


def _xyz(data: bytes) -> np.ndarray:
    return np.frombuffer(data, dtype="<f4").reshape(-1, 3)


class MVliteMatcher(Matcher):
    name = "MVlite"
    needs_frame = False         # MVlite 自己拍照，点云随结果一起发回来

    def __init__(self, host: str = "127.0.0.1", port: int = 50051, timeout_s: float = 30):
        self.host, self.port, self.timeout = host, int(port), float(timeout_s)
        self.frame: Frame | None = None
        self.channel = None

    @classmethod
    def from_config(cls) -> "MVliteMatcher":
        c = (cfg.get("matcher") or {}).get("mvlite") or {}
        return cls(c.get("host", "127.0.0.1"), c.get("port", 50051), c.get("timeout_s", 30))

    def _stub(self):
        import grpc
        from vision.matching import mvlite_pb2_grpc
        if self.channel is None:
            self.channel = grpc.insecure_channel(f"{self.host}:{self.port}", options=[
                ("grpc.max_receive_message_length", MAX_MESSAGE), ("grpc.max_send_message_length", MAX_MESSAGE)])
        return mvlite_pb2_grpc.MVliteStub(self.channel)

    def close(self) -> None:
        if self.channel is not None:
            self.channel.close()
            self.channel = None

    def _error(self, e, connecting: bool = False) -> MatchError:
        import grpc
        code = e.code()
        if code == grpc.StatusCode.UNAVAILABLE or (code == grpc.StatusCode.DEADLINE_EXCEEDED and connecting):
            return MatchError(f"连不上 MVlite {self.host}:{self.port}：确认 MVlite 已打开、IP 和端口正确（视觉页“MVlite 设置…”）")
        if code == grpc.StatusCode.DEADLINE_EXCEEDED:
            return MatchError(f"MVlite {self.timeout:.0f} 秒内没有返回识别结果")
        if code == grpc.StatusCode.UNIMPLEMENTED:
            return MatchError("MVlite 没有实现这个接口：两边的 mvlite.proto 版本不一致？")
        return MatchError(f"MVlite 通讯出错：{code.name} {e.details()}")

    def ping(self) -> str:
        """连接测试，返回 "名称 版本"。"""
        import grpc
        from vision.matching import mvlite_pb2
        try:
            r = self._stub().Ping(mvlite_pb2.PingRequest(), timeout=3)
        except grpc.RpcError as e:
            raise self._error(e, connecting=True) from None
        return f"{r.name} {r.version}".strip()

    def match(self, frame=None, part_id: str = "") -> list[Match]:
        import grpc
        from vision import parts
        from vision.matching import mvlite_pb2
        part = ""
        if part_id:
            part = parts.get_part(part_id).name
        count = int((cfg.get("matcher") or {}).get("count", 5))
        req = mvlite_pb2.DetectRequest(part=part, max_parts=count)
        self.ping()             # 先确认连得上（3 秒），否则连不上时 gRPC 会一直重连到识别超时（30 秒）才报错
        chunks, items, head = [], [], None
        try:
            for r in self._stub().Detect(req, timeout=self.timeout):
                if r.error_code:
                    raise MatchError(f"MVlite 识别失败（错误码 {r.error_code}）：{r.error_message or '没有说明'}")
                if head is None:
                    head = r
                if r.points:
                    chunks.append(r.points)
                items.extend(r.parts)
        except grpc.RpcError as e:
            raise self._error(e) from None
        if head is None:
            raise MatchError("MVlite 没有返回任何数据")
        self.frame = self._make_frame(b"".join(chunks), head.width, head.height, head.image)
        where = head.frame or "camera"
        if where not in ("camera", "base"):
            raise MatchError(f"MVlite 发来的坐标系 frame = “{where}”，只认 camera / base")
        return [self._make_match(p, where) for p in items]

    @staticmethod
    def _make_frame(data: bytes, width: int, height: int, image: bytes) -> Frame | None:
        if len(data) % 12:
            raise MatchError(f"MVlite 发来的点云字节数 {len(data)} 不是 12 的倍数（每个点 3 个 float32）")
        pts = _xyz(data)
        if not len(pts):
            return None
        pts = pts.reshape(height, width, 3) if width * height == len(pts) and width > 0 else pts.reshape(1, -1, 3)
        color = None
        if image:
            import cv2
            color = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
        return Frame(color=color, points=np.ascontiguousarray(pts, dtype=np.float32))

    @staticmethod
    def _make_match(p, where: str) -> Match:
        extra = {"name": p.name, "grasps": [_matrix(g.pose) for g in p.grasps],
                 "grasp_scores": [float(g.score) for g in p.grasps]}
        if p.visible > 0:
            extra["visible"] = float(p.visible)
        if p.points:
            pts = _xyz(p.points).astype(float)
            if where == "base":         # 主界面按相机坐标系叠加模型点，基座坐标系的换回相机坐标系
                from vision import calib
                T = np.linalg.inv(calib.camera_to_base())
                pts = pts @ T[:3, :3].T + T[:3, 3]
            extra["points"] = pts
        return Match(pose=_matrix(p.pose), side=p.side, score=float(p.score), frame=where, extra=extra)
