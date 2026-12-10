"""假的 MVlite gRPC 服务端，测试 vision/matching/mvlite.py、没有 MVlite 时试界面用。
也是 MVlite 那边实现服务端的参考（接口见 vision/matching/mvlite.proto）。

测试里：FakeMVlite(frame, parts) 起在随机端口，Detect 返回这一帧点云和给定的工件。
单独运行：拿录好的现场数据用自研识别算出工件和抓取点（工件库里的），模拟 MVlite 返回：
    python sim/fake_mvlite.py                          # 监听 50051，用 data/scenes/1/1.npz
    python sim/fake_mvlite.py data/scenes/3/3.npz
"""
from __future__ import annotations

import sys
from concurrent import futures
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import grpc  # noqa: E402

from vision.matching import mvlite_pb2 as pb  # noqa: E402
from vision.matching import mvlite_pb2_grpc as pb_grpc  # noqa: E402

CHUNK = 100_000          # 每条消息最多带多少个点（100000 × 12 字节 = 1.2 MB，低于 gRPC 默认 4 MB）


def pose_msg(T: np.ndarray) -> pb.Pose:
    return pb.Pose(m=np.asarray(T, float).ravel().tolist())


class _Servicer(pb_grpc.MVliteServicer):
    def __init__(self, owner: "FakeMVlite"):
        self.o = owner

    def Ping(self, request, context):
        return pb.PingReply(name="FakeMVlite", version="1.0")

    def Detect(self, request, context):
        o = self.o
        o.requests.append(request)
        if o.error:
            yield pb.DetectReply(error_code=o.error[0], error_message=o.error[1])
            return
        frame, parts = o.source()
        pts = frame.points
        organized = pts.ndim == 3 and pts.shape[0] > 1
        h, w = (pts.shape[:2] if organized else (0, 0))
        flat = pts.reshape(-1, 3).astype("<f4")
        if not organized:
            flat = flat[np.isfinite(flat).all(1)]
        if request.max_parts:
            parts = parts[:request.max_parts]
        image = b""
        if frame.color is not None and organized:
            import cv2
            image = cv2.imencode(".jpg", frame.color)[1].tobytes()
        n = max(1, -(-len(flat) // CHUNK))
        for i in range(n):
            r = pb.DetectReply(points=flat[i * CHUNK:(i + 1) * CHUNK].tobytes())
            if i == 0:
                r.width, r.height, r.image, r.frame = w, h, image, o.frame
            if i == n - 1:
                r.parts.extend(parts)          # 工件放在最后一条（放哪一条都行，客户端会拼起来）
            yield r


class FakeMVlite:
    """frame：vision.camera.base.Frame；parts：[pb.Part]，或 source() 函数返回 (frame, parts)。"""

    def __init__(self, frame=None, parts=(), port: int = 0, frame_name: str = "camera", source=None):
        self.source = source or (lambda: (frame, list(parts)))
        self.frame = frame_name
        self.error: tuple[int, str] | None = None      # 设成 (错误码, 说明) 时 Detect 返回失败
        self.requests: list = []
        self.server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
        pb_grpc.add_MVliteServicer_to_server(_Servicer(self), self.server)
        self.port = self.server.add_insecure_port(f"127.0.0.1:{port}")
        self.server.start()

    def close(self) -> None:
        self.server.stop(0)


def part_msg(name: str, side: str, score: float, pose: np.ndarray, grasps, points=None, visible: float = 0) -> pb.Part:
    """组一个工件消息。grasps：[4x4]，按优先顺序。"""
    p = pb.Part(name=name, side=side, score=score, pose=pose_msg(pose), visible=visible)
    p.grasps.extend(pb.Grasp(pose=pose_msg(g)) for g in grasps)
    if points is not None:
        p.points = np.asarray(points, "<f4").tobytes()
    return p


def _scene_source(path: str):
    """单独运行时：读录好的一帧，用自研识别 + 工件库抓取点算出工件（相机坐标系）。"""
    from vision.camera.base import Frame
    from vision.matching.own import OwnMatcher
    from vision import pick
    frame = Frame.load(path)

    def source():
        res = OwnMatcher().match(frame)
        tgs = pick.targets(res, np.eye(4), max_tilt_deg=180)     # 单位矩阵：抓取位姿留在相机坐标系
        parts = [part_msg(r.extra.get("name", ""), r.side, r.score, r.pose, tg.poses, r.extra.get("points"),
                          r.extra.get("visible", 0)) for r, tg in zip(res, tgs)]
        print(f"识别到 {len(parts)} 个工件，发回去")
        return frame, parts
    return source


if __name__ == "__main__":
    import time
    scene = sys.argv[1] if len(sys.argv) > 1 else "data/scenes/1/1.npz"
    srv = FakeMVlite(port=50051, source=_scene_source(scene))
    print(f"假 MVlite 已启动：127.0.0.1:{srv.port}，场景 {scene}（Ctrl+C 退出）")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        srv.close()
