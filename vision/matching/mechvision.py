"""Mech-Vision 识别：通过 Mech-Vision 的“标准接口”（TCP 服务端，ASCII 格式）触发识别、取结果。

为什么不用 mmind_vision（Mech-Vision SDK）：本机实测，当前授权不含 SDK 功能（特征码 2002），
SDK 的所有调用都返回 CV-E0109。标准接口是 Mech-Vision 自带的机器人通讯方式，不需要 SDK 授权，
只用标准库 socket，和机械臂通讯的做法一样。

Mech-Vision 里要做的设置（一次）：
1. 打开方案（例如“3D 工件识别（区分正反面）”），确认能正常出结果
2. 机器人通讯配置：选“标准接口”，机器人型号选艾利特（欧拉角为 sxyz，和我们一致），
   协议 TCP 服务端、ASCII、端口 50000（和 config 的 matcher.mechvision.port 一致）
3. 手眼标定：在 Mech-Vision 里做眼在手外标定，输出的位姿才是机械臂基座坐标系
4. “输出”步骤里把正 / 反面映射成数字标签（例如 正=1、反=2），和 config 的 front_label / back_label 一致

协议（来自 Mech-Vision 2.2.1 通讯组件源码 interface/interfaces.py、dispatcher.py）：
    发送 101,工程号,0,0          → 回复 101,1102                 （触发识别；0 = 要全部位姿，0 = 不传机械臂位姿）
    发送 102,工程号              → 回复 102,1100,完成标志,本包个数,0,x,y,z,a,b,c,标签,工具号,...
                                   完成标志为 0 时还有剩下的位姿，再发一次 102
    发送 103,工程号,参数配方号   → 回复 103,1107                 （切换参数配方，换型用）
    出错时回复 命令,错误码（例如 102,1002 = 没有识别结果）
    位姿单位毫米、度；姿态是 sxyz 欧拉角，即 R = Rz(c)·Ry(b)·Rx(a)，和 robot/kinematics.rpy_to_matrix 相同。
    Mech-Vision 发出前把位姿绕自身 X 轴转了 180°（让 Z 轴朝下对着工件，方便直接给机械臂用），
    这里转回来得到工件位姿（Z 轴朝外），原样的位姿放在 extra["tcp_pose"]。
"""
from __future__ import annotations

import socket
import time

import numpy as np

from robot.kinematics import rpy_to_matrix
from vision.matching.base import Match, MatchError, Matcher

CMD_RUN, CMD_GET, CMD_RECIPE = 101, 102, 103
OK_TRIGGERED, OK_POSES, OK_RECIPE = 1102, 1100, 1107

# 常见错误码（完整列表见通讯组件 interface/messages.py）
ERRORS = {
    1001: "Mech-Vision 工程没有注册：确认 Mech-Vision 已打开方案，并且工程勾选了“自动加载”",
    1002: "没有识别结果（料框里没找到工件，或得分都低于阈值）",
    1003: "ROI 里没有点云：检查 Mech-Vision 工程里的 ROI 和相机",
    1005: "参数错误",
    1007: "Mech-Vision 还在计算中",
    1010: "位姿个数和标签个数不一致：检查“输出”步骤的标签端口",
    1011: "工程编号不存在：检查 config 里的 matcher.mechvision.project",
    1012: "参数配方编号超出范围",
    1013: "工程没有设置参数配方",
    1015: "Mech-Vision 工程运行出错，请在 Mech-Vision 里查看日志",
    1016: "“输出”步骤的端口类型不对：要输出位姿（poses），不是路径",
    1017: "标签不是数字：在“输出”步骤里把正 / 反面映射成数字标签",
    1019: "Mech-Vision 运行超时",
    1020: "工程还没运行过：先发识别命令",
    1023: "Mech-Vision 连接相机失败",
    1025: "虚拟相机数据有误",
    1047: "等待拍照超时",
}


def flip_x(t: np.ndarray) -> np.ndarray:
    """位姿绕自身 X 轴转 180°（Mech-Vision 的 object2tcp / tcp2object，自己就是自己的逆）。"""
    return t @ np.diag([1.0, -1.0, -1.0, 1.0])


def pose_from_mm_deg(v) -> np.ndarray:
    """[x, y, z（毫米）, a, b, c（度，sxyz）] → 4x4（米）。"""
    t = np.eye(4)
    t[:3, :3] = rpy_to_matrix(np.radians(v[3:6]))
    t[:3, 3] = np.asarray(v[:3], float) / 1000
    return t


class MechVisionMatcher(Matcher):
    name = "Mech-Vision"
    needs_frame = False          # Mech-Vision 自己控制相机拍照

    def __init__(self, host: str = "127.0.0.1", port: int = 50000, project: int = 1,
                 timeout: float = 30.0, front_label: int = 1, back_label: int = 2):
        self.host, self.port, self.project, self.timeout = host, int(port), int(project), float(timeout)
        self.labels = {int(front_label): "正", int(back_label): "反"}
        self.sock: socket.socket | None = None
        self._buf = b""

    @classmethod
    def from_config(cls) -> "MechVisionMatcher":
        from app.config import cfg
        c = (cfg.get("matcher") or {}).get("mechvision") or {}
        return cls(c.get("host", "127.0.0.1"), c.get("port", 50000), c.get("project", 1),
                   c.get("timeout_s", 30), c.get("front_label", 1), c.get("back_label", 2))

    # ------------------------------------------------------------------ 连接
    def connect(self) -> None:
        if self.sock:
            return
        try:
            self.sock = socket.create_connection((self.host, self.port), timeout=3)
        except OSError as e:
            raise MatchError(f"连不上 Mech-Vision 标准接口 {self.host}:{self.port}（{e}）。\n"
                             "请确认：Mech-Vision 已打开方案；机器人通讯配置选了“标准接口、TCP 服务端、ASCII”，"
                             "端口一致；通讯已启动。") from None
        self.sock.settimeout(self.timeout)
        self._buf = b""

    def close(self) -> None:
        if self.sock:
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None

    # ------------------------------------------------------------------ 收发
    def _request(self, *fields) -> list[str]:
        """发一条命令，返回回复按逗号拆开的各项（第 0 项是命令号，第 1 项是状态码）。"""
        self.connect()
        try:
            self.sock.sendall((",".join(str(f) for f in fields) + "\r").encode())
            while b"\r" not in self._buf:
                chunk = self.sock.recv(65536)
                if not chunk:
                    raise MatchError("Mech-Vision 断开了连接")
                self._buf += chunk
        except socket.timeout:
            self.close()
            raise MatchError(f"Mech-Vision 在 {self.timeout:.0f} 秒内没有回复") from None
        except OSError as e:
            self.close()
            raise MatchError(f"和 Mech-Vision 通讯出错：{e}") from None
        line, self._buf = self._buf.split(b"\r", 1)
        items = [s.strip() for s in line.decode(errors="replace").strip(", \n\x00").split(",")]
        if len(items) < 2 or not items[1].lstrip("-").isdigit():
            raise MatchError(f"Mech-Vision 回复格式不对：{line!r}")
        if int(items[0]) != fields[0]:
            raise MatchError(f"Mech-Vision 回复的命令号不对：发 {fields[0]}，回 {items[0]}")
        return items

    @staticmethod
    def _check(items: list[str], ok: int) -> None:
        code = int(items[1])
        if code != ok:
            raise MatchError(f"Mech-Vision 错误 {code}：{ERRORS.get(code, '见 Mech-Vision 日志')}")

    # ------------------------------------------------------------------ 功能
    def set_recipe(self, recipe: int) -> None:
        """切换 Mech-Vision 工程的参数配方（每种工件一个配方，换型时用）。"""
        self._check(self._request(CMD_RECIPE, self.project, int(recipe)), OK_RECIPE)

    def match(self, frame=None, part_id: str = "") -> list[Match]:
        """触发 Mech-Vision 拍照识别，取回全部位姿。frame 不用（Mech-Vision 自己拍照）。"""
        t0 = time.perf_counter()
        self._check(self._request(CMD_RUN, self.project, 0, 0), OK_TRIGGERED)
        out: list[Match] = []
        while True:
            items = self._request(CMD_GET, self.project)
            if int(items[1]) == 1002:            # 没有识别结果 = 料框里没找到，不算错误
                break
            self._check(items, OK_POSES)
            done, n = int(items[2]), int(items[3])
            vals = [float(s) for s in items[5:]]
            if len(vals) < n * 8:
                raise MatchError(f"Mech-Vision 位姿数据不完整：说有 {n} 个，只收到 {len(vals) // 8} 个")
            for i in range(n):
                v = vals[i * 8:(i + 1) * 8]
                tcp = pose_from_mm_deg(v[:6])
                label = int(v[6])
                out.append(Match(pose=flip_x(tcp), side=self.labels.get(label, ""), label=label,
                                 frame="base", extra={"tcp_pose": tcp, "tool": int(v[7]), "raw": v[:6]}))
            if done or n == 0:
                break
        for m in out:
            m.extra["seconds"] = time.perf_counter() - t0
        return out
