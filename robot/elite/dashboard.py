"""Dashboard 客户端（艾利特控制器 29999 端口）：用文本命令上电、松闸、查询状态。

协议很简单：发送一行命令（以换行结尾），控制器回一行文本。
命令和回复格式见《EliRobot Dashboard Tutorial Ver2.16.1》（ref/elite/）。
"""
from __future__ import annotations

import logging
import re
import socket
import threading
import time


log = logging.getLogger(__name__)


class DashboardError(Exception):
    """Dashboard 命令失败（连接失败、回复不符合预期等）。"""


class DashboardClient:
    PORT = 29999

    def __init__(self, host: str, port: int = PORT, timeout: float = 3.0):
        self.host, self.port, self.timeout = host, port, timeout
        self.sock: socket.socket | None = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ 连接
    def connect(self) -> None:
        self.sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
        # 连接成功后控制器可能先发一行欢迎语，读掉以免和后面的回复错位
        self.sock.settimeout(0.5)
        try:
            self.sock.recv(4096)
        except socket.timeout:
            pass
        self.sock.settimeout(self.timeout)

    def close(self) -> None:
        if self.sock:
            try:
                self.sock.sendall(b"quit\n")
            except OSError:
                pass
            self.sock.close()
            self.sock = None

    # ------------------------------------------------------------------ 基础收发
    def command(self, cmd: str) -> str:
        """发送一条命令，返回控制器的回复（去掉首尾空白）。"""
        if not self.sock:
            raise DashboardError("Dashboard 未连接")
        with self._lock:
            self.sock.sendall((cmd + "\n").encode())
            data = b""
            while not data.endswith(b"\n"):
                chunk = self.sock.recv(4096)
                if not chunk:
                    raise DashboardError("控制器断开了 Dashboard 连接")
                data += chunk
        reply = data.decode(errors="replace").strip()
        log.debug("Dashboard %s → %s", cmd, reply)
        return reply

    def _expect(self, cmd: str, pattern: str) -> str:
        """发送命令，并检查回复是否匹配正则 pattern，不匹配抛出异常。"""
        reply = self.command(cmd)
        if not re.search(pattern, reply):
            raise DashboardError(f"命令 {cmd!r} 失败，控制器回复: {reply}")
        return reply

    # ------------------------------------------------------------------ 常用命令
    def echo(self) -> bool:
        """连通性测试，正常回复 "Hello ELITE ROBOTS."。"""
        return "Hello" in self.command("echo")

    def version(self) -> str:
        """控制器软件版本。"""
        return self.command("version")

    def robot_mode(self) -> str:
        """机器人模式，例如 POWER_OFF / IDLE / RUNNING。"""
        return self.command("robotMode").split(":")[-1].strip()

    def safety_mode(self) -> str:
        """安全状态，例如 NORMAL / PROTECTIVE_STOP。"""
        return self.command("safety -s").split(":")[-1].strip()

    def is_remote(self) -> bool:
        """是否处于远程控制模式（远程模式下才能用 30001 端口下发运动脚本）。"""
        return self.command("remoteControl -s").upper().startswith("REMOTE")

    def power_on(self, timeout: float = 30.0) -> None:
        """上电，等到机器人模式变为 IDLE 或 RUNNING。"""
        self._expect("robotControl -on", r"Powering on")
        self._wait_mode(("IDLE", "RUNNING"), timeout)

    def power_off(self, timeout: float = 30.0) -> None:
        self._expect("robotControl -off", r"Powering off")
        self._wait_mode(("POWER_OFF",), timeout)

    def brake_release(self, timeout: float = 30.0) -> None:
        """松开抱闸，等到机器人模式变为 RUNNING。"""
        self._expect("brakeRelease", r"Brake (Releasing|is released)")
        self._wait_mode(("RUNNING",), timeout)

    def unlock_protective_stop(self) -> None:
        """解除保护停止。"""
        self._expect("unlockProtectiveStop", r"Protective stop unlocking")

    def close_safety_dialog(self) -> None:
        """关闭示教器上的安全弹窗。"""
        self.command("closeSafetyDialog")

    def set_speed(self, percent: int) -> None:
        """设置全局速度百分比（1~100）。"""
        self.command(f"speed -v {int(percent)}")

    def _wait_mode(self, modes: tuple[str, ...], timeout: float) -> None:
        end = time.time() + timeout
        while time.time() < end:
            if self.robot_mode() in modes:
                return
            time.sleep(0.5)
        raise DashboardError(f"等待机器人模式 {modes} 超时，当前: {self.robot_mode()}")
