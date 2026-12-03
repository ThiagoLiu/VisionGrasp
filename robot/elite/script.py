"""脚本下发（艾利特控制器 30001 端口）。

控制器收到以 "def 名字():" 开头、"end" 结尾的文本就会执行（运动脚本）。
注意：新的 def 脚本会停掉正在执行的 def 脚本，所以一次抓放的整串动作要放在同一个脚本里。
另有 "sec 名字():" 脚本，可以和运动脚本同时运行，只能做 IO 等非运动操作。

30001 端口同时会不停推送机器人状态报文（二进制），我们不解析它（状态统一从 RTSI 读），
后台线程把它读掉丢弃，防止接收缓冲区堆满。
"""
from __future__ import annotations

import logging
import socket
import threading

log = logging.getLogger(__name__)


class ScriptError(Exception):
    """脚本下发失败。"""


def fmt_list(values) -> str:
    """数字列表 → 脚本里的列表文本，例如 [0.1,0.2,...]，保留 6 位小数。"""
    return "[" + ",".join(f"{float(v):.6f}" for v in values) + "]"


def build_program(name: str, lines: list[str], secondary: bool = False) -> str:
    """把若干行脚本指令包装成一个完整脚本。

    secondary=True 生成 sec 脚本（只能做 IO，不打断正在运行的运动脚本）。
    """
    head = "sec" if secondary else "def"
    body = "\n".join("  " + ln for ln in lines)
    return f"{head} {name}():\n{body}\nend\n"


class ScriptClient:
    PORT = 30001

    def __init__(self, host: str, port: int = PORT, timeout: float = 3.0):
        self.host, self.port, self.timeout = host, port, timeout
        self.sock: socket.socket | None = None
        self._lock = threading.Lock()
        self._drain_thread: threading.Thread | None = None
        self.alive = False      # 连接是否正常（控制器断开 30001 时后台线程把它置为 False）

    def connect(self) -> None:
        self.sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
        self.alive = True
        self._drain_thread = threading.Thread(target=self._drain, daemon=True, name="primary-drain")
        self._drain_thread.start()

    def close(self) -> None:
        if self.sock:
            sock, self.sock = self.sock, None
            sock.close()

    def send(self, program: str) -> None:
        """下发一个完整脚本（用 build_program 生成）。连接断了会自动重连一次再发。"""
        log.info("下发脚本: %s", " | ".join(ln.strip() for ln in program.strip().splitlines()))
        with self._lock:
            if self.sock is None:
                raise ScriptError("30001 端口未连接")
            for attempt in (1, 2):
                try:
                    if not self.alive:          # 控制器断开过：先重连
                        self.close()
                        self.connect()
                        log.warning("30001 端口已重连")
                    self.sock.sendall(program.encode())
                    return
                except OSError as e:
                    self.alive = False
                    if attempt == 2:
                        raise ScriptError(f"脚本下发失败: {e}") from e
                    log.warning("脚本下发失败，重连后再试一次: %s", e)

    def _drain(self) -> None:
        """读掉 30001 推送的状态报文。"""
        sock = self.sock
        sock.settimeout(None)
        try:
            while self.sock is sock and sock.recv(65536):
                pass
        except OSError:
            pass
        if self.sock is sock:       # 不是我们自己关的：控制器断开了
            self.alive = False
            log.warning("控制器断开了 30001 端口")
