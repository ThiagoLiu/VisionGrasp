"""假的 Mech-Vision 标准接口服务端（TCP、ASCII），测试 vision/matching/mechvision.py 用。

报文格式照 Mech-Vision 2.2.1 通讯组件源码：回复 = 命令,状态码,数据...，以 \\r 结尾；
102 每包最多 max_per_send 个位姿，没发完时完成标志为 0。

单独运行可以在没有 Mech-Vision 的电脑上试界面：
    python sim/fake_mechvision.py            # 监听 127.0.0.1:50000，每次识别返回 3 个工件
"""
from __future__ import annotations

import socket
import threading


class FakeMechVision:
    def __init__(self, poses=None, port: int = 0, max_per_send: int = 20, project: int = 1):
        # poses: [(x, y, z, a, b, c, 标签)]，毫米、度，就是 Mech-Vision 发出的样子
        self.poses = list(poses if poses is not None else [
            (500, 100, 50, 180, 0, 30, 1), (450, -80, 60, 180, 0, -45, 2), (600, 0, 45, 170, 5, 90, 1)])
        self.max_per_send, self.project = max_per_send, project
        self.error_on_run = 0          # 非 0 时 101 回这个错误码
        self.recipe = 0
        self.received: list[str] = []
        self.srv = socket.create_server(("127.0.0.1", port))
        self.port = self.srv.getsockname()[1]
        self._pending: list = []
        threading.Thread(target=self._serve, daemon=True).start()

    def close(self) -> None:
        self.srv.close()

    def _serve(self) -> None:
        while True:
            try:
                conn, _ = self.srv.accept()
            except OSError:
                return
            threading.Thread(target=self._client, args=(conn,), daemon=True).start()

    def _client(self, conn: socket.socket) -> None:
        buf = b""
        with conn:
            while True:
                try:
                    data = conn.recv(4096)
                except OSError:
                    return
                if not data:
                    return
                buf += data
                while b"\r" in buf:
                    line, buf = buf.split(b"\r", 1)
                    conn.sendall(self._handle(line.decode()) + b"\r")

    def _handle(self, line: str) -> bytes:
        self.received.append(line)
        f = [int(float(x)) for x in line.strip(",").split(",")]
        cmd = f[0]
        if cmd in (101, 102, 103) and f[1] != self.project:
            return f"{cmd},1011".encode()
        if cmd == 101:
            if self.error_on_run:
                return f"101,{self.error_on_run}".encode()
            self._pending = list(self.poses)
            return b"101,1102"
        if cmd == 102:
            if not self._pending:
                return b"102,1002"
            part, self._pending = self._pending[:self.max_per_send], self._pending[self.max_per_send:]
            done = 0 if self._pending else 1
            vals = []
            for p in part:
                vals += [f"{v:.4f}" for v in p[:6]] + [str(p[6]), "0"]
            return ",".join(["102", "1100", str(done), str(len(part)), "0", *vals]).encode()
        if cmd == 103:
            self.recipe = f[2]
            return b"103,1107"
        return f"{cmd},1005".encode()


if __name__ == "__main__":
    s = FakeMechVision(port=50000)
    print(f"假 Mech-Vision 标准接口在 127.0.0.1:{s.port}，Ctrl+C 退出")
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        s.close()
