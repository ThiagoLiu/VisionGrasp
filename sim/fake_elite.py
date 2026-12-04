"""假的艾利特控制器：在本机开 29999 / 30001 / 30004 三个端口，按同样的协议应答。

用途：没有真机时，验证 robot/elite 里的通讯代码，以及运行 tools/test_robot.py。
内部用 SimRobot 模拟关节运动。它只实现了本项目用到的那部分协议，不代表真实控制器的全部行为。

单独运行:  python -m sim.fake_elite        （然后 test_robot.py 连 127.0.0.1）
"""
from __future__ import annotations

import socket
import socketserver
import struct
import threading
import time

from robot.elite import rtsi as R
from sim.sim_robot import SimRobot

# 假控制器支持的 RTSI 变量及类型
VAR_TYPES = {
    "timestamp": "DOUBLE", "actual_joint_positions": "VECTOR6D", "actual_joint_speeds": "VECTOR6D",
    "actual_TCP_pose": "VECTOR6D", "robot_mode": "INT32", "safety_status": "INT32",
    "actual_digital_input_bits": "UINT32", "actual_digital_output_bits": "UINT32",
    "output_int_register0": "INT32",
    "standard_digital_output_mask": "UINT16", "standard_digital_output": "UINT16",
    "tool_digital_output_mask": "UINT8", "tool_digital_output": "UINT8",
}


class FakeElite:
    def __init__(self, host: str = "127.0.0.1", ports=(29999, 30001, 30004)):
        self.robot = SimRobot()
        self.robot.connect()
        self.register0 = 0
        self._program = 0       # 第几个 def 脚本：新的 def 脚本会停掉正在执行的那个（和真控制器一样）
        self.remote = True
        self.host = host
        self.ports = ports
        self._servers: list[socketserver.ThreadingTCPServer] = []
        self._clients: list[socket.socket] = []     # 已连上的客户端，stop() 时一起断开（模拟拔网线 / 控制柜重启）

    # ------------------------------------------------------------------ 启停
    def start(self) -> "FakeElite":
        handlers = (self._dashboard_handler(), self._script_handler(), self._rtsi_handler())
        for port, handler in zip(self.ports, handlers):
            socketserver.ThreadingTCPServer.allow_reuse_address = True
            srv = socketserver.ThreadingTCPServer((self.host, port), self._track(handler))
            srv.daemon_threads = True
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            self._servers.append(srv)
        return self

    def stop(self) -> None:
        for s in self._servers:
            s.shutdown()
            s.server_close()
        for c in self._clients:
            try:
                c.shutdown(socket.SHUT_RDWR)
                c.close()
            except OSError:
                pass
        self.robot.disconnect()

    def _track(self, handler):
        fake = self

        class T(handler):
            def setup(self):
                fake._clients.append(self.request)
                super().setup()
        return T

    # ------------------------------------------------------------------ 29999
    def _dashboard_handler(self):
        fake = self

        class H(socketserver.StreamRequestHandler):
            def handle(self):
                self.wfile.write(b"Connected: EliRobot Dashboard Server\n")
                for raw in self.rfile:
                    cmd = raw.decode().strip()
                    st = fake.robot.state()
                    replies = {
                        "echo": "Hello ELITE ROBOTS.",
                        "version": "Version: 2.16.1 (fake)",
                        "robotMode": "robotMode: " + ("RUNNING" if st.robot_mode == 7 else "POWER_OFF"),
                        "safety -s": "Safety status: NORMAL",
                        "remoteControl -s": "REMOTE" if fake.remote else "LOCAL",
                        "robotControl -on": "Powering on",
                        "brakeRelease": "Brake Releasing",
                        "unlockProtectiveStop": "Protective stop unlocking...",
                        "closeSafetyDialog": "closing safety dialog",
                    }
                    if cmd == "quit":
                        return
                    if cmd in ("robotControl -on", "brakeRelease"):
                        fake.robot.power_on()
                    reply = replies.get(cmd, "Unknown command" if not cmd.startswith("speed") else "Speed set")
                    self.wfile.write((reply + "\r\n").encode())
        return H

    # ------------------------------------------------------------------ 30001
    def _script_handler(self):
        fake = self

        class H(socketserver.BaseRequestHandler):
            def handle(self):
                buf = ""
                try:
                    while chunk := self.request.recv(65536):
                        buf += chunk.decode()
                        while "\nend\n" in buf:
                            prog, buf = buf.split("\nend\n", 1)
                            threading.Thread(target=fake._run_script, args=(prog,), daemon=True).start()
                except OSError:
                    pass  # 客户端断开
        return H

    def _run_script(self, prog: str) -> None:
        """逐行执行脚本：运动交给 SimRobot，寄存器写入记下来。"""
        lines = [ln.strip() for ln in prog.splitlines()[1:]]
        me = None
        if prog.startswith("def"):
            self._program += 1
            me = self._program
            self.robot.stop()
        for ln in lines:
            if me is not None and me != self._program:       # 被新的 def 脚本停掉了，后面的不再执行
                return
            if ln.startswith("write_output_integer_register"):
                self.robot.wait_done(60)
                if me is not None and me != self._program:
                    return
                self.register0 = int(ln.split(",")[1].strip(" )"))
            elif ln.startswith("stopj"):
                self.robot.stop()
            else:
                self.robot.run_program([ln])

    # ------------------------------------------------------------------ 30004
    def _rtsi_handler(self):
        fake = self

        class H(socketserver.BaseRequestHandler):
            def handle(self):
                self.out_names, self.in_names, self.freq, self.started = [], [], 50.0, False
                self.request.settimeout(0.005)
                buf = b""
                next_push = time.time()
                while True:
                    try:
                        chunk = self.request.recv(65536)
                        if not chunk:
                            return
                        buf += chunk
                    except socket.timeout:
                        pass
                    except OSError:
                        return
                    while len(buf) >= 3:
                        size, ptype = R.HEADER.unpack_from(buf)
                        if len(buf) < size:
                            break
                        self.on_packet(ptype, buf[3:size])
                        buf = buf[size:]
                    if self.started and time.time() >= next_push:
                        next_push += 1.0 / self.freq
                        self.push()

            def reply(self, ptype, payload):
                self.request.sendall(R.HEADER.pack(3 + len(payload), ptype) + payload)

            def on_packet(self, ptype, payload):
                if ptype == R.PKG_PROTOCOL_VERSION:
                    self.reply(ptype, b"\x01")
                elif ptype == R.PKG_CONTROLLER_VERSION:
                    self.reply(ptype, struct.pack(">IIII", 2, 16, 1, 0))
                elif ptype == R.PKG_SETUP_OUTPUTS:
                    self.freq = struct.unpack(">d", payload[:8])[0]
                    self.out_names = payload[8:].decode().split(",")
                    types = [VAR_TYPES.get(n, "NOT_FOUND") for n in self.out_names]
                    self.reply(ptype, b"\x01" + ",".join(types).encode())
                elif ptype == R.PKG_SETUP_INPUTS:
                    self.in_names = payload.decode().split(",")
                    types = [VAR_TYPES.get(n, "NOT_FOUND") for n in self.in_names]
                    self.inp = R.Recipe(self.in_names, 2, types)
                    self.reply(ptype, b"\x02" + ",".join(types).encode())
                elif ptype == R.PKG_START:
                    self.started = True
                    self.reply(ptype, b"\x01")
                elif ptype == R.PKG_DATA and payload[0] == 2:
                    v = self.inp.unpack(payload[1:])
                    for prefix, offset in (("standard", 0), ("tool", 16)):
                        mask = v.get(f"{prefix}_digital_output_mask", 0)
                        for i in range(16):
                            if mask >> i & 1:
                                fake.robot.set_do(offset + i, bool(v[f"{prefix}_digital_output"] >> i & 1))

            def push(self):
                st = fake.robot.state()
                values = {
                    "timestamp": st.timestamp, "actual_joint_positions": st.q,
                    "actual_joint_speeds": [0.1 if st.moving else 0.0] * 6, "actual_TCP_pose": st.tcp,
                    "robot_mode": st.robot_mode, "safety_status": st.safety_mode,
                    "actual_digital_input_bits": 0, "actual_digital_output_bits": st.digital_out,
                    "output_int_register0": fake.register0,
                }
                recipe = R.Recipe(self.out_names, 1, [VAR_TYPES[n] for n in self.out_names])
                self.reply(R.PKG_DATA, recipe.pack(values))
        return H


if __name__ == "__main__":
    FakeElite().start()
    print("假控制器已启动：127.0.0.1 端口 29999 / 30001 / 30004，按 Ctrl+C 退出")
    while True:
        time.sleep(1)
