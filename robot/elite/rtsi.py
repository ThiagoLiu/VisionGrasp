"""RTSI 实时通讯客户端（艾利特控制器 30004 端口），纯 Python 实现。

RTSI 是控制器提供的二进制订阅协议，用法分 4 步：
1. 协商协议版本
2. 订阅"输出"变量（控制器 → 我们：关节角、位姿、IO 状态……），并指定推送频率
3. 订阅"输入"变量（我们 → 控制器：设置 DO 等）
4. 发送开始命令，之后控制器按频率不停推送数据包

报文格式（大端序）：[包长 2 字节][包类型 1 字节][内容...]，包长包含这 3 字节包头。
协议细节参考艾利特开源 C++ SDK（MIT）：source/Rtsi/RtsiClient.cpp、RtsiRecipeInternal.cpp
"""
from __future__ import annotations

import socket
import struct
import threading

# ---------------------------------------------------------------------------
# 包类型（ASCII 字符）
# ---------------------------------------------------------------------------
PKG_PROTOCOL_VERSION = ord("V")   # 协商协议版本
PKG_CONTROLLER_VERSION = ord("v") # 查询控制器版本
PKG_TEXT_MESSAGE = ord("M")       # 控制器发来的文本消息（报错等）
PKG_DATA = ord("U")               # 数据包
PKG_SETUP_OUTPUTS = ord("O")      # 订阅输出变量
PKG_SETUP_INPUTS = ord("I")       # 订阅输入变量
PKG_START = ord("S")              # 开始推送
PKG_PAUSE = ord("P")              # 暂停推送

HEADER = struct.Struct(">HB")     # 包头：包长(uint16) + 类型(uint8)

# 变量类型名 → struct 格式（全部大端序）
TYPE_FORMATS = {
    "BOOL": "?", "UINT8": "B", "UINT16": "H", "UINT32": "I", "UINT64": "Q",
    "INT32": "i", "DOUBLE": "d",
    "VECTOR3D": "3d", "VECTOR6D": "6d", "VECTOR6INT32": "6i", "VECTOR6UINT32": "6I",
}


class RtsiError(Exception):
    """RTSI 通讯错误（连接失败、订阅失败、变量名不存在等）。"""


class Recipe:
    """一组订阅变量（"配方"）。控制器返回每个变量的类型，据此打包 / 解包数据。"""

    def __init__(self, names: list[str], recipe_id: int, types: list[str]):
        if len(names) != len(types):
            raise RtsiError(f"订阅变量数量与返回类型数量不一致: {names} / {types}")
        for n, t in zip(names, types):
            if t not in TYPE_FORMATS:
                # 控制器对不存在的变量名返回 NOT_FOUND
                raise RtsiError(f"变量 {n} 无法订阅（控制器返回类型 {t}）")
        self.names = names
        self.id = recipe_id
        self.types = types
        self.struct = struct.Struct(">" + "".join(TYPE_FORMATS[t] for t in types))

    def unpack(self, payload: bytes) -> dict:
        """数据包内容（去掉包头和配方 ID 之后）→ {变量名: 值}。向量类型返回 list。"""
        flat = self.struct.unpack(payload[: self.struct.size])
        values, i = {}, 0
        for name, t in zip(self.names, self.types):
            n = int(TYPE_FORMATS[t][0]) if TYPE_FORMATS[t][0].isdigit() else 1
            values[name] = list(flat[i:i + n]) if n > 1 else flat[i]
            i += n
        return values

    def pack(self, values: dict) -> bytes:
        """{变量名: 值} → 数据包内容（含配方 ID）。"""
        flat = []
        for name, t in zip(self.names, self.types):
            v = values[name]
            flat.extend(v if isinstance(v, (list, tuple)) else [v])
        return bytes([self.id]) + self.struct.pack(*flat)


class RtsiClient:
    """RTSI 客户端：连接、订阅、接收数据、发送输入。

    典型用法::

        c = RtsiClient("192.168.1.200")
        c.connect()
        c.setup_outputs(["actual_joint_positions", "robot_mode"], frequency=50)
        c.setup_inputs(["standard_digital_output_mask", "standard_digital_output"])
        c.start()
        data = c.receive()          # {'actual_joint_positions': [...], 'robot_mode': 7}
        c.send({"standard_digital_output_mask": 1, "standard_digital_output": 1})
    """

    PORT = 30004
    PROTOCOL_VERSION = 1

    def __init__(self, host: str, port: int = PORT, timeout: float = 3.0):
        self.host, self.port, self.timeout = host, port, timeout
        self.sock: socket.socket | None = None
        self.output: Recipe | None = None
        self.input: Recipe | None = None
        self._send_lock = threading.Lock()
        self._buf = b""

    # ------------------------------------------------------------------ 连接
    def connect(self) -> None:
        """建立 TCP 连接并协商协议版本。"""
        self.sock = socket.create_connection((self.host, self.port), timeout=self.timeout)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._buf = b""
        reply = self._request(PKG_PROTOCOL_VERSION, struct.pack(">H", self.PROTOCOL_VERSION))
        if not reply or not reply[0]:
            raise RtsiError("控制器不接受 RTSI 协议版本 1")

    def close(self) -> None:
        if self.sock:
            try:
                self.sock.close()
            finally:
                self.sock = None

    def controller_version(self) -> tuple[int, int, int, int]:
        """查询控制器软件版本 (主, 次, 修订, 构建号)。"""
        reply = self._request(PKG_CONTROLLER_VERSION, b"")
        return struct.unpack(">IIII", reply[:16])

    # ------------------------------------------------------------------ 订阅
    def setup_outputs(self, names: list[str], frequency: float = 50.0) -> Recipe:
        """订阅输出变量（控制器 → 我们），frequency 为推送频率（Hz）。"""
        payload = struct.pack(">d", frequency) + ",".join(names).encode()
        reply = self._request(PKG_SETUP_OUTPUTS, payload)
        self.output = Recipe(names, reply[0], reply[1:].decode().split(","))
        return self.output

    def setup_inputs(self, names: list[str]) -> Recipe:
        """订阅输入变量（我们 → 控制器），例如 DO 掩码和 DO 值。"""
        reply = self._request(PKG_SETUP_INPUTS, ",".join(names).encode())
        self.input = Recipe(names, reply[0], reply[1:].decode().split(","))
        return self.input

    def start(self) -> None:
        """开始推送数据。"""
        reply = self._request(PKG_START, b"")
        if not reply or not reply[0]:
            raise RtsiError("RTSI 启动失败")

    # ------------------------------------------------------------------ 收发数据
    def receive(self) -> dict:
        """阻塞读取下一个输出数据包，返回 {变量名: 值}。

        控制器按订阅频率推送，后台线程循环调用这个函数即可。
        只返回最新一包：如果缓冲区里积压了多包，前面的直接丢掉，保证界面显示不滞后。
        """
        latest = None
        while True:
            ptype, payload = self._read_packet()
            if ptype == PKG_DATA and self.output and payload[0] == self.output.id:
                latest = payload[1:]
                # 缓冲区里没有下一个完整包了，就返回当前这一包
                if not self._has_full_packet():
                    return self.output.unpack(latest)

    def send(self, values: dict) -> None:
        """发送输入变量的值（必须包含 setup_inputs 时订阅的全部变量）。"""
        if not self.input:
            raise RtsiError("还没有订阅输入变量")
        self._send(PKG_DATA, self.input.pack(values))

    # ------------------------------------------------------------------ 底层
    def _send(self, ptype: int, payload: bytes) -> None:
        if not self.sock:
            raise RtsiError("RTSI 未连接")
        with self._send_lock:
            self.sock.sendall(HEADER.pack(HEADER.size + len(payload), ptype) + payload)

    def _request(self, ptype: int, payload: bytes) -> bytes:
        """发送请求并等待同类型的回复，返回回复内容（不含包头）。"""
        self._send(ptype, payload)
        while True:
            rtype, reply = self._read_packet()
            if rtype == ptype:
                return reply

    def _has_full_packet(self) -> bool:
        if len(self._buf) < HEADER.size:
            # 非阻塞地把 socket 里已经到达的数据读进缓冲区
            self.sock.setblocking(False)
            try:
                self._buf += self.sock.recv(65536)
            except (BlockingIOError, InterruptedError):
                pass
            finally:
                self.sock.settimeout(self.timeout)
        if len(self._buf) < HEADER.size:
            return False
        size, _ = HEADER.unpack_from(self._buf)
        return len(self._buf) >= size

    def _read_packet(self) -> tuple[int, bytes]:
        """读取一个完整报文，返回 (包类型, 内容)。超时抛出 socket.timeout。"""
        while True:
            if len(self._buf) >= HEADER.size:
                size, ptype = HEADER.unpack_from(self._buf)
                if size < HEADER.size:
                    raise RtsiError(f"报文长度异常: {size}")
                if len(self._buf) >= size:
                    payload = self._buf[HEADER.size:size]
                    self._buf = self._buf[size:]
                    if ptype == PKG_TEXT_MESSAGE:
                        continue  # 文本消息暂时忽略（以后可以写进日志）
                    return ptype, payload
            chunk = self.sock.recv(65536)
            if not chunk:
                raise RtsiError("控制器断开了 RTSI 连接")
            self._buf += chunk
