"""艾利特 CS 机械臂（真机）实现，组合三个通讯通道：

- 29999 Dashboard：上电、松闸、解除保护停止
- 30001 脚本：下发运动脚本（movej / movel ……）
- 30004 RTSI：后台线程持续接收实时状态；设置 DO

"动作完成"的判断方法：每个下发的脚本最后一行写 write_output_integer_register(0, 序号)，
RTSI 订阅 output_int_register0，读到这个序号就说明脚本执行到了最后一行。
"""
from __future__ import annotations

import logging
import threading
import time

from robot.base import RobotBase, RobotState
from robot.elite.dashboard import DashboardClient
from robot.elite.rtsi import RtsiClient, RtsiError
from robot.elite.script import ScriptClient, build_program, fmt_list

log = logging.getLogger(__name__)

# RTSI 订阅的输出变量（控制器 → 我们）
OUTPUT_VARS = [
    "timestamp",                    # 控制器时间（秒）
    "actual_joint_positions",       # 6 个实际关节角（rad）
    "actual_joint_speeds",          # 6 个实际关节速度（rad/s），用来判断是否在运动
    "actual_TCP_pose",              # 实际 TCP 位姿 [x,y,z,rx,ry,rz]
    "robot_mode",                   # 机器人模式
    "safety_status",                # 安全模式
    "actual_digital_input_bits",    # 数字输入位
    "actual_digital_output_bits",   # 数字输出位
    "output_int_register0",         # 脚本写入的"动作完成序号"
]

# RTSI 订阅的输入变量（我们 → 控制器）：用来设置 DO。掩码里为 1 的位才会被修改
INPUT_VARS = [
    "standard_digital_output_mask", "standard_digital_output",   # 控制柜标准 DO（16 路）
    "tool_digital_output_mask", "tool_digital_output",           # 末端 DO（4 路）
]

DONE_REGISTER = 0   # 用于"动作完成"标志的输出整数寄存器编号（0~47）


class EliteRobot(RobotBase):
    def __init__(self, host: str, rtsi_frequency: float = 50.0):
        self.host = host
        self.rtsi_frequency = rtsi_frequency
        self.dashboard = DashboardClient(host)
        self.script = ScriptClient(host)
        self.rtsi = RtsiClient(host)
        self._state = RobotState()
        self._done_value = 0
        self._seq = 0
        self._io_by_rtsi = False
        self._running = False
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    # ================================================================== 连接
    def connect(self) -> None:
        """依次连接三个端口，并启动 RTSI 接收线程。任何一步失败都会抛出异常。"""
        self.dashboard.connect()
        self.script.connect()
        self.rtsi.connect()
        self.rtsi.setup_outputs(OUTPUT_VARS, self.rtsi_frequency)
        try:
            self.rtsi.setup_inputs(INPUT_VARS)
            self._io_by_rtsi = True
        except RtsiError as e:
            # 控制器不支持这些输入变量时，退回用 sec 脚本设置 DO
            log.warning("RTSI 输入变量订阅失败，DO 改用脚本设置: %s", e)
        self.rtsi.start()
        self._running = True
        self._thread = threading.Thread(target=self._rtsi_loop, daemon=True, name="rtsi")
        self._thread.start()
        end = time.time() + 3                       # 等第一包实时数据，确认 RTSI 真的在推送
        while not self._state.connected and time.time() < end:
            time.sleep(0.02)
        if not self._state.connected:
            self.disconnect()
            raise RuntimeError("连上了 30004 端口，但 3 秒内没收到实时数据（RTSI）")
        log.info("已连接机械臂 %s", self.host)

    def disconnect(self) -> None:
        self._running = False
        for c in (self.rtsi, self.script, self.dashboard):
            try:
                c.close()
            except OSError:
                pass
        self._state.connected = False

    def state(self) -> RobotState:
        with self._lock:
            return RobotState(**vars(self._state))

    def healthy(self) -> bool:
        """通讯是否正常：RTSI 在推送数据，且 30001 脚本端口没被控制器断开。"""
        return self._state.connected and self.script.alive

    def _rtsi_loop(self) -> None:
        """后台线程：不停接收 RTSI 数据并更新状态。"""
        while self._running:
            try:
                d = self.rtsi.receive()
            except Exception as e:  # 断线、超时
                if self._running:
                    log.error("RTSI 接收中断: %s", e)
                with self._lock:
                    self._state.connected = False
                return
            with self._lock:
                s = self._state
                s.connected = True
                s.timestamp = d["timestamp"]
                s.q = d["actual_joint_positions"]
                s.tcp = d["actual_TCP_pose"]
                s.robot_mode = d["robot_mode"]
                s.safety_mode = d["safety_status"]
                s.digital_in = d["actual_digital_input_bits"]
                s.digital_out = d["actual_digital_output_bits"]
                s.moving = max(abs(v) for v in d["actual_joint_speeds"]) > 1e-3
                self._done_value = d["output_int_register0"]

    # ================================================================== 上电
    def power_on(self) -> None:
        if not self.dashboard.is_remote():
            raise RuntimeError("机械臂不在远程控制模式，请在示教器上切换到远程模式")
        self.dashboard.power_on()
        self.dashboard.brake_release()

    def unlock_protective_stop(self) -> None:
        self.dashboard.unlock_protective_stop()

    # ================================================================== 运动
    def run_program(self, lines: list[str]) -> None:
        """下发一串脚本指令，并在末尾自动加上"动作完成"标志。"""
        self._seq = self._seq % 100000 + 1
        body = [f"write_output_integer_register({DONE_REGISTER}, 0)", *lines,
                f"write_output_integer_register({DONE_REGISTER}, {self._seq})"]
        self.script.send(build_program("vg_prog", body))

    def move_joint(self, q, speed: float = 1.0, acc: float = 1.4) -> None:
        self.run_program([f"movej({fmt_list(q)}, a={acc}, v={speed})"])

    def move_line(self, pose6, speed: float = 0.25, acc: float = 1.2) -> None:
        self.run_program([f"movel({fmt_list(pose6)}, a={acc}, v={speed})"])

    def stop(self) -> None:
        self.script.send(build_program("vg_stop", ["stopj(2.0)"]))

    def wait_done(self, timeout: float, cancel=None, stall: float = 3.0) -> bool:
        """等到脚本执行到最后一行（寄存器等于本次序号）。

        以下情况立即返回 False（不再傻等到超时）：
        - 保护停止、急停等（安全状态不正常），或断电（机器人模式不是“就绪”）
        - cancel 被置位（界面点了“停止”）
        - 机械臂连续 stall 秒没动、动作却没完成：脚本已经被停掉（急停复位、stopj、示教器停止等）
        """
        end = time.time() + timeout
        still_since = ready_since = time.time()
        while time.time() < end:
            if self._done_value == self._seq:
                return True
            s = self.state()
            if not s.connected or s.safety_mode not in (1, 2):
                return False
            if s.robot_mode == 7:
                ready_since = time.time()
            elif time.time() - ready_since > 0.3:      # 刚上电时状态晚一两帧才更新，不能一看到就判断
                return False
            if cancel is not None and cancel.is_set():
                return False
            if s.moving:
                still_since = time.time()
            elif time.time() - still_since > stall:
                return False
            time.sleep(0.01)
        return False

    # ================================================================== IO
    def set_do(self, index: int, value: bool, tool: bool = False) -> None:
        if self._io_by_rtsi:
            mask = 1 << index
            vals = {"standard_digital_output_mask": 0, "standard_digital_output": 0,
                    "tool_digital_output_mask": 0, "tool_digital_output": 0}
            prefix = "tool" if tool else "standard"
            vals[f"{prefix}_digital_output_mask"] = mask
            vals[f"{prefix}_digital_output"] = mask if value else 0
            self.rtsi.send(vals)
        else:
            func = "set_tool_digital" if tool else "set_standard_digital_out"
            self.script.send(build_program("vg_io", [f"{func}({index}, {value})"], secondary=True))
