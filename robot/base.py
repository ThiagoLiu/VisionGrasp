"""机械臂接口定义。

上层代码（流程、界面）只调用这里定义的方法，不关心背后是真机（robot/elite）还是仿真（sim/sim_robot.py）。
所有长度单位米、角度单位弧度。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class RobotState:
    """机械臂实时状态（由 RTSI 或仿真器周期性刷新）。"""
    connected: bool = False
    q: list[float] = field(default_factory=lambda: [0.0] * 6)       # 6 个实际关节角
    tcp: list[float] = field(default_factory=lambda: [0.0] * 6)     # 实际 TCP 位姿 [x,y,z,rx,ry,rz]
    robot_mode: int = -1          # 机器人模式，见 ROBOT_MODES
    safety_mode: int = -1         # 安全模式，见 SAFETY_MODES
    digital_in: int = 0           # 数字输入位（每一位对应一路）
    digital_out: int = 0          # 数字输出位（标准 DO 在低位，末端 DO 见手册位定义）
    moving: bool = False          # 是否正在运动（关节速度不为 0）
    timestamp: float = 0.0        # 控制器时间戳（秒）

    def do(self, index: int) -> bool:
        """读第 index 路数字输出的状态。"""
        return bool(self.digital_out >> index & 1)

    def di(self, index: int) -> bool:
        """读第 index 路数字输入的状态。"""
        return bool(self.digital_in >> index & 1)


# 机器人模式（与艾利特 RTSI robot_mode 的数值一致）
ROBOT_MODES = {
    -1: "未连接", 0: "断开", 1: "确认安全", 2: "启动中", 3: "已断电",
    4: "已上电", 5: "空闲", 6: "拖动", 7: "就绪", 8: "更新中", 9: "等待标定",
}

# 安全模式（与艾利特 RTSI safety_mode 的数值一致）
SAFETY_MODES = {
    -1: "未知", 1: "正常", 2: "缩减", 3: "保护停止", 4: "恢复",
    5: "安全防护停止", 6: "系统急停", 7: "机器人急停", 8: "违规", 9: "故障",
}


class RobotBase(ABC):
    """机械臂统一接口。"""

    # ---------- 连接 ----------
    @abstractmethod
    def connect(self) -> None:
        """连接机械臂（失败抛出异常）。连接后状态会在后台持续刷新。"""

    @abstractmethod
    def disconnect(self) -> None:
        """断开连接。"""

    def healthy(self) -> bool:
        """通讯是否正常（设备管理的断线检测用）；仿真机械臂一直正常。"""
        return self.state().connected

    @abstractmethod
    def state(self) -> RobotState:
        """返回最近一次收到的实时状态（不阻塞）。"""

    # ---------- 上电 ----------
    @abstractmethod
    def power_on(self) -> None:
        """上电并松开抱闸，完成后机械臂处于可运动状态。"""

    @abstractmethod
    def unlock_protective_stop(self) -> None:
        """解除保护停止（碰撞后复位用）。"""

    # ---------- 运动 ----------
    @abstractmethod
    def move_joint(self, q, speed: float = 1.0, acc: float = 1.4) -> None:
        """关节运动到目标关节角 q（相当于 movej）。speed 单位 rad/s，acc 单位 rad/s²。只下发，不等待完成。"""

    @abstractmethod
    def move_line(self, pose6, speed: float = 0.25, acc: float = 1.2) -> None:
        """直线运动到 TCP 位姿 pose6 [x,y,z,rx,ry,rz]（相当于 movel）。speed 单位 m/s。只下发，不等待完成。"""

    @abstractmethod
    def run_program(self, lines: list[str]) -> None:
        """一次下发一串脚本指令（一次抓放的完整动作），控制器按顺序执行。"""

    @abstractmethod
    def stop(self) -> None:
        """立即减速停止当前运动。"""

    @abstractmethod
    def wait_done(self, timeout: float, cancel=None) -> bool:
        """等待当前下发的动作执行完成。完成返回 True；超时、急停 / 保护停止、或 cancel（threading.Event）
        被置位时返回 False，不会一直卡住。"""

    # ---------- IO ----------
    @abstractmethod
    def set_do(self, index: int, value: bool, tool: bool = False) -> None:
        """设置数字输出。tool=True 表示末端 IO（0~3 路），否则是控制柜标准 IO（0~15 路）。"""
