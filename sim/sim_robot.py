"""仿真机械臂：没有真机时代替 EliteRobot，接口完全一样。

关节按设定速度匀速插补到目标，直线运动用逆解转成关节目标；DO 只记在内存里。
界面上的 3D 机械臂、流程状态机都可以用它离线调试。
"""
from __future__ import annotations

import re
import threading
import time

import numpy as np

from robot import kinematics as kin
from robot.base import RobotBase, RobotState

_MOVEJ = re.compile(r"movej\(\[([^\]]+)\].*?v=([\d.]+)")
_MOVEL = re.compile(r"movel\(\[([^\]]+)\].*?v=([\d.]+)")


class SimRobot(RobotBase):
    def __init__(self, q0=None, rate: float = 50.0):
        self._q = np.array(q0 if q0 is not None else [0, -1.57, 1.57, -1.57, -1.57, 0], dtype=float)
        self._queue: list[tuple[np.ndarray, float]] = []   # 待执行的 (目标关节角, 速度 rad/s)
        self._do = 0
        self._powered = False
        self._rate = rate
        self._lock = threading.Lock()
        self._running = False

    def connect(self) -> None:
        self._running = True
        threading.Thread(target=self._loop, daemon=True, name="sim-robot").start()

    def disconnect(self) -> None:
        self._running = False

    def state(self) -> RobotState:
        with self._lock:
            q = self._q.tolist()
            return RobotState(
                connected=self._running, q=q, tcp=kin.matrix_to_pose6(kin.fk(q)),
                robot_mode=7 if self._powered else 3, safety_mode=1,
                digital_out=self._do, moving=bool(self._queue), timestamp=time.time())

    def power_on(self) -> None:
        self._powered = True

    def unlock_protective_stop(self) -> None:
        pass

    def move_joint(self, q, speed: float = 1.0, acc: float = 1.4) -> None:
        with self._lock:
            self._queue.append((np.asarray(q, dtype=float), speed))

    def move_line(self, pose6, speed: float = 0.25, acc: float = 1.2) -> None:
        # 仿真里直线运动简化为关节插补（终点一致，路径不是严格直线）
        with self._lock:
            seed = self._queue[-1][0] if self._queue else self._q
        q = kin.ik(kin.pose6_to_matrix(pose6), seed)
        if q is None:
            raise RuntimeError("仿真：目标位姿不可达")
        self.move_joint(q, speed=1.0)

    def run_program(self, lines: list[str]) -> None:
        """解析脚本里的 movej / movel / IO 指令并依次执行（只支持本项目用到的写法）。"""
        for ln in lines:
            if m := _MOVEJ.search(ln):
                self.move_joint([float(v) for v in m.group(1).split(",")], float(m.group(2)))
            elif m := _MOVEL.search(ln):
                self.move_line([float(v) for v in m.group(1).split(",")], float(m.group(2)))
            elif m := re.search(r"set_(?:standard_digital_out|tool_digital)\((\d+),\s*(True|False)", ln):
                self.set_do(int(m.group(1)), m.group(2) == "True")

    def stop(self) -> None:
        with self._lock:
            self._queue.clear()

    def wait_done(self, timeout: float, cancel=None) -> bool:
        end = time.time() + timeout
        while time.time() < end:
            with self._lock:
                if not self._queue:
                    return True
            if cancel is not None and cancel.is_set():
                return False
            time.sleep(0.01)
        return False

    def set_do(self, index: int, value: bool, tool: bool = False) -> None:
        with self._lock:
            self._do = self._do | (1 << index) if value else self._do & ~(1 << index)

    def _loop(self) -> None:
        dt = 1.0 / self._rate
        while self._running:
            with self._lock:
                if self._queue:
                    target, speed = self._queue[0]
                    diff = target - self._q
                    step = speed * dt
                    if np.max(np.abs(diff)) <= step:
                        self._q = target.copy()
                        self._queue.pop(0)
                    else:
                        # 所有关节同步：按最大差值缩放，保证同时到达
                        self._q += diff / np.max(np.abs(diff)) * step
            time.sleep(dt)
