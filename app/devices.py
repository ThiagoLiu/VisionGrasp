"""设备管理：按配置创建机械臂、相机对象，并在后台线程里连接（不阻塞界面）。

界面通过 devices.robot / devices.camera 使用设备，通过 devices.status 查看连接状态。
"""
from __future__ import annotations

import logging
import threading
from typing import Callable

from app.config import ROOT, cfg
from core.alarms import alarms
from robot.base import RobotBase
from vision.camera.base import CameraBase

log = logging.getLogger(__name__)


def make_robot() -> RobotBase:
    """按配置创建机械臂对象：sim（仿真）或 elite（真机）。"""
    c = cfg["robot"]
    if c["backend"] == "elite":
        from robot.elite.robot import EliteRobot
        return EliteRobot(c["host"], c.get("rtsi_frequency", 50))
    from sim.sim_robot import SimRobot
    return SimRobot()


def make_camera() -> CameraBase:
    """按配置创建相机对象：mecheye（真相机）或 replay（回放 / 合成数据）。"""
    c = cfg["camera"]
    if c["backend"] == "mecheye":
        from vision.camera.mecheye import MechEyeCamera
        return MechEyeCamera(c["ip"])
    from vision.camera.replay import ReplayCamera
    return ReplayCamera(ROOT / c.get("replay_folder", "data/frames"))


class Devices:
    def __init__(self):
        self.robot: RobotBase | None = None
        self.camera: CameraBase | None = None
        # 每个设备的连接状态："未连接" / "连接中" / "已连接" / "失败: 原因"
        self.status = {"robot": "未连接", "camera": "未连接"}
        self.on_change: Callable[[], None] = lambda: None

    def connect_all(self) -> None:
        """后台并行连接所有设备，立即返回。"""
        for name in ("robot", "camera"):
            self.connect(name)

    def connect(self, name: str) -> None:
        """后台连接一个设备（name = "robot" / "camera"）。"""
        def work():
            self._set(name, "连接中")
            try:
                if name == "robot":
                    if self.robot:
                        self.robot.disconnect()
                    self.robot = make_robot()
                    self.robot.connect()
                else:
                    if self.camera:
                        self.camera.disconnect()
                    self.camera = make_camera()
                    info = self.camera.connect()
                    log.info("相机: %s %s", info.model, info.serial)
                self._set(name, "已连接")
            except Exception as e:
                self._set(name, f"失败: {e}")
                alarms.raise_("E301" if name == "robot" else "E101", str(e))
        threading.Thread(target=work, daemon=True, name=f"connect-{name}").start()

    def disconnect_all(self) -> None:
        for dev in (self.robot, self.camera):
            if dev:
                try:
                    dev.disconnect()
                except Exception:
                    pass

    def _set(self, name: str, text: str) -> None:
        self.status[name] = text
        self.on_change()


devices = Devices()
