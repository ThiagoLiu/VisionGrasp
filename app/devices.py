"""设备管理：按配置创建机械臂、相机对象，并在后台线程里连接（不阻塞界面）。

界面通过 devices.robot / devices.camera 使用设备，通过 devices.status 查看连接状态。

断线检测：机械臂连上后，后台线程每秒检查一次通讯（RTSI 有数据、30001 没被断开）。
断了就报警 E301、状态改成“断开，重连中”，每 RECONNECT_S 秒自动重连一次，连上后恢复“已连接”。
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Callable

from app.config import ROOT, cfg
from core.alarms import alarms
from robot.base import RobotBase
from vision.camera.base import CameraBase

log = logging.getLogger(__name__)
RECONNECT_S = 3.0   # 断线后自动重连的间隔（秒）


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
        self._robot_lock = threading.Lock()     # 手动连接和自动重连不能同时进行
        self._watchdog: threading.Thread | None = None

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
                    self._connect_robot()
                    self._start_watchdog()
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

    def _connect_robot(self) -> None:
        with self._robot_lock:
            if self.robot:
                self.robot.disconnect()
            self.robot = make_robot()
            self.robot.connect()

    def _start_watchdog(self) -> None:
        if self._watchdog is None:
            self._watchdog = threading.Thread(target=self._watch_robot, daemon=True, name="robot-watchdog")
            self._watchdog.start()

    def _watch_robot(self) -> None:
        """后台线程：检测机械臂通讯中断，自动重连。"""
        lost_at = 0.0
        tries = 0
        while True:
            time.sleep(1.0)
            st, r = self.status["robot"], self.robot
            if r is None or st == "连接中":
                continue
            if st == "已连接":
                if r.healthy():
                    continue
                log.error("机械臂通讯中断，开始自动重连")
                alarms.raise_("E301", "通讯中断（网线、控制柜重启或端口被断开），正在自动重连")
                lost_at, tries = 0.0, 0
                self._set("robot", "断开，重连中")
            elif not st.startswith("断开"):
                continue                       # 未连接 / 手动连接失败：不自动重连
            if time.time() - lost_at < RECONNECT_S:
                continue
            lost_at, tries = time.time(), tries + 1
            try:
                self._connect_robot()
                log.info("机械臂自动重连成功（第 %d 次）", tries)
                self._set("robot", "已连接")
            except Exception as e:
                log.warning("机械臂自动重连失败（第 %d 次）: %s", tries, e)
                self._set("robot", f"断开，重连中（已试 {tries} 次）")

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
