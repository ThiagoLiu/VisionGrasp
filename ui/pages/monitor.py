"""主界面：左边 2D 图，中间 3D 场景（机械臂实时动作 + 点云），右边手动操作 / 轨迹规划，下方流程状态。

M0/M1 阶段：3D 机械臂跟随机械臂（仿真或真机）实时运动；拍照结果显示在 2D 图和 3D 点云里。
右侧“机械臂手动操作”（ui/jog_panel.py）：速度调节、关节 −/+、拖动滑条、输入目标角度运动。
每次刷新都对当前姿态做一次碰撞检查（robot/collision.py），撞到的连杆在 3D 里标红。
右侧第二页“轨迹规划”（ui/traj_panel.py）：给定抓取点规划避障轨迹，3D 里总览、预演、逐点 / 连续执行。
拍照在“设备”页，停止在右侧手动操作面板，复位报警在“记录”页；启动 / 暂停等自动流程按钮在 M7 阶段再加。
"""
from __future__ import annotations

import logging

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QHBoxLayout, QLabel, QSplitter, QTabWidget, QVBoxLayout, QWidget

from app.config import cfg
from app.devices import devices
from core.alarms import alarms
from robot import collision
from ui import style
from ui.jog_panel import JogPanel
from ui.traj_panel import TrajPanel
from ui.widgets import show_bgr

log = logging.getLogger(__name__)
STEPS = ["空闲", "拍照", "识别", "选件", "抓取", "放置", "回避让位"]


def camera_to_base() -> np.ndarray:
    """相机坐标系 → 机械臂基座坐标系的变换。

    M4 手眼标定完成后读取标定结果；现在还没有标定，按配置里的示意位置摆放（相机镜头朝下），
    只用于界面显示，不能用于抓取。
    """
    t = np.eye(4)
    t[:3, :3] = np.diag([1.0, -1.0, -1.0])  # 绕 X 轴转 180°：相机 Z 轴朝下
    t[:3, 3] = cfg["camera"].get("default_mount_xyz", [0.9, 0.0, 2.2])
    return t


class MonitorPage(QWidget):
    def __init__(self):
        super().__init__()
        self.scene = None  # 3D 视图，窗口显示后由 init_3d() 创建

        self.img = QLabel("2D 图像\n（拍照后显示）")
        self.img.setAlignment(Qt.AlignCenter)
        self.img.setMinimumSize(320, 240)
        self.img.setStyleSheet("background:#15181c; color:#6b7380;")
        self.view3d_holder = QLabel("3D 视图加载中……")
        self.view3d_holder.setAlignment(Qt.AlignCenter)
        self.split = QSplitter()
        self.split.addWidget(self.img)
        self.split.addWidget(self.view3d_holder)
        self.jog = JogPanel()
        self.traj = TrajPanel(self.jog)
        self.tabs = QTabWidget()                  # 右侧：手动操作 / 轨迹规划
        self.tabs.addTab(self.jog, "手动操作")
        self.tabs.addTab(self.traj, "轨迹规划")
        self.tabs.setMinimumWidth(400)
        self.split.addWidget(self.tabs)
        self.split.setSizes([400, 800, 440])

        # 流程步骤条
        steps = QHBoxLayout()
        self.step_labels = []
        for s in STEPS:
            lb = QLabel(s)
            lb.setAlignment(Qt.AlignCenter)
            lb.setStyleSheet("padding:6px; border-radius:4px; background:#2c323b;")
            steps.addWidget(lb)
            self.step_labels.append(lb)
        self.set_step(0)

        lay = QVBoxLayout(self)
        lay.addWidget(self.split, 1)
        lay.addLayout(steps)

        # 定时把机械臂实时姿态刷新到 3D 视图
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(int(1000 / cfg["ui"].get("fps_3d", 20)))

    # ------------------------------------------------------------------
    def init_3d(self) -> None:
        """创建 3D 视图（导入 VTK 较慢，所以在主窗口显示之后才调用）。"""
        from ui.scene3d import Scene3D
        self.scene = Scene3D(self)
        self.split.replaceWidget(1, self.scene)
        self.jog.preview = self._preview
        self.traj.scene = self.scene
        self.view3d_holder.deleteLater()
        if not self.scene.official_model:
            log.warning("未找到 resources/robot/link*.stl，3D 机械臂使用简化模型（运行 tools/urdf_to_links.py 生成）")

    def _preview(self, q, links) -> None:
        """手动操作面板的 3D 预览：q 为 None 时隐藏。"""
        if q is None:
            self.scene.hide_ghost()
        else:
            self.scene.show_ghost(q, links)

    def set_step(self, index: int) -> None:
        for i, lb in enumerate(self.step_labels):
            color = style.BLUE if i == index else "#2c323b"
            lb.setStyleSheet(f"padding:6px; border-radius:4px; background:{color};")

    def _tick(self) -> None:
        robot = devices.robot
        s = robot.state() if robot is not None else None
        if s is None or not s.connected:
            self.jog.set_offline()
            return
        hits = collision.checker().check(s.q)       # 当前姿态的碰撞检查，约 1 ms
        self.jog.update_state(s, hits)
        if self.scene is not None:
            c = cfg["robot"]
            magnet = bool(s.digital_out >> (c["magnet_do"] + (16 if c["magnet_on_tool"] else 0)) & 1)
            self.scene.set_joints(s.q, alarm=s.safety_mode not in (1, 2, -1), magnet_on=magnet,
                                  hit_links={h.link for h in hits})

    def capture(self) -> None:
        """拍一张照，显示 2D 图和点云。"""
        cam = devices.camera
        if cam is None or devices.status["camera"] != "已连接":
            self.img.setText("相机未连接")
            return
        try:
            frame = cam.capture()
        except Exception as e:
            alarms.raise_("E102", str(e))
            return
        self.show_image(frame.color)
        if self.scene is not None:
            self.scene.set_point_cloud(frame.points.reshape(-1, 3), camera_to_base())

    def show_image(self, bgr: np.ndarray | None) -> None:
        show_bgr(self.img, bgr, "本帧没有 2D 图像")
