"""主窗口：左侧导航 + 右侧 7 个页面（方案第 9 节），底部状态栏显示设备状态和报警。"""
from __future__ import annotations

import time

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QListWidget, QMainWindow, QStackedWidget, QWidget

from app.devices import devices
from core.alarms import alarms
from ui import style
from ui.pages.calib import CalibPage
from ui.pages.device import DevicePage
from ui.pages.library import LibraryPage
from ui.pages.monitor import MonitorPage
from ui.pages.records import RecordsPage
from ui.pages.settings import SettingsPage
from ui.pages.sim import SimPage


class MainWindow(QMainWindow):
    # 设备状态、报警可能在后台线程变化，用信号切回界面线程刷新
    status_changed = Signal()

    def __init__(self, startup_t0: float | None = None):
        super().__init__()
        self.setWindowTitle("VisionGrasp 无序抓取-管梁螺母点焊项目")
        self._fit_screen()
        self.setStyleSheet(style.QSS)

        self.nav = QListWidget()
        self.nav.setFixedWidth(150)
        self.stack = QStackedWidget()
        self.pages = [
            ("主界面", MonitorPage()), ("工件库", LibraryPage()), ("设备", DevicePage()),
            ("视觉", SimPage()), ("标定", CalibPage()), ("记录", RecordsPage()), ("设置", SettingsPage()),
        ]
        for name, page in self.pages:
            self.nav.addItem(name)
            self.stack.addWidget(page)
        self.nav.currentRowChanged.connect(self.stack.setCurrentIndex)
        self.nav.setCurrentRow(0)

        central = QWidget()
        lay = QHBoxLayout(central)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.nav)
        lay.addWidget(self.stack, 1)
        self.setCentralWidget(central)

        # 状态栏：设备状态 + 报警 + 启动耗时
        self.lbl_dev = QLabel()
        self.lbl_alarm = QLabel()
        self.lbl_alarm.setAlignment(Qt.AlignRight)
        self.statusBar().addWidget(self.lbl_dev, 1)
        self.statusBar().addPermanentWidget(self.lbl_alarm)
        self.status_changed.connect(self.refresh_status)
        devices.on_change = self.status_changed.emit
        alarms.subscribe(self.status_changed.emit)
        self.refresh_status()

        self._t0 = startup_t0
        # 窗口显示后再做耗时的事：加载 3D 视图、连接设备
        QTimer.singleShot(0, self._after_show)

    def _fit_screen(self) -> None:
        """按屏幕可用区域（去掉任务栏，已按系统缩放换算）定窗口大小：占 90%、居中。
        以前固定 1600×960，屏幕缩放 125% 时（1920×1080 屏幕可用约 1536×824）窗口超出屏幕。"""
        scr = self.screen().availableGeometry()
        w, h = int(scr.width() * 0.9), int(scr.height() * 0.9)
        self.setGeometry(scr.x() + (scr.width() - w) // 2, scr.y() + (scr.height() - h) // 2, w, h)

    def _after_show(self) -> None:
        if self._t0 is not None:
            self.statusBar().showMessage(f"主界面启动耗时 {time.perf_counter() - self._t0:.2f} 秒", 8000)
        self.pages[0][1].init_3d()
        devices.connect_all()

    def refresh_status(self) -> None:
        s = devices.status
        self.lbl_dev.setText(f"机械臂: {s['robot']}    相机: {s['camera']}")
        n = len(alarms.active)
        self.lbl_alarm.setText(f"当前报警 {n} 条" if n else "无报警")
        self.lbl_alarm.setStyleSheet(f"color: {style.RED if n else style.GREEN}; font-weight: bold;")
        for _, page in self.pages:
            if hasattr(page, "refresh_status"):
                page.refresh_status()

    def closeEvent(self, event) -> None:
        devices.disconnect_all()
        super().closeEvent(event)
