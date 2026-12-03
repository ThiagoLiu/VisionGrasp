"""设置页：设备方式（仿真 / 真机）、IP、启动来源。保存到 config/local.yaml，保存后重新连接设备。"""
from __future__ import annotations

from PySide6.QtWidgets import (QComboBox, QFormLayout, QGroupBox, QLineEdit, QMessageBox, QPushButton,
                               QVBoxLayout, QWidget)

from app.config import cfg, save_local
from app.devices import devices


class SettingsPage(QWidget):
    def __init__(self):
        super().__init__()
        box = QGroupBox("设备与运行")
        f = QFormLayout(box)
        self.robot_backend = QComboBox()
        self.robot_backend.addItem("仿真机械臂", "sim")
        self.robot_backend.addItem("艾利特真机", "elite")
        self.robot_host = QLineEdit()
        self.camera_backend = QComboBox()
        self.camera_backend.addItem("回放 / 合成数据", "replay")
        self.camera_backend.addItem("Mech-Eye 真相机", "mecheye")
        self.camera_ip = QLineEdit()
        self.start_source = QComboBox()
        self.start_source.addItem("界面按钮", "hmi")
        self.start_source.addItem("PLC 下发", "plc")
        f.addRow("机械臂", self.robot_backend)
        f.addRow("机械臂 IP", self.robot_host)
        f.addRow("相机", self.camera_backend)
        f.addRow("相机 IP", self.camera_ip)
        f.addRow("启动来源", self.start_source)
        btn = QPushButton("保存并重新连接")
        btn.setObjectName("primary")
        btn.clicked.connect(self._save)
        lay = QVBoxLayout(self)
        lay.addWidget(box)
        lay.addWidget(btn)
        lay.addStretch(1)
        self._load()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._load()   # 模拟页可能改过配置，每次显示时重新读取

    def _load(self) -> None:
        for combo, value in ((self.robot_backend, cfg["robot"]["backend"]),
                             (self.camera_backend, cfg["camera"]["backend"]),
                             (self.start_source, cfg["start_source"])):
            combo.setCurrentIndex(max(combo.findData(value), 0))
        self.robot_host.setText(cfg["robot"]["host"])
        self.camera_ip.setText(cfg["camera"]["ip"])

    def _save(self) -> None:
        save_local({
            "start_source": self.start_source.currentData(),
            "robot": {"backend": self.robot_backend.currentData(), "host": self.robot_host.text().strip()},
            "camera": {"backend": self.camera_backend.currentData(), "ip": self.camera_ip.text().strip()},
        })
        devices.connect_all()
        QMessageBox.information(self, "设置", "已保存到 config/local.yaml，正在重新连接设备")
