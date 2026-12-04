"""设备页：机械臂（方式、IP、连接、上电、回原点、电磁铁）和相机（方式、IP、连接、拍照、参数组）。

方式和 IP 保存到 config/local.yaml，保存后重新连接该设备。关节点动在主界面右侧（拖动滑条）。
"""
from __future__ import annotations

import math
import threading

from PySide6.QtWidgets import (QComboBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
                               QMessageBox, QPushButton, QVBoxLayout, QWidget)

from app.config import cfg, save_local
from app.devices import devices
from core.alarms import alarms


class DevicePage(QWidget):
    def __init__(self):
        super().__init__()
        lay = QHBoxLayout(self)
        lay.addWidget(self._robot_box(), 1)
        lay.addWidget(self._camera_box(), 1)
        self._load()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._load()   # 模拟页可能改过配置，每次显示时重新读取

    def _load(self) -> None:
        for combo, value in ((self.robot_backend, cfg["robot"]["backend"]),
                             (self.camera_backend, cfg["camera"]["backend"])):
            combo.setCurrentIndex(max(combo.findData(value), 0))
        self.robot_host.setText(cfg["robot"]["host"])
        self.camera_ip.setText(cfg["camera"]["ip"])

    def _save(self, name: str) -> None:
        """保存一个设备的方式和 IP，然后重新连接它。"""
        if name == "robot":
            save_local({"robot": {"backend": self.robot_backend.currentData(),
                                  "host": self.robot_host.text().strip()}})
        else:
            save_local({"camera": {"backend": self.camera_backend.currentData(),
                                   "ip": self.camera_ip.text().strip()}})
        devices.connect(name)

    # ================================================================== 机械臂
    def _robot_box(self) -> QGroupBox:
        box = QGroupBox("机械臂")
        v = QVBoxLayout(box)
        self.lbl_robot = QLabel()
        self.robot_backend = QComboBox()
        self.robot_backend.addItem("仿真机械臂", "sim")
        self.robot_backend.addItem("艾利特真机", "elite")
        self.robot_host = QLineEdit()
        f = QFormLayout()
        f.addRow("方式", self.robot_backend)
        f.addRow("IP", self.robot_host)
        v.addLayout(f)
        row = QHBoxLayout()
        for text, slot in (("保存并连接", lambda: self._save("robot")), ("上电松闸", self._power_on),
                           ("解除保护停止", self._unlock), ("回原点", self._home), ("停止", self._stop)):
            b = QPushButton(text)
            b.clicked.connect(slot)
            row.addWidget(b)
        v.addWidget(self.lbl_robot)
        v.addLayout(row)

        io = QGroupBox("电磁铁")
        h = QHBoxLayout(io)
        c = cfg["robot"]
        h.addWidget(QLabel(f"{'末端' if c['magnet_on_tool'] else '控制柜'} DO{c['magnet_do']}"))
        for text, val in (("吸合", True), ("释放", False)):
            b = QPushButton(text)
            b.clicked.connect(lambda _=False, val=val: self._magnet(val))
            h.addWidget(b)
        v.addWidget(io)
        v.addStretch(1)
        return box

    def _robot(self):
        r = devices.robot
        if r is None or devices.status["robot"] != "已连接":
            QMessageBox.warning(self, "提示", "机械臂未连接")
            return None
        return r

    def _run(self, func, err_code: str) -> None:
        """在后台线程执行机械臂操作，失败时产生报警（避免界面卡住）。"""
        def work():
            try:
                func()
            except Exception as e:
                alarms.raise_(err_code, str(e))
        threading.Thread(target=work, daemon=True).start()

    def _power_on(self):
        if r := self._robot():
            self._run(r.power_on, "E302")

    def _unlock(self):
        if r := self._robot():
            self._run(r.unlock_protective_stop, "E304")

    def _stop(self):
        if r := self._robot():
            r.stop()

    def _home(self):
        if not (r := self._robot()):
            return
        if QMessageBox.question(self, "确认", "机械臂将以慢速回到原点，请确认周围安全。") != QMessageBox.Yes:
            return
        home = [math.radians(v) for v in cfg["robot"]["home_joints_deg"]]
        self._run(lambda: r.move_joint(home, speed=0.3, acc=0.5), "E306")

    def _magnet(self, on: bool):
        if r := self._robot():
            c = cfg["robot"]
            self._run(lambda: r.set_do(c["magnet_do"], on, tool=c["magnet_on_tool"]), "E309")

    # ================================================================== 相机
    def _camera_box(self) -> QGroupBox:
        box = QGroupBox("相机")
        v = QVBoxLayout(box)
        self.lbl_camera = QLabel()
        self.camera_backend = QComboBox()
        self.camera_backend.addItem("回放 / 合成数据", "replay")
        self.camera_backend.addItem("Mech-Eye 真相机", "mecheye")
        self.camera_ip = QLineEdit()
        f = QFormLayout()
        f.addRow("方式", self.camera_backend)
        f.addRow("IP", self.camera_ip)
        row = QHBoxLayout()
        b_conn = QPushButton("保存并连接")
        b_conn.clicked.connect(lambda: self._save("camera"))
        b_cap = QPushButton("拍照（结果显示在主界面）")
        b_cap.clicked.connect(self._capture)
        row.addWidget(b_conn)
        row.addWidget(b_cap)
        grp = QHBoxLayout()
        self.groups = QComboBox()
        self.groups.setProperty("i18n_skip", True)      # 相机参数组名，不翻译
        b_load = QPushButton("读取参数组")
        b_load.clicked.connect(self._load_groups)
        b_sel = QPushButton("切换")
        b_sel.clicked.connect(self._select_group)
        grp.addWidget(QLabel("参数组"))
        grp.addWidget(self.groups, 1)
        grp.addWidget(b_load)
        grp.addWidget(b_sel)
        v.addLayout(f)
        v.addWidget(self.lbl_camera)
        v.addLayout(row)
        v.addLayout(grp)
        v.addStretch(1)
        return box

    def _capture(self):
        self.window().pages[0][1].capture()

    def _load_groups(self):
        if devices.camera and devices.status["camera"] == "已连接":
            self.groups.clear()
            self.groups.addItems(devices.camera.param_groups())

    def _select_group(self):
        if devices.camera and self.groups.currentText():
            devices.camera.select_param_group(self.groups.currentText())

    # ================================================================== 状态
    def refresh_status(self) -> None:
        self.lbl_robot.setText(f"状态: {devices.status['robot']}")
        self.lbl_camera.setText(f"状态: {devices.status['camera']}")
