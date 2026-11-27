"""设备页：机械臂（连接、上电、点动、回原点、电磁铁）和相机（连接、拍照、参数组）。

点动用关节运动：每按一次，指定关节转动"步长"角度。真机上速度固定为慢速 0.2 rad/s。
"""
from __future__ import annotations

import math
import threading

from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QGridLayout, QGroupBox, QHBoxLayout, QLabel,
                               QMessageBox, QPushButton, QVBoxLayout, QWidget)

from app.config import cfg
from app.devices import devices
from core.alarms import alarms

JOG_SPEED = 0.2   # 点动速度 rad/s


class DevicePage(QWidget):
    def __init__(self):
        super().__init__()
        lay = QHBoxLayout(self)
        lay.addWidget(self._robot_box(), 1)
        lay.addWidget(self._camera_box(), 1)

    # ================================================================== 机械臂
    def _robot_box(self) -> QGroupBox:
        box = QGroupBox("机械臂")
        v = QVBoxLayout(box)
        self.lbl_robot = QLabel()
        row = QHBoxLayout()
        for text, slot in (("连接", lambda: devices.connect("robot")), ("上电松闸", self._power_on),
                           ("解除保护停止", self._unlock), ("回原点", self._home), ("停止", self._stop)):
            b = QPushButton(text)
            b.clicked.connect(slot)
            row.addWidget(b)
        v.addWidget(self.lbl_robot)
        v.addLayout(row)

        jog = QGroupBox("关节点动")
        g = QGridLayout(jog)
        self.step = QDoubleSpinBox()
        self.step.setRange(0.1, 10)
        self.step.setValue(2.0)
        self.step.setSuffix(" °")
        g.addWidget(QLabel("步长"), 0, 0)
        g.addWidget(self.step, 0, 1)
        for j in range(6):
            g.addWidget(QLabel(f"J{j + 1}"), j + 1, 0)
            for col, sign in ((1, -1), (2, 1)):
                b = QPushButton("−" if sign < 0 else "+")
                b.clicked.connect(lambda _=False, j=j, s=sign: self._jog(j, s))
                g.addWidget(b, j + 1, col)
        v.addWidget(jog)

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

    def _jog(self, joint: int, sign: int):
        if not (r := self._robot()):
            return
        q = list(r.state().q)
        q[joint] += sign * math.radians(self.step.value())
        self._run(lambda: r.move_joint(q, speed=JOG_SPEED, acc=0.5), "E306")

    def _magnet(self, on: bool):
        if r := self._robot():
            c = cfg["robot"]
            self._run(lambda: r.set_do(c["magnet_do"], on, tool=c["magnet_on_tool"]), "E309")

    # ================================================================== 相机
    def _camera_box(self) -> QGroupBox:
        box = QGroupBox("相机")
        v = QVBoxLayout(box)
        self.lbl_camera = QLabel()
        row = QHBoxLayout()
        b_conn = QPushButton("连接")
        b_conn.clicked.connect(lambda: devices.connect("camera"))
        b_cap = QPushButton("拍照（结果显示在主监控页）")
        b_cap.clicked.connect(self._capture)
        row.addWidget(b_conn)
        row.addWidget(b_cap)
        grp = QHBoxLayout()
        self.groups = QComboBox()
        b_load = QPushButton("读取参数组")
        b_load.clicked.connect(self._load_groups)
        b_sel = QPushButton("切换")
        b_sel.clicked.connect(self._select_group)
        grp.addWidget(QLabel("参数组"))
        grp.addWidget(self.groups, 1)
        grp.addWidget(b_load)
        grp.addWidget(b_sel)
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
        c = cfg["robot"]
        self.lbl_robot.setText(f"方式: {'真机 ' + c['host'] if c['backend'] == 'elite' else '仿真'}    "
                               f"状态: {devices.status['robot']}")
        cc = cfg["camera"]
        self.lbl_camera.setText(f"方式: {'Mech-Eye ' + cc['ip'] if cc['backend'] == 'mecheye' else '回放 / 合成数据'}"
                                f"    状态: {devices.status['camera']}")
