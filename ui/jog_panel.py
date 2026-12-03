"""主监控页右侧的机械臂手动操作面板。

- 速度：1~100%，100% = MAX_SPEED rad/s。点动、拖动、运动到目标都用这个速度
- 每个关节一行：[−] 滑条 [+]  实际角度  目标角度输入框
  · 点 − / +：按“步长”转一下
  · 拖动滑条：松开鼠标后转到滑条角度
  · 输入目标角度，点“运动到目标”：6 个关节一起运动到输入的角度（真机先弹窗确认）
- 机械臂必须是“运行中”（已上电松闸）且安全状态正常才会动，否则提示原因
- 碰撞检测（robot/collision.py）：每次运动前先检查整条路径，会撞就不发指令，3D 里用半透明机械臂显示
  撞上的姿态、撞到的连杆标红；拖滑条、改目标角度时 3D 里实时预览目标姿态
- 3D 机械臂的跟随在 monitor.py 的定时刷新里，和这里无关
"""
from __future__ import annotations

import math
import threading

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QGridLayout, QGroupBox, QHBoxLayout, QLabel,
                               QMessageBox, QPushButton, QSlider, QVBoxLayout)

from app.config import cfg
from app.devices import devices
from core.alarms import alarms
from robot import collision
from robot import kinematics as kin
from robot.base import ROBOT_MODES, SAFETY_MODES

MAX_SPEED = 1.0     # 速度 100% 对应的关节速度 rad/s（约 57°/s），手动操作够用
SLIDER_SCALE = 10   # 滑条 1 格 = 0.1°
STEPS_DEG = (0.1, 0.5, 1, 5, 10, 30)


class JogPanel(QGroupBox):
    def __init__(self):
        super().__init__("机械臂手动操作")
        v = QVBoxLayout(self)

        # 速度和步长
        top = QGridLayout()
        self.speed = QSlider(Qt.Horizontal)
        self.speed.setRange(1, 100)
        self.speed.setValue(20)
        self.lbl_speed = QLabel()
        self.lbl_speed.setMinimumWidth(110)
        self.speed.valueChanged.connect(self._speed_text)
        self._speed_text()
        self.step = QComboBox()
        for d in STEPS_DEG:
            self.step.addItem(f"{d}°", d)
        self.step.setCurrentIndex(STEPS_DEG.index(1))
        top.addWidget(QLabel("速度"), 0, 0)
        top.addWidget(self.speed, 0, 1)
        top.addWidget(self.lbl_speed, 0, 2)
        top.addWidget(QLabel("步长"), 1, 0)
        top.addWidget(self.step, 1, 1)
        v.addLayout(top)

        # 每个关节一行
        g = QGridLayout()
        g.setHorizontalSpacing(6)
        for col, text in ((3, "拖动"), (5, "实际"), (6, "目标")):
            h = QLabel(text)
            h.setStyleSheet("color:#9aa4b2; font-size:12px;")
            h.setAlignment(Qt.AlignCenter)
            g.addWidget(h, 0, col)
        self.sliders, self.actual, self.targets, self.buttons = [], [], [], []
        for j in range(6):
            r = j + 1
            lo, hi = np.degrees(kin.JOINT_LIMITS[j])     # 官方限位：J3 ±180°，其余 ±360°
            minus, plus = QPushButton("−"), QPushButton("+")
            for b, sign in ((minus, -1), (plus, 1)):
                b.setFixedWidth(36)
                b.setStyleSheet("padding:4px 0;")
                b.clicked.connect(lambda _=False, j=j, s=sign: self._step(j, s))
            sl = QSlider(Qt.Horizontal)
            sl.setRange(int(lo * SLIDER_SCALE), int(hi * SLIDER_SCALE))
            sl.setMinimumWidth(90)
            sl.setFocusPolicy(Qt.NoFocus)    # 不接受键盘，避免误触发运动
            sl.sliderMoved.connect(lambda val, j=j: self._slider_preview(j, val))
            sl.sliderReleased.connect(lambda j=j: self._slider_go(j))
            act = QLabel("-")
            act.setMinimumWidth(62)
            act.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            tgt = QDoubleSpinBox()
            tgt.setRange(lo, hi)
            tgt.setDecimals(2)
            tgt.setSuffix("°")
            tgt.setMinimumWidth(92)
            tgt.valueChanged.connect(self._target_preview)
            g.addWidget(QLabel(f"J{j + 1}"), r, 0)
            g.addWidget(minus, r, 2)
            g.addWidget(sl, r, 3)
            g.addWidget(plus, r, 4)
            g.addWidget(act, r, 5)
            g.addWidget(tgt, r, 6)
            g.setColumnStretch(3, 1)
            self.sliders.append(sl)
            self.actual.append(act)
            self.targets.append(tgt)
            self.buttons += [minus, plus]
        v.addLayout(g)

        # 目标角度和控制按钮
        row = QHBoxLayout()
        b_read = QPushButton("读取当前角度")
        b_read.setToolTip("把实际角度填进目标输入框")
        b_read.clicked.connect(self._read_current)
        self.b_go = QPushButton("运动到目标")
        self.b_go.setObjectName("primary")
        self.b_go.clicked.connect(self._go_target)
        row.addWidget(b_read)
        row.addWidget(self.b_go)
        v.addLayout(row)
        row = QHBoxLayout()
        b_power = QPushButton("上电松闸")
        b_power.clicked.connect(self._power_on)
        b_unlock = QPushButton("解除保护停止")
        b_unlock.clicked.connect(self._unlock)
        b_stop = QPushButton("停止")
        b_stop.setObjectName("danger")
        b_stop.clicked.connect(self._stop)
        for b in (b_power, b_unlock, b_stop):
            row.addWidget(b)
        v.addLayout(row)

        self.lbl_state = QLabel("机械臂未连接")
        self.lbl_state.setWordWrap(True)
        v.addWidget(self.lbl_state)
        tip = QLabel("拖动滑条后松开鼠标、点 − / +、点“运动到目标”都会让机械臂真实运动。"
                     "急停请按示教器或控制柜上的急停按钮。")
        tip.setStyleSheet("color:#9aa4b2; font-size:12px;")
        tip.setWordWrap(True)
        v.addWidget(tip)
        v.addStretch(1)
        self._q_deg = None          # 最近一次读到的实际角度（度）
        self._targets_filled = False
        # 3D 预览：monitor 页设置。preview(q 弧度, 碰撞连杆) 显示半透明机械臂，preview(None, ()) 隐藏
        self.preview = lambda q, links: None
        self.set_offline()

    # ------------------------------------------------------------------ 刷新
    def speed_rad(self) -> float:
        return MAX_SPEED * self.speed.value() / 100

    def _speed_text(self) -> None:
        self.lbl_speed.setText(f"{self.speed.value()}%（{math.degrees(self.speed_rad()):.0f}°/s）")

    def update_state(self, s, hits=()) -> None:
        """定时刷新（monitor 页调用）：实际角度、滑条位置、状态文字。hits 是当前姿态的碰撞检测结果。"""
        self._q_deg = np.degrees(s.q)
        for w in (*self.sliders, *self.buttons, self.b_go):
            w.setEnabled(True)
        for sl, act, d in zip(self.sliders, self.actual, self._q_deg):
            if sl.isSliderDown():
                continue
            act.setText(f"{d:.1f}°")
            if not s.moving:            # 运动中滑条停在目标处，静止后跟回实际角度
                sl.blockSignals(True)
                sl.setValue(round(d * SLIDER_SCALE))
                sl.blockSignals(False)
        if not self._targets_filled:    # 第一次连上时，把实际角度填进目标框
            self._read_current()
            self._targets_filled = True
        mode = ROBOT_MODES.get(s.robot_mode, s.robot_mode)
        safety = SAFETY_MODES.get(s.safety_mode, s.safety_mode)
        dp, dr = kin.model_error(s.q, s.tcp)
        warn = "" if dp < 2 and dr < 0.5 else "（偏差大：示教器工具坐标是否为 0？）"
        col = ("碰撞预警：" + "；".join(h.text() for h in hits[:3])) if hits else "碰撞检查：当前姿态安全"
        self.lbl_state.setText(f"状态：{mode}　安全：{safety}{'　运动中' if s.moving else ''}\n"
                               f"模型核对：位置差 {dp:.1f} mm，姿态差 {dr:.2f}°{warn}\n{col}")
        self.lbl_state.setStyleSheet("color:#e5484d;" if hits else "")
        self.lbl_state.setToolTip("我们按关节角算出的法兰位置，和控制器报的 TCP 位置之差。\n"
                                  "示教器上工具坐标设为 0 时应小于 1 mm；差得多说明 3D 显示和抓取计算会偏。")

    def set_offline(self) -> None:
        self._q_deg = None
        self._targets_filled = False
        for w in (*self.sliders, *self.buttons, self.b_go):
            w.setEnabled(False)
        for act in self.actual:
            act.setText("-")
        self.lbl_state.setStyleSheet("")
        self.lbl_state.setText("机械臂未连接（设置页选“艾利特真机”，设备页点“连接”）")

    # ------------------------------------------------------------------ 运动
    def _robot(self, need_ready: bool = True):
        """取机械臂对象；need_ready 时还要求已上电松闸、安全状态正常，否则弹窗说明原因。"""
        r = devices.robot
        if r is None or devices.status["robot"] != "已连接":
            QMessageBox.warning(self, "提示", "机械臂未连接")
            return None
        if need_ready:
            s = r.state()
            if s.safety_mode not in (1, 2):
                QMessageBox.warning(self, "提示", f"安全状态是“{SAFETY_MODES.get(s.safety_mode, s.safety_mode)}”，"
                                                "不能运动。排除原因后点“解除保护停止”。")
                return None
            if s.robot_mode != 7:
                QMessageBox.warning(self, "提示", f"机械臂状态是“{ROBOT_MODES.get(s.robot_mode, s.robot_mode)}”，"
                                                "请先点“上电松闸”，等状态变成“运行中”。")
                return None
        return r

    def _move(self, q_deg) -> None:
        """后台线程里让机械臂按当前速度运动到 q_deg（度）。上一个动作没走完时先停下再走新的。

        发指令前先做碰撞检查：从当前角度到目标的整条路径（movej 在关节空间里直线插补）。
        """
        if not (r := self._robot()):
            self.preview(None, ())
            return
        q = [math.radians(d) for d in q_deg]
        if not kin.within_limits(q):
            bad = [f"J{i + 1} {d:.1f}°（限位 {lo:.0f}~{hi:.0f}°）" for i, (d, (lo, hi))
                   in enumerate(zip(q_deg, np.degrees(kin.JOINT_LIMITS))) if not lo <= d <= hi]
            QMessageBox.warning(self, "超出关节限位", "目标角度超出关节限位，已取消：\n" + "\n".join(bad))
            self.sync_sliders()
            return
        res = collision.checker().check_path(r.state().q, q)
        if res is not None:
            q_hit, hits = res
            self.preview(q_hit, {h.link for h in hits})
            QMessageBox.warning(self, "碰撞检查", "这次运动的路径上会发生碰撞，已取消，机械臂没有动。\n\n"
                                + "\n".join(h.text() for h in hits[:6])
                                + "\n\n3D 里半透明的机械臂是路径上第一个碰撞的姿态，红色是撞到的部位。")
            self.sync_sliders()
            return
        self.preview(None, ())
        speed = self.speed_rad()
        acc = max(0.5, 2 * speed)

        def work():
            try:
                if r.state().moving:
                    r.stop()
                r.move_joint(q, speed=speed, acc=acc)
            except Exception as e:
                alarms.raise_("E306", str(e))
        threading.Thread(target=work, daemon=True).start()

    def _step(self, joint: int, sign: int) -> None:
        if self._q_deg is None:
            return
        q = list(self._q_deg)
        q[joint] += sign * self.step.currentData()
        self._move(q)

    def _slider_go(self, joint: int) -> None:
        if self._q_deg is None:
            return
        q = list(self._q_deg)
        q[joint] = self.sliders[joint].value() / SLIDER_SCALE
        self._move(q)

    def _slider_preview(self, joint: int, val: int) -> None:
        """拖动滑条时：3D 里预览松开后的姿态，会撞就标红。"""
        if self._q_deg is None:
            return
        q = list(self._q_deg)
        q[joint] = val / SLIDER_SCALE
        hits = collision.checker().check(np.radians(q))
        self.actual[joint].setText(f"→{q[joint]:.1f}°" + (" ⚠" if hits else ""))
        self.preview(np.radians(q), {h.link for h in hits})

    def _target_preview(self) -> None:
        """改目标角度时：3D 里预览目标姿态（和实际角度相同就不显示）。"""
        if self._q_deg is None:
            return
        q = [t.value() for t in self.targets]
        if max(abs(a - b) for a, b in zip(q, self._q_deg)) < 0.05:
            self.preview(None, ())
            return
        hits = collision.checker().check(np.radians(q))
        self.preview(np.radians(q), {h.link for h in hits})

    def sync_sliders(self) -> None:
        """滑条回到实际角度（运动被取消时用）。"""
        if self._q_deg is None:
            return
        for sl, d in zip(self.sliders, self._q_deg):
            sl.blockSignals(True)
            sl.setValue(round(d * SLIDER_SCALE))
            sl.blockSignals(False)

    def _read_current(self) -> None:
        if self._q_deg is not None:
            for t, d in zip(self.targets, self._q_deg):
                t.setValue(round(float(d), 2))

    def _go_target(self) -> None:
        q = [t.value() for t in self.targets]
        if cfg["robot"]["backend"] == "elite":
            text = "  ".join(f"J{i + 1} {d:.2f}°" for i, d in enumerate(q))
            if QMessageBox.question(self, "确认", f"机械臂将以 {self.speed.value()}% 速度运动到：\n{text}\n\n"
                                                 "请确认周围安全、路径上没有障碍物。") != QMessageBox.Yes:
                return
        self._move(q)

    def _run(self, func, code: str) -> None:
        def work():
            try:
                func()
            except Exception as e:
                alarms.raise_(code, str(e))
        threading.Thread(target=work, daemon=True).start()

    def _power_on(self) -> None:
        if r := self._robot(need_ready=False):
            self._run(r.power_on, "E302")

    def _unlock(self) -> None:
        if r := self._robot(need_ready=False):
            self._run(r.unlock_protective_stop, "E304")

    def _stop(self) -> None:
        if devices.robot:
            devices.robot.stop()
