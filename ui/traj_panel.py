"""主界面右侧的"轨迹规划"面板：给定抓取点 → 规划避障轨迹 → 3D 里总览 → 预演 → 逐点或连续执行。

- 抓取位姿（6D：X Y Z + Rx Ry Rz）：原点 = 工件表面抓取点，Z = 表面法向朝外，X/Y 随工件；现在手动输入或随机生成，
  以后由视觉识别给出（工件位姿 × 工件模型上的抓取点）。放置位也是 6D（config 的 scene.place），放下时工件正好到位
- 规划：robot/planner.py（分段 + RRT-Connect 绕障 + 捷径简化），在后台线程里算，不卡界面
- 3D：电磁铁末端的轨迹折线 + 编号路点，不同的段不同颜色；点表格里的一行，半透明机械臂停到那个路点
- 手动调整：选中一个路点，改 X/Y/Z 后点“移动路点”（姿态不变，检查够得到、不碰撞），或“删除路点”。
  直线段（下降抓取、提起、下降放置、离开）和直线段起点由抓取 / 放置位姿决定，不能调
- 预演：半透明机械臂在 3D 里把整条轨迹走一遍，真机不动
- 执行：
  · 逐点：每个路点停一下再走下一个（调试用）；"下一点"一次只走一个点
  · 连续：一次下发整段脚本，关节路点带交融半径不停顿，直线段用 movel（生产用）
  速度用"手动操作"页的速度滑条；执行前核对机械臂还在规划起点
"""
from __future__ import annotations

import threading

import numpy as np
from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QDoubleSpinBox, QGridLayout, QGroupBox, QHBoxLayout,
                               QHeaderView, QLabel, QMessageBox, QPushButton, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from app.config import cfg
from app.devices import devices
from core.alarms import alarms
from robot import kinematics as kin
from robot import planner as planning

LINE_SPEED = 0.25       # 速度 100% 时直线运动的速度 m/s


class _Bridge(QObject):
    """后台线程 → 界面线程。"""
    planned = Signal(object, str)       # (Plan 或 None, 错误信息)
    progress = Signal(int, int)         # (第几次执行, 执行到第几个路点；-1 = 结束)
    message = Signal(int, str)          # (第几次执行, 文字)


class TrajPanel(QWidget):
    def __init__(self, jog):
        super().__init__()
        self.jog = jog                  # 手动操作面板：用它的速度和"机械臂能不能动"的检查
        self.scene = None               # 3D 场景，monitor 页设置
        self.plan: planning.Plan | None = None
        self.next_idx = 0               # "下一点"要走的路点
        self._stop = threading.Event()
        self._busy = False
        self._run_id = 0                # 第几次执行：点“停止”后旧的后台线程发来的消息就不理了
        self.bridge = _Bridge()
        self.bridge.planned.connect(self._on_planned)
        self.bridge.progress.connect(self._on_progress)
        self.bridge.message.connect(lambda rid, t: rid == self._run_id and self.lbl.setText(t))
        v = QVBoxLayout(self)

        # 抓取点
        box = QGroupBox("抓取位姿 6D（基座坐标系）")
        g = QGridLayout(box)
        b = cfg["scene"]["bin"]
        bx, by = b["center_xy"]
        bottom = b.get("top_z", 0.0) - b["size"][2] + b.get("wall", 0.01)
        self.inp = {}
        for i, (key, text, val, lo, hi, suf) in enumerate((
                ("x", "X", bx * 1000, -2000, 2000, " mm"), ("y", "Y", by * 1000, -2000, 2000, " mm"),
                ("z", "Z", (bottom + 0.02) * 1000, -1000, 1500, " mm"), ("rx", "Rx", 0, -180, 180, "°"),
                ("ry", "Ry", 0, -180, 180, "°"), ("rz", "Rz", 0, -180, 180, "°"))):
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(1)
            sp.setSuffix(suf)
            sp.setValue(val)
            self.inp[key] = sp
            g.addWidget(QLabel(text), i % 3, (i // 3) * 2)       # 左列 X Y Z，右列 Rx Ry Rz
            g.addWidget(sp, i % 3, (i // 3) * 2 + 1)
        tip = ("原点 = 工件表面上的抓取点；Z 轴 = 表面法向（朝外），电磁铁沿 −Z 吸上去；\n"
               "X、Y 轴随工件转动，决定放置时工件的朝向。Rx Ry Rz 是 RPY 角，和示教器、Mech-Vision 一样")
        box.setToolTip(tip)
        b_rand = QPushButton("随机抓取位姿")
        b_rand.setToolTip("在料框里随机取一个位姿（离框壁 8 cm 以上，表面倾斜 15° 以内，绕 Z 任意），模拟视觉识别结果")
        b_rand.clicked.connect(self._random_grasp)
        g.addWidget(b_rand, 3, 0, 1, 4)
        v.addWidget(box)

        # 规划、预演、执行
        row = QHBoxLayout()
        self.b_plan = QPushButton("规划轨迹")
        self.b_plan.setObjectName("primary")
        self.b_plan.clicked.connect(self._do_plan)
        self.b_preview = QPushButton("3D 预演")
        self.b_preview.clicked.connect(self._preview)
        row.addWidget(self.b_plan)
        row.addWidget(self.b_preview)
        v.addLayout(row)
        row = QHBoxLayout()
        self.mode = QComboBox()
        self.mode.addItems(["逐点（每点停）", "连续（交融不停）"])
        self.b_run = QPushButton("执行")
        self.b_run.clicked.connect(self._run)
        self.b_next = QPushButton("下一点")
        self.b_next.clicked.connect(self._next)
        b_stop = QPushButton("停止")
        b_stop.setObjectName("danger")
        b_stop.clicked.connect(self._halt)
        for w in (self.mode, self.b_run, self.b_next, b_stop):
            row.addWidget(w)
        v.addLayout(row)

        self.lbl = QLabel("输入抓取点后点“规划轨迹”")
        self.lbl.setWordWrap(True)
        v.addWidget(self.lbl)

        # 路点表
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["#", "段", "X mm", "Y mm", "Z mm", "运动 / 动作"])
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.itemSelectionChanged.connect(self._on_select)
        v.addWidget(self.table, 1)

        # 手动调整选中的路点
        ed = QHBoxLayout()
        self.edit_xyz = []
        for name in "XYZ":
            sp = QDoubleSpinBox()
            sp.setRange(-2000, 2000)
            sp.setDecimals(0)
            sp.setSingleStep(10)
            sp.setSuffix(" mm")
            sp.setToolTip(f"选中路点电磁铁末端的 {name}（基座坐标系）")
            self.edit_xyz.append(sp)
            ed.addWidget(QLabel(name))
            ed.addWidget(sp, 1)
        v.addLayout(ed)
        self.b_move_pt = QPushButton("移动路点")
        self.b_move_pt.clicked.connect(self._move_point)
        self.b_del_pt = QPushButton("删除路点")
        self.b_del_pt.clicked.connect(self._delete_point)
        row = QHBoxLayout()
        row.addWidget(self.b_move_pt)
        row.addWidget(self.b_del_pt)
        v.addLayout(row)
        self.lbl_edit = QLabel("选中表格里的一个路点，可以改坐标后“移动路点”，或“删除路点”")
        self.lbl_edit.setWordWrap(True)
        self.lbl_edit.setStyleSheet("color:#8f99a6;")
        v.addWidget(self.lbl_edit)

        self._anim = QTimer(self)
        self._anim.timeout.connect(self._anim_step)
        self._anim_qs = []
        self._set_buttons()

    # ------------------------------------------------------------------ 抓取点
    def grasp(self) -> np.ndarray:
        """输入框里的 6D 抓取位姿 → 4x4 矩阵（米、弧度）。"""
        p = [self.inp[k].value() / 1000 for k in "xyz"]
        r = np.radians([self.inp[k].value() for k in ("rx", "ry", "rz")])
        return kin.pose6_to_matrix([*p, *r], "rpy")

    def _random_grasp(self) -> None:
        b = cfg["scene"]["bin"]
        sx, sy, sz = b["size"]
        bx, by = b["center_xy"]
        bottom = b.get("top_z", 0.0) - sz + b.get("wall", 0.01)
        rng = np.random.default_rng()
        self.inp["x"].setValue((bx + rng.uniform(-1, 1) * (sx / 2 - 0.08)) * 1000)
        self.inp["y"].setValue((by + rng.uniform(-1, 1) * (sy / 2 - 0.08)) * 1000)
        self.inp["z"].setValue((bottom + rng.uniform(0.01, 0.10)) * 1000)
        tilt, az = rng.uniform(0, 15), np.radians(rng.uniform(-180, 180))
        self.inp["rx"].setValue(tilt * np.cos(az))
        self.inp["ry"].setValue(tilt * np.sin(az))
        self.inp["rz"].setValue(rng.uniform(-180, 180))

    # ------------------------------------------------------------------ 规划
    def _current_q(self):
        r = devices.robot
        if r is None or devices.status["robot"] != "已连接":
            return None
        return np.array(r.state().q, float)

    def _do_plan(self) -> None:
        q0 = self._current_q()
        if q0 is None:
            QMessageBox.warning(self, "提示", "机械臂未连接（规划要从机械臂当前姿态出发）")
            return
        g = self.grasp()
        self._busy = True
        self._set_buttons()
        self.lbl.setText("正在规划……")

        def work():
            try:
                self.bridge.planned.emit(planning.planner().plan_pick(q0, g), "")
            except planning.PlanError as e:
                self.bridge.planned.emit(None, str(e))
            except Exception as e:      # 程序错误也要让界面恢复
                self.bridge.planned.emit(None, f"规划出错：{e}")
        threading.Thread(target=work, daemon=True).start()

    def _on_planned(self, plan, err: str) -> None:
        self._busy = False
        self.plan, self.next_idx = plan, 0
        self.table.setRowCount(0)
        if plan is None:
            self.lbl.setText("规划失败：" + err)
            self.lbl.setStyleSheet("color:#e5484d;")
            if self.scene:
                self.scene.clear_path()
            self._set_buttons()
            return
        self.lbl.setStyleSheet("")
        self.lbl.setText("\n".join(plan.info))
        self._show_plan()
        self._set_buttons()

    def _show_plan(self, select: int = -1) -> None:
        """路点表 + 3D 轨迹按 self.plan 重画（规划完、手动调整后都调用）。"""
        plan = self.plan
        tl = planning.planner().chk.tool_len
        tips = plan.tip_positions(tl)
        self.table.setRowCount(len(plan.points))
        for i, (w, p) in enumerate(zip(plan.points, tips)):
            kind = w.action or ("直线" if w.linear else "")
            if w.manual:
                kind = (kind + " 手动").strip()
            vals = [str(i + 1), w.seg, *(f"{v * 1000:.0f}" for v in p), kind]
            for c, text in enumerate(vals):
                it = QTableWidgetItem(text)
                it.setTextAlignment(Qt.AlignCenter)
                it.setToolTip("关节角(°)：" + "  ".join(f"{d:.1f}" for d in np.degrees(w.q)))
                self.table.setItem(i, c, it)
        if self.scene:
            start = (kin.fk(plan.q_start) @ planning._tool(tl))[:3, 3]
            self.scene.show_path(start, tips, [w.seg for w in plan.points],
                                 frames=[self.grasp(), planning.planner().place_pose()])   # 抓取、放置位姿的坐标轴
        if 0 <= select < len(plan.points):
            self.table.selectRow(select)

    def _on_select(self) -> None:
        self._set_buttons()
        i = self._selected()
        if i < 0:
            return
        w = self.plan.points[i]
        tip = (kin.fk(w.q) @ planning._tool(planning.planner().chk.tool_len))[:3, 3]
        for sp, v in zip(self.edit_xyz, tip):
            sp.setValue(v * 1000)
        why = planning.planner().editable(self.plan, i)
        self.lbl_edit.setText(f"第 {i + 1} 个路点：" + (why or "可以调整，改坐标后点“移动路点”，或“删除路点”"))
        if self.scene:
            self.scene.show_ghost(w.q)
            self.scene.mark_path_point(tip)

    # ------------------------------------------------------------------ 手动调整路点
    def _selected(self) -> int:
        rows = self.table.selectionModel().selectedRows()
        return rows[0].row() if rows and self.plan is not None and rows[0].row() < len(self.plan.points) else -1

    def _edit_point(self, func, done_text: str) -> None:
        i = self._selected()
        if i < 0:
            return
        if 0 < self.next_idx and i < self.next_idx:
            QMessageBox.warning(self, "提示", "这个路点已经走过了，请重新规划后再调整")
            return
        try:
            func(i)
        except planning.PlanError as e:
            QMessageBox.warning(self, "不能调整", str(e))
            return
        self._show_plan(min(i, len(self.plan.points) - 1))
        self.lbl_edit.setText(done_text.format(n=i + 1) + "，已检查够得到、不碰撞")

    def _move_point(self) -> None:
        xyz = [sp.value() / 1000 for sp in self.edit_xyz]
        self._edit_point(lambda i: planning.planner().move_waypoint(self.plan, i, xyz), "第 {n} 个路点已移动")

    def _delete_point(self) -> None:
        self._edit_point(lambda i: planning.planner().delete_waypoint(self.plan, i), "第 {n} 个路点已删除")

    # ------------------------------------------------------------------ 预演
    def _preview(self) -> None:
        """半透明机械臂沿轨迹走一遍：关节角每 3° 一帧。"""
        if self.plan is None or self.scene is None:
            return
        qs = [self.plan.q_start] + [w.q for w in self.plan.points]
        frames = []
        for a, b in zip(qs[:-1], qs[1:]):
            n = max(1, int(np.ceil(np.degrees(np.max(np.abs(b - a))) / 3)))
            frames += [a + (b - a) * k / n for k in range(1, n + 1)]
        self._anim_qs = frames
        self._anim.start(30)

    def _anim_step(self) -> None:
        if not self._anim_qs:
            self._anim.stop()
            QTimer.singleShot(800, lambda: self.scene and self.scene.hide_ghost())
            return
        self.scene.show_ghost(self._anim_qs.pop(0))

    # ------------------------------------------------------------------ 执行
    def _ready(self, from_start: bool):
        """执行前检查：有轨迹、机械臂能动、机械臂在该在的位置。返回机械臂对象或 None。"""
        if self.plan is None:
            return None
        r = self.jog._robot()
        if r is None:
            return None
        q_now = np.array(r.state().q)
        q_expect = self.plan.q_start if from_start else (
            self.plan.points[self.next_idx - 1].q if self.next_idx > 0 else self.plan.q_start)
        if np.degrees(np.max(np.abs(q_now - q_expect))) > 1.0:
            QMessageBox.warning(self, "提示", "机械臂已经不在轨迹的起点（或上一个路点）上，请重新规划")
            return None
        return r

    def _confirm(self, text: str) -> bool:
        if cfg["robot"]["backend"] != "elite":
            return True
        return QMessageBox.question(self, "确认", text + "\n\n请确认周围安全，手放在急停按钮上。") == QMessageBox.Yes

    def _run(self) -> None:
        if not (r := self._ready(from_start=self.next_idx == 0)):
            return
        continuous = self.mode.currentIndex() == 1
        rest = len(self.plan.points) - self.next_idx
        if continuous and self.next_idx > 0:
            QMessageBox.warning(self, "提示", "连续模式只能从轨迹起点开始，请重新规划")
            return
        if not self._confirm(f"机械臂将以 {self.jog.speed.value()}% 速度{'连续' if continuous else '逐点'}"
                             f"执行剩下的 {rest} 个路点。"):
            return
        self._start(r, self.next_idx, len(self.plan.points), continuous)

    def _next(self) -> None:
        if self.plan is None or self.next_idx >= len(self.plan.points):
            return
        if not (r := self._ready(from_start=False)):
            return
        if self.next_idx == 0 and not self._confirm("机械臂将逐点执行轨迹，每点一下走一个路点。"):
            return
        self._start(r, self.next_idx, self.next_idx + 1, False)

    def _start(self, r, i0: int, i1: int, continuous: bool) -> None:
        self._stop = stop = threading.Event()      # 每次执行一个新的停止标志
        self._run_id += 1
        rid = self._run_id
        self._busy = True
        self._set_buttons()
        plan, rcfg = self.plan, cfg["robot"]
        speed = self.jog.speed_rad()
        acc = max(0.5, 2 * speed)
        line_speed = LINE_SPEED * self.jog.speed.value() / 100
        blend = (cfg.get("planning") or {}).get("blend_m", 0.05)

        def work():
            try:
                if continuous:
                    self.bridge.message.emit(rid, "连续执行中……")
                    r.run_program(planning.to_program(plan, rcfg, speed, acc, line_speed, blend))
                    if not r.wait_done(600, cancel=stop):
                        raise RuntimeError(_why_stopped(r, stop))
                    self.bridge.progress.emit(rid, len(plan.points) - 1)
                else:
                    for i in range(i0, i1):
                        if stop.is_set():
                            break
                        w = plan.points[i]
                        if w.linear:
                            r.move_line(kin.matrix_to_pose6(kin.fk(w.q)), speed=line_speed, acc=acc / 2)
                        else:
                            r.move_joint(w.q, speed=speed, acc=acc)
                        if not r.wait_done(120, cancel=stop):
                            raise RuntimeError(f"第 {i + 1} 个路点没有走到：{_why_stopped(r, stop)}")
                        if w.action:
                            r.set_do(rcfg["magnet_do"], w.action == "吸合", tool=rcfg["magnet_on_tool"])
                            stop.wait(0.3)
                        self.bridge.progress.emit(rid, i)
            except Exception as e:
                if not stop.is_set():                   # 点“停止”引起的中断不算报警
                    alarms.raise_("E306", str(e))
                self.bridge.message.emit(rid, f"执行中断：{e}。处理好以后（急停要先复位、再上电松闸），"
                                              "点“规划轨迹”从当前位置重新规划")
            finally:
                self.bridge.progress.emit(rid, -1)
        threading.Thread(target=work, daemon=True).start()

    def _on_progress(self, rid: int, i: int) -> None:
        if rid != self._run_id:         # 已经点过“停止”的旧执行，不再更新界面
            return
        if i < 0:
            self._busy = False
            self._set_buttons()
            return
        self.next_idx = i + 1
        self.table.selectRow(i)
        done = self.next_idx >= len(self.plan.points)
        self.lbl.setText(f"已走到第 {i + 1} / {len(self.plan.points)} 个路点"
                         f"（{self.plan.points[i].seg}）" + ("，轨迹执行完成" if done else ""))

    def _halt(self) -> None:
        """停止：机械臂减速停下；界面马上恢复，可以重新规划（急停后也一样）。"""
        self._stop.set()
        self._anim.stop()
        was_busy = self._busy
        self._run_id += 1               # 后台线程之后发来的消息都不理
        self._busy = False
        self._set_buttons()
        if self.scene:
            self.scene.hide_ghost()
        err = ""
        if devices.robot:
            try:
                devices.robot.stop()
            except Exception as e:      # 急停后脚本端口可能被控制器断开，停止指令发不出去也不要卡住界面
                err = f"（停止指令没发出去：{e}）"
        if was_busy:
            self.lbl.setText("已停止" + err + "。机械臂已不在原轨迹上，点“规划轨迹”从当前位置重新规划")

    def _set_buttons(self) -> None:
        has = self.plan is not None
        self.b_plan.setEnabled(not self._busy)
        for b in (self.b_preview, self.b_run, self.b_next):
            b.setEnabled(has and not self._busy)
        i = self._selected()
        ok = has and not self._busy and i >= 0 and not planning.planner().editable(self.plan, i)
        for b in (self.b_move_pt, self.b_del_pt, *self.edit_xyz):
            b.setEnabled(ok)


def _why_stopped(r, stop) -> str:
    """动作没完成的原因（给界面提示用）。"""
    from robot.base import ROBOT_MODES, SAFETY_MODES
    if stop.is_set():
        return "被停止"
    s = r.state()
    if not s.connected:
        return "机械臂断开连接"
    if s.safety_mode not in (1, 2):
        return f"安全状态“{SAFETY_MODES.get(s.safety_mode, s.safety_mode)}”"
    if s.robot_mode != 7:
        return f"机械臂状态“{ROBOT_MODES.get(s.robot_mode, s.robot_mode)}”"
    return "机械臂停下了但动作没完成（急停、示教器停止或超时）"
