"""主界面：左边 2D 图（有图时才显示），中间 3D 场景（机械臂实时动作 + 点云），右边手动操作 / 轨迹规划，
右侧第一页“拍照识别”：拍照、识别按钮，工件种类、抓取数、点云位置。

M0/M1 阶段：3D 机械臂跟随机械臂（仿真或真机）实时运动；点“拍照”，结果显示在 2D 图和 3D 点云里：
ROI（视觉页设置）里的点按高度着色，框外的点暗灰色，ROI 线框也画出来。视觉页改了 ROI，这里跟着更新。
点“识别”：用视觉页选的识别方式识别这一张，识别出的工件叠在 3D 点云上（绿 = 正、红 = 反，序号 = 抓取顺序）；
“工件”下拉框选这次料框里是哪种工件（自研识别只用它的正、反两个模型，快），“全部”= 让程序自己判断种类。
“抓取数”（1~10）：每次识别输出几个抓取目标，自研识别找到这么多个就停。
视觉页“识别测试”的结果也同步到这里（连同那一帧点云）。识别结果按工件库里的抓取点算出抓取位姿，
交给右侧“轨迹规划”（vision/pick.py）。
“点云位置…”：手眼标定之前手动调相机的示意摆放（vision/calib.py），让点云和 3D 料框对上。
右侧“机械臂手动操作”（ui/jog_panel.py）：速度调节、关节 −/+、拖动滑条、输入目标角度运动。
每次刷新都对当前姿态做一次碰撞检查（robot/collision.py），撞到的连杆在 3D 里标红。
右侧第二页“轨迹规划”（ui/traj_panel.py）：给定抓取点规划避障轨迹，3D 里总览、预演、逐点 / 连续执行。
停止在右侧手动操作面板，复位报警在“记录”页；启动 / 暂停等自动流程按钮在 M7 阶段再加。
"""
from __future__ import annotations

import logging

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QPainter
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import (QApplication, QComboBox, QFormLayout, QHBoxLayout, QLabel, QPushButton, QSpinBox, QSplitter, QTabWidget,
                               QVBoxLayout, QWidget)

from app.config import cfg, save_local
from app.devices import devices
from core.alarms import alarms
from robot import collision
from ui import i18n
from ui.jog_panel import JogPanel
from ui.traj_panel import TrajPanel
from ui.widgets import ImageView
from vision import calib, pick
from vision import roi as roi_mod
from vision.matching import base as matching

log = logging.getLogger(__name__)


class _Loading3D(QOpenGLWidget):
    """3D 视图加载前的占位。必须也是 OpenGL 控件：窗口显示后才第一次放进 OpenGL 控件（3D 视图），
    Qt 会把整个窗口重建成 OpenGL 窗口，看起来就是打开时闪一下；占位先用 OpenGL，换成 3D 视图时就不重建了。"""

    def paintGL(self) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#1e2228"))
        p.setPen(QColor("#8f99a6"))
        p.drawText(self.rect(), Qt.AlignCenter, i18n.tr("3D 视图加载中……"))
        p.end()


class MonitorPage(QWidget):
    def __init__(self):
        super().__init__()
        self.scene = None  # 3D 视图，窗口显示后由 init_3d() 创建
        self.frame = None  # 最近一次拍照
        self.matches = []  # 这一帧的识别结果
        self.match_text = ""

        self.img = ImageView("本帧没有 2D 图像")
        self.img.setVisible(False)               # 拍到带 2D 图的照片后才显示
        self.view3d_holder = _Loading3D()
        self.split = QSplitter()
        self.split.addWidget(self.img)
        self.split.addWidget(self.view3d_holder)
        self.jog = JogPanel()
        self.traj = TrajPanel(self.jog)
        # 右侧第一页：拍照、识别
        self.b_cap = QPushButton("拍照")
        self.b_cap.setObjectName("primary")
        self.b_cap.setMinimumSize(140, 40)
        self.b_cap.setToolTip("相机拍一张：真相机或回放（模拟环境）都可以，结果显示在 2D 图和 3D 里")
        self.b_cap.clicked.connect(self.capture)
        self.b_match = QPushButton("识别")
        self.b_match.setMinimumSize(110, 40)
        self.b_match.setToolTip("识别这一张里的工件和正反面（识别方式在“视觉”页选）")
        self.b_match.clicked.connect(self.recognize)
        self.kind_box = QComboBox()
        self.kind_box.setMinimumHeight(40)
        self.kind_box.setToolTip("料框里是哪种工件；“全部”= 用工件库里所有模型，同时判断种类（慢）")
        self._fill_kinds()
        self.kind_box.activated.connect(self._kind_changed)
        self.count_box = QSpinBox()
        self.count_box.setRange(1, 10)
        self.count_box.setMinimumHeight(40)
        self.count_box.setValue(int((cfg.get("matcher") or {}).get("count", 5)))
        self.count_box.setToolTip("每次识别输出几个抓取目标（1~10）。自研识别找到这么多个就停：越少越快")
        self.count_box.valueChanged.connect(self._count_changed)
        self.lbl_cap = QLabel("点“拍照”拍一张，再点“识别”；ROI 在“视觉”页设置")
        self.lbl_cap.setStyleSheet("color:#8f99a6;")
        self.lbl_cap.setWordWrap(True)
        b_mount = QPushButton("点云位置…")
        b_mount.setMinimumHeight(40)
        b_mount.setToolTip("手眼标定之前，调点云在 3D 里的摆放（相机位置、朝向），让它和 3D 料框对上")
        b_mount.clicked.connect(self._mount)
        cap_page = QWidget()
        cv = QVBoxLayout(cap_page)
        row = QHBoxLayout()
        row.addWidget(self.b_cap)
        row.addWidget(self.b_match)
        cv.addLayout(row)
        form = QFormLayout()
        form.addRow("工件", self.kind_box)
        form.addRow("抓取数", self.count_box)
        cv.addLayout(form)
        cv.addWidget(b_mount)
        cv.addWidget(self.lbl_cap)
        cv.addStretch(1)

        self.tabs = QTabWidget()                  # 右侧：拍照识别 / 手动操作 / 轨迹规划
        self.tabs.addTab(cap_page, "拍照识别")
        self.tabs.addTab(self.jog, "手动操作")
        self.tabs.addTab(self.traj, "轨迹规划")
        self.tabs.setMinimumWidth(400)
        self.split.addWidget(self.tabs)
        self.split.setSizes([400, 800, 440])
        roi_mod.on_change(self._show_frame)       # 视觉页改了 ROI，点云和框跟着更新
        calib.on_change(self._show_frame)         # 点云位置改了
        matching.on_result(self._on_result)       # 视觉页“识别测试”的结果同步过来

        lay = QVBoxLayout(self)
        lay.addWidget(self.split, 1)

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
        from vision.matching.own import preload
        preload()                                 # 后台准备工件库模型，第一次识别不用等
        if not self.scene.official_model:
            log.warning("未找到 resources/robot/link*.stl，3D 机械臂使用简化模型（运行 tools/urdf_to_links.py 生成）")

    def _preview(self, q, links) -> None:
        """手动操作面板的 3D 预览：q 为 None 时隐藏。"""
        if q is None:
            self.scene.hide_ghost()
        else:
            self.scene.show_ghost(q, links)

    def _tick(self) -> None:
        robot = devices.robot
        s = robot.state() if robot is not None else None
        if s is None or not s.connected:
            self.jog.set_offline()
            return
        hits = collision.checker().check(s.q)       # 当前姿态的碰撞检查，约 1 ms
        self.jog.update_state(s, hits)
        if self.scene is not None:
            if s.moving:                            # 机械臂真在动时不要虚影，虚影只给 3D 预演用
                self.scene.hide_ghost()
            c = cfg["robot"]
            magnet = bool(s.digital_out >> (c["magnet_do"] + (16 if c["magnet_on_tool"] else 0)) & 1)
            self.scene.set_joints(s.q, alarm=s.safety_mode not in (1, 2, -1), magnet_on=magnet,
                                  hit_links={h.link for h in hits})

    def capture(self) -> None:
        """拍一张照，显示 2D 图和点云。"""
        cam = devices.camera
        if cam is None or devices.status["camera"] != "已连接":
            self.lbl_cap.setText(f"相机未连接（{devices.status['camera']}），在“设备”页连接相机")
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            frame = cam.capture()
        except Exception as e:
            alarms.raise_("E102", str(e))
            self.lbl_cap.setText(f"拍照失败：{e}")
            return
        finally:
            QApplication.restoreOverrideCursor()
        self.frame, self.matches, self.match_text = frame, [], ""
        self._show_frame()

    def _mount(self) -> None:
        from ui.mount_dialog import MountDialog
        MountDialog(self, self.frame, roi_mod.load_roi()).exec()

    def _fill_kinds(self) -> None:
        from vision.matching.own import kinds
        cur = ((cfg.get("matcher") or {}).get("own") or {}).get("kind", "")
        self.kind_box.clear()
        self.kind_box.addItem("全部", "")
        for k in kinds():
            self.kind_box.addItem(k, k)
        self.kind_box.setCurrentIndex(max(0, self.kind_box.findData(cur)))

    def _kind_changed(self) -> None:
        save_local({"matcher": {"own": {"kind": self.kind_box.currentData()}}})

    def _count_changed(self, v: int) -> None:
        save_local({"matcher": {"count": v}})
        cfg.setdefault("matcher", {})["count"] = v
        if self.matches:
            self._show_frame()                  # 已有识别结果：抓取目标按新数量重列

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._fill_kinds()                      # 工件库页可能新加了工件

    def recognize(self) -> None:
        """识别最近一次拍的照片，结果叠在 3D 点云上。"""
        import time
        from vision.matching.base import MatchError, create
        try:
            m = create()
        except MatchError as e:
            self.lbl_cap.setText(f"识别失败：{e}")
            return
        if m.needs_frame and self.frame is None:
            self.lbl_cap.setText("先点“拍照”")
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        t0 = time.perf_counter()
        try:
            res = m.match(self.frame if m.needs_frame else None)
        except MatchError as e:
            self.lbl_cap.setText(f"识别失败：{e}")
            return
        except Exception as e:
            log.exception("识别出错")
            self.lbl_cap.setText(f"识别出错：{e}")
            return
        finally:
            m.close()
            QApplication.restoreOverrideCursor()
        dt = time.perf_counter() - t0
        # 显示走 _on_result，和视觉页一样；MVlite 自己拍照，用它发回来的点云
        matching.publish(self.frame if m.needs_frame else m.frame, res)
        self.lbl_cap.setText(f"{m.name}，耗时 {dt:.1f} 秒：{self.match_text}")

    def _on_result(self, frame, res) -> None:
        """识别完成（主界面或视觉页）：显示这一帧和识别结果，算抓取位姿交给轨迹规划。"""
        if frame is not None:
            self.frame = frame
        self.matches = res
        if res:
            sides = [r.side for r in res]
            items = "  ".join(f"{i + 1}.{r.extra.get('name', '')}{r.side} {r.score:.2f}"
                              for i, r in enumerate(res[:10]))
            self.match_text = f"识别到 {len(res)} 个（正 {sides.count('正')}、反 {sides.count('反')}）：{items}"
        else:
            self.match_text = "没有识别到工件"
        self._show_frame()

    def _show_frame(self) -> None:
        """显示最近一次拍照：2D 图（ROI 外压暗）、3D 点云（ROI 内着色）和 ROI 框。"""
        f = self.frame
        if f is None:
            return
        roi = roi_mod.load_roi()
        organized = f.points.ndim == 3 and f.points.shape[0] > 1
        has_img = organized and f.color is not None and f.color.shape[:2] == f.points.shape[:2]
        self.img.setVisible(has_img)
        if has_img:
            self.img.set_image(f.color, roi.mask(f.points) if roi else None)
        pts = f.points.reshape(-1, 3)
        T = calib.camera_to_base()
        res = self.matches
        if self.scene is not None:
            self.scene.set_point_cloud(pts, T, roi=roi)
            if res and all("points" in r.extra for r in res):
                colors = ["#3ddc97" if r.side == "正" else "#e5484d" if r.side == "反" else "#f5a524" for r in res]
                self.scene.show_matches([r.extra["points"] for r in res], colors,
                                        [str(i + 1) for i in range(len(res))], T)
        targets = pick.targets(res, T) if res else []
        if self.scene is not None and any("grasps" in r.extra for r in res or []):
            # 识别软件给了抓取点（MVlite）：画出每个工件的抓取点；没有模型点时序号标在首选抓取点旁边
            texts = [] if all("points" in r.extra for r in res) else [str(t.index) for t in targets]
            self.scene.show_grasp_poses([t.poses for t in targets], texts)
        self.traj.set_targets(targets)     # 点云位置改了，抓取位姿跟着变
        if self.match_text:
            self.lbl_cap.setText(self.match_text)
            return
        valid = f.valid_points()
        n = int(roi.mask(valid).sum()) if roi else len(valid)
        self.lbl_cap.setText(f"拍照：有效点 {len(valid)}，ROI 内 {n} 点"
                             + ("（ROI 还是默认框，到“视觉”页调整）" if roi and roi_mod.is_default() else ""))
