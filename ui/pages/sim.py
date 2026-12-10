"""视觉页：拍照、现场数据（场景）管理、料框 ROI 设置、抓取点预览，以及一键切换模拟环境。

使用流程：
1. 拍照：连着真相机时点“拍照”，照片和点云存进左边选中的场景；
   没有相机时导入现场拍的文件（.npz / .ply / .pcd + .png）
2. 设置 ROI：一直有一个 ROI 框（没设置过时是默认框），拍照前就有。点“调整 ROI”，在 3D 里拖框的面改大小、
   拖中间移动（和 Mech-Vision 一样）；也可以“2D 框选”“ROI 数值…”。调好后点右下角“确定”才保存，
   主界面的点云和 ROI 框跟着更新；“取消”不保存
3. 抓取点预览：在 ROI 里直接找电磁铁能吸的位置（不用模型，分不出正反面，用来检查参数和数据）
4. 识别测试：“识别方式”下拉框选 自研 / Mech-Vision，点“识别测试”识别一次，3D 里显示每个工件的位姿和正反面；
   结果（连同这一帧）同步到主界面，轨迹规划可以直接用
5. 没有硬件时点“用此场景进入模拟环境”：仿真机械臂 + 回放这个场景
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                               QGroupBox, QHBoxLayout, QInputDialog, QLabel, QLineEdit, QListWidget, QMessageBox,
                               QPushButton, QSpinBox, QSplitter, QVBoxLayout, QWidget)

from app.config import cfg, save_local
from app.devices import devices
from ui.widgets import ImageView, busy, project_points
from vision import scenes
from vision.camera.base import Frame
from vision.matching.base import BACKENDS, current_backend
from vision.roi import Roi, default_roi, is_default, load_roi, save_roi

FILE_FILTER = "现场数据 (*.npz *.ply *.pcd *.png *.jpg *.jpeg *.bmp);;所有文件 (*)"
DEFAULT_REPLAY = "data/frames"


def active_scene() -> str:
    """当前回放相机使用的场景名（不是场景文件夹时返回空）。"""
    folder = cfg["camera"].get("replay_folder", "").replace("\\", "/")
    return folder[len("data/scenes/"):] if folder.startswith("data/scenes/") else ""


def is_organized(f: Frame | None) -> bool:
    return f is not None and f.points.shape[0] > 1


class RoiDialog(QDialog):
    """ROI 数值编辑（毫米，相机坐标系）。"""

    def __init__(self, parent, roi: Roi):
        super().__init__(parent)
        self.setWindowTitle("ROI 数值（相机坐标系，毫米）")
        f = QFormLayout(self)
        self.boxes = []
        names = ["X 最小（左）", "X 最大（右）", "Y 最小（上）", "Y 最大（下）", "深度最小（近）", "深度最大（远）"]
        for name, v in zip(names, roi.bounds()):
            sb = QDoubleSpinBox()
            sb.setRange(-5000, 5000)
            sb.setDecimals(1)
            sb.setSingleStep(5)
            sb.setValue(v * 1000)
            f.addRow(name, sb)
            self.boxes.append(sb)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def roi(self) -> Roi:
        return Roi(*(b.value() / 1000 for b in self.boxes))


class MechVisionDialog(QDialog):
    """Mech-Vision 标准接口的连接参数（保存到 config/local.yaml）。"""

    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("Mech-Vision 设置")
        c = (cfg.get("matcher") or {}).get("mechvision") or {}
        self.host = QLineEdit(str(c.get("host", "127.0.0.1")))
        self.port = _ispin(1, 65535, c.get("port", 50000))
        self.project = _ispin(1, 99, c.get("project", 1))
        self.timeout = _ispin(5, 300, c.get("timeout_s", 30))
        self.front = _ispin(0, 99, c.get("front_label", 1))
        self.back = _ispin(0, 99, c.get("back_label", 2))
        f = QFormLayout(self)
        f.addRow("IP 地址", self.host)
        f.addRow("端口", self.port)
        f.addRow("工程编号", self.project)
        f.addRow("超时（秒）", self.timeout)
        f.addRow("正面标签", self.front)
        f.addRow("反面标签", self.back)
        f.addRow(QLabel("在 Mech-Vision 里：机器人通讯配置 → 标准接口，TCP 服务端、ASCII，\n"
                        "端口和这里一致；机器人型号选艾利特；“输出”步骤把正 / 反面映射成上面的数字标签。"))
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def save(self) -> None:
        save_local({"matcher": {"mechvision": {
            "host": self.host.text().strip(), "port": self.port.value(), "project": self.project.value(),
            "timeout_s": self.timeout.value(), "front_label": self.front.value(),
            "back_label": self.back.value()}}})


class MVliteDialog(QDialog):
    """MVlite（gRPC）的连接参数（保存到 config/local.yaml），带连接测试。"""

    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("MVlite 设置")
        c = (cfg.get("matcher") or {}).get("mvlite") or {}
        self.host = QLineEdit(str(c.get("host", "127.0.0.1")))
        self.port = _ispin(1, 65535, c.get("port", 50051))
        self.timeout = _ispin(5, 300, c.get("timeout_s", 30))
        self.lbl = QLabel("")
        b_test = QPushButton("连接测试")
        b_test.clicked.connect(self._test)
        f = QFormLayout(self)
        f.addRow("IP 地址", self.host)
        f.addRow("端口", self.port)
        f.addRow("超时（秒）", self.timeout)
        f.addRow(b_test, self.lbl)
        f.addRow(QLabel("MVlite 做 gRPC 服务端，接口定义见 vision/matching/mvlite.proto（两边用同一份）。"))
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def _test(self) -> None:
        from vision.matching.base import MatchError
        from vision.matching.mvlite import MVliteMatcher
        m = MVliteMatcher(self.host.text().strip(), self.port.value())
        try:
            self.lbl.setText(f"已连接：{m.ping()}")
        except MatchError as e:
            self.lbl.setText(str(e))
        finally:
            m.close()

    def save(self) -> None:
        save_local({"matcher": {"mvlite": {
            "host": self.host.text().strip(), "port": self.port.value(), "timeout_s": self.timeout.value()}}})


class SimPage(QWidget):
    def __init__(self):
        super().__init__()
        self.view = None    # 3D 点云视图，第一次显示本页时再创建（VTK 导入慢）
        self.frame: Frame | None = None
        self.title = ""         # 当前帧的说明（文件名等）
        self.frames: list[Path] = []

        # ---- 场景列表
        self.scene_list = QListWidget()
        self.scene_list.setProperty("i18n_skip", True)  # 场景名是用户起的，不翻译
        self.scene_list.currentTextChanged.connect(self._scene_selected)
        b_new, b_ren, b_del = QPushButton("新建"), QPushButton("重命名"), QPushButton("删除")
        b_new.clicked.connect(self._new_scene)
        b_ren.clicked.connect(self._rename_scene)
        b_del.clicked.connect(self._delete_scene)
        g1 = QGroupBox("现场场景")
        v1 = QVBoxLayout(g1)
        v1.addWidget(self.scene_list)
        v1.addLayout(_row(b_new, b_ren, b_del))

        # ---- 场景里的拍照数据
        self.frame_list = QListWidget()
        self.frame_list.setProperty("i18n_skip", True)  # 文件名，不翻译
        self.frame_list.currentRowChanged.connect(self._frame_selected)
        b_imp, b_fdel = QPushButton("导入文件…"), QPushButton("删除")
        b_imp.clicked.connect(self._import)
        b_fdel.clicked.connect(self._delete_frame)
        g2 = QGroupBox("拍照数据（.npz / .ply / .pcd，可带同名 .png）")
        v2 = QVBoxLayout(g2)
        v2.addWidget(self.frame_list)
        v2.addLayout(_row(b_imp, b_fdel))

        # ---- 模拟环境
        self.lbl_env = QLabel()
        self.lbl_env.setWordWrap(True)
        b_sim = QPushButton("用此场景进入模拟环境")
        b_sim.clicked.connect(self._activate)
        g3 = QGroupBox("模拟环境（仿真机械臂 + 回放相机）")
        v3 = QVBoxLayout(g3)
        v3.addWidget(self.lbl_env)
        v3.addWidget(b_sim)

        left = QWidget()
        left.setFixedWidth(340)
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.addWidget(g1, 2)
        lv.addWidget(g2, 3)
        lv.addWidget(g3)

        # ---- 右边：工具栏 + 2D 图 + 3D 点云
        self.b_cap = QPushButton("拍照")
        self.b_cap.setObjectName("primary")
        self.roi_edit: Roi | None = None   # 正在调整、还没“确定”的 ROI
        self.b_roi3d = QPushButton("调整 ROI")
        self.b_roi3d.setToolTip("在 3D 视图里拖框：拖面上的小球改大小，拖中间移动；调好后点右下角“确定”")
        self.b_roi = QPushButton("2D 框选")
        self.b_roi.setCheckable(True)
        self.b_roi.setToolTip("在 2D 图上拖框框住料框内部，自动算出 ROI")
        b_roi_num, b_roi_clr = QPushButton("ROI 数值…"), QPushButton("恢复默认 ROI")
        b_grasp = QPushButton("抓取点预览")
        self.b_cap.clicked.connect(self._capture)
        self.b_roi3d.clicked.connect(lambda: self._start_edit(load_roi()))
        self.b_roi.toggled.connect(self._roi_mode)
        b_roi_num.clicked.connect(self._roi_numbers)
        b_roi_clr.clicked.connect(self._roi_clear)
        b_grasp.clicked.connect(self._grasp_preview)
        tools = _row(self.b_cap, self.b_roi3d, self.b_roi, b_roi_num, b_roi_clr, b_grasp)
        tools.addStretch(1)

        # ---- 识别：下拉框选识别方式（自研 / Mech-Vision），测试时随时切换
        self.matcher_box = QComboBox()
        for key, text in BACKENDS.items():
            self.matcher_box.addItem(text, key)
        self.matcher_box.setCurrentIndex(max(0, self.matcher_box.findData(current_backend())))
        self.matcher_box.currentIndexChanged.connect(self._matcher_changed)
        self.b_mv = QPushButton("Mech-Vision 设置…")
        self.b_mv.clicked.connect(self._mv_settings)
        self.b_mvl = QPushButton("MVlite 设置…")
        self.b_mvl.clicked.connect(self._mvlite_settings)
        b_match = QPushButton("识别测试")
        b_match.setObjectName("primary")
        b_match.clicked.connect(self._match_test)
        tools.addWidget(QLabel("识别方式"))
        tools.addWidget(self.matcher_box)
        tools.addWidget(self.b_mv)
        tools.addWidget(self.b_mvl)
        tools.addWidget(b_match)
        self.b_mv.setVisible(current_backend() == "mechvision")
        self.b_mvl.setVisible(current_backend() == "mvlite")

        self.img = ImageView("选中一帧数据，或点“拍照”")
        self.img.rect_drawn.connect(self._roi_drawn)
        self.holder = QLabel("3D 视图加载中……")
        self.holder.setAlignment(Qt.AlignCenter)
        self.split = QSplitter(Qt.Vertical)
        self.split.addWidget(self.img)
        self.split.addWidget(self.holder)
        self.split.setSizes([380, 520])
        self.lbl_info = QLabel()
        self.lbl_info.setWordWrap(True)
        # 调整 ROI 时右下角出现“确定”“取消”
        self.b_roi_ok = QPushButton("确定")
        self.b_roi_ok.setObjectName("primary")
        self.b_roi_ok.setToolTip("保存 ROI，主界面的点云和 ROI 框跟着更新")
        self.b_roi_cancel = QPushButton("取消")
        self.b_roi_ok.clicked.connect(self._roi_ok)
        self.b_roi_cancel.clicked.connect(self._roi_cancel)
        for b in (self.b_roi_ok, self.b_roi_cancel):
            b.setMinimumWidth(100)
            b.setVisible(False)
        bottom = QHBoxLayout()
        bottom.addWidget(self.lbl_info, 1)
        bottom.addWidget(self.b_roi_ok)
        bottom.addWidget(self.b_roi_cancel)
        right = QVBoxLayout()
        right.addLayout(tools)
        right.addWidget(self.split, 1)
        right.addLayout(bottom)

        lay = QHBoxLayout(self)
        lay.addWidget(left)
        lay.addLayout(right, 1)
        self._reload_scenes()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self.view is None:
            from ui.scene3d import CloudView
            self.view = CloudView(self)
            self.split.replaceWidget(1, self.view)
            self.holder.deleteLater()
            self._show_frame(self.frame)
        self._update_env()

    # ------------------------------------------------------------------ 显示
    def _show_frame(self, f: Frame | None, title: str = "") -> None:
        """显示一帧：2D 图（ROI 外压暗）、3D 点云、ROI 线框。"""
        self.frame, self.title = f, title
        roi = self._roi()
        has_img = is_organized(f) and f.color is not None and f.color.shape[:2] == f.points.shape[:2]
        self.img.setVisible(has_img)        # 没有 2D 图就不占地方
        self.b_roi.setEnabled(has_img)
        if f is None:
            self.img.set_image(None)
            self.lbl_info.setText(self._roi_text(None))
            if self.view is not None:
                self.view.clear_overlays()
                self.view.show_points(np.zeros((0, 3)))
                if roi:                     # 还没有照片也显示 ROI 框
                    if self.roi_edit is None:
                        self.view.show_box(roi.bounds())
                    self.view.camera_position = [(0, 0, 0), tuple(roi.center()), (0, -1, 0)]
                    self.view.reset_camera()
            return
        self.img.set_image(f.color if has_img else None, roi.mask(f.points) if (roi and has_img) else None)
        valid = f.valid_points()
        z = valid[:, 2] if len(valid) else np.array([np.nan])
        self.lbl_info.setText(
            f"{title}    {'有序' if is_organized(f) else '无序'}点云 {f.points.shape[1]}×{f.points.shape[0]}    "
            f"有效点 {len(valid)}    深度 {np.nanmin(z):.3f} ~ {np.nanmax(z):.3f} m\n{self._roi_text(valid)}")
        if self.view is not None:
            colors = None
            if has_img:
                colors = f.color.reshape(-1, 3)
            self.view.clear_overlays()
            self.view.show_points(f.points.reshape(-1, 3), colors, camera_view=True)
            if roi and self.roi_edit is None:     # 正在调整时框由拖动控件画
                self.view.show_box(roi.bounds())

    def _roi(self) -> Roi | None:
        """现在显示的 ROI：正在调整的，否则是已保存的。"""
        return self.roi_edit or load_roi()

    def _roi_text(self, valid) -> str:
        roi = self._roi()
        if roi is None:
            return "没有 ROI"
        b = np.array(roi.bounds()) * 1000
        s = (f"ROI（相机坐标系 mm）X {b[0]:.0f}~{b[1]:.0f}  Y {b[2]:.0f}~{b[3]:.0f}  深度 {b[4]:.0f}~{b[5]:.0f}"
             + ("（默认框，点“调整 ROI”拖到料框上）" if self.roi_edit is None and is_default() else ""))
        if valid is not None:
            n = int(roi.mask(valid).sum())
            s += f"    框内点数 {n}" + ("：框里没有点，ROI 不在料框上，请调整" if n == 0 else "")
        return s

    # ------------------------------------------------------------------ 拍照
    def _capture(self) -> None:
        cam = devices.camera
        if cam is None or devices.status["camera"] != "已连接":
            QMessageBox.information(self, "拍照", f"相机未连接（{devices.status['camera']}）")
            return
        f = busy(self, cam.capture)
        if f is None:
            return
        if cfg["camera"]["backend"] != "mecheye":     # 回放相机：只显示，不重复保存
            self._show_frame(f, "回放相机拍照（未保存）")
            return
        name = self._current()
        if not name:
            name, ok = QInputDialog.getText(self, "保存拍照", "保存到新场景（如 满箱、空箱）：")
            if not ok or busy(self, scenes.create_scene, name) is None:
                self._show_frame(f, "拍照（未保存）")
                return
            name = name.strip()
            self._reload_scenes(name)
        path = f.save(scenes.scene_dir(name) / (time.strftime("%Y%m%d_%H%M%S") + ".npz"))
        self._scene_selected(name)
        if path in self.frames:
            self.frame_list.setCurrentRow(self.frames.index(path))

    # ------------------------------------------------------------------ ROI
    def _start_edit(self, roi: Roi | None) -> None:
        """进入（或继续）调整 ROI：3D 里出现可拖动的框，右下角出现“确定”“取消”。确定之前不保存。"""
        if roi is None or self.view is None:
            return
        self.b_roi.setChecked(False)
        self.roi_edit = roi
        self.view.edit_box(roi.bounds(), self._roi_dragged)
        for b in (self.b_roi_ok, self.b_roi_cancel):
            b.setVisible(True)
        self.b_roi3d.setEnabled(False)
        self._show_frame(self.frame, self.title)          # 去掉静态线框，只留可拖动的框
        self._edit_hint()

    def _edit_hint(self, head: str = "") -> None:
        f = self.frame
        self.lbl_info.setText((head or "拖框的面上的小球改大小，拖框中间移动；调好后点右边“确定”保存，“取消”不保存") + "\n"
                              + self._roi_text(f.valid_points() if f else None))

    def _roi_dragged(self, bounds) -> None:
        x0, x1, y0, y1, z0, z1 = bounds
        self.roi_edit = Roi(x0, x1, y0, y1, max(z0, 0.05), z1)
        f = self.frame
        if f is not None and self.img.isVisible():       # 2D 图上框外压暗，跟着更新
            self.img.set_image(f.color, self.roi_edit.mask(f.points))
        self._edit_hint("还没保存：调好后点右边“确定”")

    def _roi_ok(self) -> None:
        roi = self.roi_edit
        self._end_edit()
        if roi is not None:
            save_roi(roi)                   # 主界面登记了 ROI 变化，会跟着重新显示
            self._show_frame(self.frame, self.title)
            self.lbl_info.setText("ROI 已保存，主界面已更新。" + self._roi_text(
                self.frame.valid_points() if self.frame else None))

    def _roi_cancel(self) -> None:
        self._end_edit()
        self._show_frame(self.frame, self.title)
        self.lbl_info.setText("已取消，ROI 没有改。" + self._roi_text(
            self.frame.valid_points() if self.frame else None))

    def _end_edit(self) -> None:
        self.roi_edit = None
        if self.view is not None:
            self.view.stop_edit_box()
        for b in (self.b_roi_ok, self.b_roi_cancel):
            b.setVisible(False)
        self.b_roi3d.setEnabled(True)

    def _roi_mode(self, on: bool) -> None:
        self.img.select_mode = on
        self.img.setCursor(Qt.CrossCursor if on else Qt.ArrowCursor)
        if on:
            self.lbl_info.setText("在 2D 图上拖框，框住料框内部（不要框到箱沿外面）")

    def _roi_drawn(self, u0, v0, u1, v1) -> None:
        self.b_roi.setChecked(False)
        roi = busy(self, Roi.from_pixels, self.frame.points, (u0, v0, u1, v1))
        self._start_edit(roi)               # 算出来的框再在 3D 里看一眼、微调，确定后保存

    def _roi_numbers(self) -> None:
        roi = self._roi()
        if roi is None:
            if self.frame is None:
                QMessageBox.information(self, "ROI", "请先选中一帧数据")
                return
            p = self.frame.valid_points()
            lo, hi = p.min(0), p.max(0)
            roi = Roi(lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])
        dlg = RoiDialog(self, roi)
        if dlg.exec() == QDialog.Accepted:
            self._start_edit(dlg.roi())

    def _roi_clear(self) -> None:
        self._start_edit(default_roi())

    # ------------------------------------------------------------------ 抓取点预览
    def _grasp_preview(self) -> None:
        if self.frame is None:
            QMessageBox.information(self, "抓取点预览", "请先选中一帧数据或拍照")
            return
        from vision.grasp import GraspParams, scene_grasps
        roi = load_roi()
        t0 = time.perf_counter()
        res = busy(self, scene_grasps, self.frame.points, roi, GraspParams.from_config())
        if res is None:
            return
        grasps, _ = res
        dt = time.perf_counter() - t0
        self._show_frame(self.frame, self.title)
        if self.view is not None and grasps:
            self.view.show_grasps(grasps, radius=cfg["grasp"]["magnet_diameter_mm"] / 2000)
        if is_organized(self.frame) and grasps:
            uv = project_points(self.frame.points, np.array([g.position for g in grasps]))
            self.img.set_image(self.img.bgr, self.img.mask, [(u, v, i == 0) for i, (u, v) in enumerate(uv)])
        msg = (f"找到 {len(grasps)} 个电磁铁可吸位置，耗时 {dt:.1f} 秒（红色得分最高）。"
               if grasps else f"没有找到可吸位置（耗时 {dt:.1f} 秒）：检查 ROI，或在设置里调整电磁铁直径、平面度容差。")
        if roi is None:
            msg += "  没有 ROI，料框外的点也参与了计算。"
        elif is_default():
            msg += "  ROI 还是默认框，请先调整到料框上。"
        self.lbl_info.setText(msg + "  这是不用模型的预览，分不出正反面；正式抓取用模型匹配（M6）。")

    # ------------------------------------------------------------------ 识别测试
    def _matcher_changed(self) -> None:
        key = self.matcher_box.currentData()
        save_local({"matcher": {"backend": key}})
        self.b_mv.setVisible(key == "mechvision")
        self.b_mvl.setVisible(key == "mvlite")

    def _mvlite_settings(self) -> None:
        dlg = MVliteDialog(self)
        if dlg.exec() == QDialog.Accepted:
            dlg.save()

    def _mv_settings(self) -> None:
        dlg = MechVisionDialog(self)
        if dlg.exec() == QDialog.Accepted:
            dlg.save()

    def _match_test(self) -> None:
        from vision.matching.base import create
        m = busy(self, create)
        if m is None:
            return
        if m.needs_frame and self.frame is None:
            QMessageBox.information(self, "识别测试", "请先选中一帧数据或拍照")
            return
        t0 = time.perf_counter()
        try:
            res = busy(self, m.match, self.frame if m.needs_frame else None)
        finally:
            m.close()
        if res is None:
            return
        dt = time.perf_counter() - t0
        from vision.matching.base import publish
        if not m.needs_frame and m.frame is not None:          # MVlite：显示它发回来的点云
            self.frame, self.title = m.frame, f"{m.name} 拍的点云"
        publish(self.frame if m.needs_frame else m.frame, res)     # 主界面同步显示这一帧和识别结果
        if not res:
            self.lbl_info.setText(f"{m.name}：没有识别到工件（耗时 {dt:.1f} 秒）")
            return
        sides = [r.side or f"标签{r.label}" for r in res]
        if self.view is not None:
            if res[0].frame == "camera":            # 相机坐标系：叠加在当前点云上
                self._show_frame(self.frame, self.title)
            else:                                   # 机械臂基座坐标系：和相机点云不在一个坐标系，单独显示
                self.view.clear_overlays()
                self.view.show_points(np.zeros((0, 3)))
            colors = ["#3ddc97" if r.side == "正" else "#e5484d" if r.side == "反" else "#f5a524" for r in res]
            nums = [str(i + 1) for i in range(len(res))]
            # 3D 文字不支持中文：只标序号，正反面用颜色区分
            if all("points" in r.extra for r in res):      # 自研：直接把模型点叠在点云上
                self.view.show_matches([r.extra["points"] for r in res], colors, nums)
            else:
                self.view.show_poses([r.pose for r in res], nums, colors=colors)
            self.view.reset_camera()
        frame_text = "机械臂基座坐标系" if res[0].frame == "base" else "相机坐标系"
        # 自研给的是工件中心，Mech-Vision 给的是位姿原点
        xyz = [np.asarray(r.extra.get("center", r.pose[:3, 3])) * 1000 for r in res]
        lines = [f"{i + 1}. {r.extra.get('name', '')}{s} {r.score:.2f}  ({c[0]:.1f}, {c[1]:.1f}, {c[2]:.1f}) mm"
                 for i, (r, s, c) in enumerate(zip(res, sides, xyz))][:8]
        more = f" …共 {len(res)} 个" if len(res) > 8 else ""
        self.lbl_info.setText(f"{m.name} 识别到 {len(res)} 个工件（正 {sides.count('正')}、反 {sides.count('反')}），"
                              f"耗时 {dt:.1f} 秒，位姿在{frame_text}（3D 里绿 = 正、红 = 反）：\n"
                              + "    ".join(lines) + more)

    # ------------------------------------------------------------------ 场景
    def _current(self) -> str:
        item = self.scene_list.currentItem()
        return item.text() if item else ""

    def _reload_scenes(self, select: str = "") -> None:
        self.scene_list.clear()
        self.scene_list.addItems(scenes.list_scenes())
        items = self.scene_list.findItems(select or active_scene(), Qt.MatchExactly)
        if items:
            self.scene_list.setCurrentItem(items[0])
        elif self.scene_list.count():
            self.scene_list.setCurrentRow(0)
        else:
            self._scene_selected("")
        self._update_env()

    def _new_scene(self) -> None:
        name, ok = QInputDialog.getText(self, "新建场景", "场景名称（如 满箱、半箱、空箱、空料框）：")
        if ok and busy(self, scenes.create_scene, name) is not None:
            self._reload_scenes(name.strip())

    def _rename_scene(self) -> None:
        old = self._current()
        if not old:
            return
        new, ok = QInputDialog.getText(self, "重命名场景", "新名称：", text=old)
        if not ok or busy(self, scenes.rename_scene, old, new) is None:
            return
        if active_scene() == old:   # 正在回放的场景改名后，配置跟着改
            save_local({"camera": {"replay_folder": f"data/scenes/{new.strip()}"}})
        self._reload_scenes(new.strip())

    def _delete_scene(self) -> None:
        name = self._current()
        if not name:
            return
        n = len(scenes.list_frames(name))
        if QMessageBox.question(self, "删除场景", f"删除场景“{name}”及其中 {n} 帧数据？删除后不能恢复。") \
                != QMessageBox.Yes:
            return
        scenes.delete_scene(name)
        if active_scene() == name:
            save_local({"camera": {"replay_folder": DEFAULT_REPLAY}})
        self._reload_scenes()

    # ------------------------------------------------------------------ 拍照数据
    def _scene_selected(self, name: str) -> None:
        self.frames = scenes.list_frames(name) if name else []
        self.frame_list.clear()
        self.frame_list.addItems([p.name for p in self.frames])
        if self.frames:
            self.frame_list.setCurrentRow(0)
        else:
            self._frame_selected(-1)

    def _frame_selected(self, row: int) -> None:
        if row < 0 or row >= len(self.frames):
            self._show_frame(None)
            return
        f = busy(self, Frame.load, self.frames[row])
        if f is not None:
            self._show_frame(f, self.frames[row].name)
        self._follow(row)

    def _follow(self, row: int) -> None:
        """模拟环境下，回放相机跟着这里选的场景和帧走：主界面点“拍照”拍到的就是这里正在看的这一帧。"""
        from vision.camera.replay import ReplayCamera
        name = self._current()
        if cfg["camera"]["backend"] != "replay" or not name or not isinstance(devices.camera, ReplayCamera):
            return
        if active_scene() != name:
            save_local({"camera": {"replay_folder": f"data/scenes/{name}"}})
            self._update_env()
        devices.camera.use(scenes.scene_dir(name), row)

    def _import(self) -> None:
        name = self._current()
        if not name:
            QMessageBox.information(self, "导入", "请先新建或选中一个场景")
            return
        files, _ = QFileDialog.getOpenFileNames(self, "选择现场数据", "", FILE_FILTER)
        if not files:
            return
        out = busy(self, scenes.import_files, name, files)
        if out:
            self._scene_selected(name)
            self.frame_list.setCurrentRow(self.frames.index(out[-1]) if out[-1] in self.frames else 0)
            QMessageBox.information(self, "导入", f"已导入 {len(out)} 帧到场景“{name}”")

    def _delete_frame(self) -> None:
        row = self.frame_list.currentRow()
        if row < 0:
            return
        p = self.frames[row]
        if QMessageBox.question(self, "删除", f"删除 {p.name}？删除后不能恢复。") == QMessageBox.Yes:
            p.unlink(missing_ok=True)
            self._scene_selected(self._current())

    # ------------------------------------------------------------------ 模拟环境
    def _update_env(self) -> None:
        r, c = cfg["robot"]["backend"], cfg["camera"]["backend"]
        sim = r == "sim" and c == "replay"
        scene = active_scene() or "（未选场景，使用合成平面）"
        self.lbl_env.setText(f"当前：{'模拟环境' if sim else '真机环境'}\n"
                             f"机械臂：{'仿真' if r == 'sim' else '艾利特真机'}    "
                             f"相机：{'回放 ' + scene if c == 'replay' else 'Mech-Eye 真相机'}")

    def _activate(self) -> None:
        name = self._current()
        if not name:
            QMessageBox.information(self, "模拟环境", "请先选中一个场景")
            return
        if not scenes.list_frames(name):
            QMessageBox.information(self, "模拟环境", f"场景“{name}”里还没有数据，请先导入")
            return
        if cfg["robot"]["backend"] != "sim" and QMessageBox.question(
                self, "模拟环境", "将断开真机机械臂，切换到仿真机械臂。继续？") != QMessageBox.Yes:
            return
        save_local({"robot": {"backend": "sim"},
                    "camera": {"backend": "replay", "replay_folder": f"data/scenes/{name}"}})
        devices.connect_all()
        self._update_env()
        QMessageBox.information(self, "模拟环境", f"已切换到模拟环境，回放场景“{name}”。\n在“设备”页点“拍照”，结果显示在主界面。")


def _ispin(lo, hi, value) -> QSpinBox:
    sb = QSpinBox()
    sb.setRange(lo, hi)
    sb.setValue(int(value))
    return sb


def _row(*buttons) -> QHBoxLayout:
    h = QHBoxLayout()
    for b in buttons:
        h.addWidget(b)
    return h
