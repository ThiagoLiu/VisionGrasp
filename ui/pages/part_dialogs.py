"""工件库页用到的对话框：拍照建模、抓取点参数。"""
from __future__ import annotations

import numpy as np
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout, QHBoxLayout,
                               QLabel, QLineEdit, QMessageBox, QPushButton, QSpinBox, QVBoxLayout)

from app.config import cfg, save_local
from app.devices import devices
from ui.widgets import busy
from vision import parts, scenes
from vision.camera.base import Frame
from vision.roi import is_default, load_roi


class PhotoModelDialog(QDialog):
    """拍照建模：选一帧（或现在拍一张）→ 去掉平面、取最大一块 → 预览 → 存成工件。

    拍之前把一个工件平放在空料框底（或平台）上，周围不要有别的东西。
    正面、反面各拍一次，分别存成“XX_正面”“XX_反面”。
    """

    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("拍照建模")
        self.resize(1000, 720)
        self.result_model = None
        self.part = None

        self.source = QComboBox()
        self.source.addItem("用当前相机拍一张", None)
        for s in scenes.list_scenes():
            for p in scenes.list_frames(s):
                self.source.addItem(f"{s} / {p.name}", p)
        self.plane = _spin(0.5, 10, 2.0, " mm", "离平面多近算平面上的点；工件很薄时调小")
        self.cluster = _spin(1, 30, 4.0, " mm", "点和点相距多远以内算同一块；点稀时调大")
        roi = load_roi()
        if roi is None:
            roi_text = "<span style='color:#f5a524'>没有 ROI：会用整幅点云</span>"
        elif is_default():
            roi_text = "<span style='color:#f5a524'>还是默认框：建议先到视觉页把 ROI 调到料框上</span>"
        else:
            roi_text = "已设置（只处理料框 ROI 内的点）"
        b_run = QPushButton("提取工件")
        b_run.setObjectName("primary")
        b_run.clicked.connect(self._run)

        form = QFormLayout()
        form.addRow("数据来源", self.source)
        form.addRow("ROI", QLabel(roi_text))
        form.addRow("平面距离", self.plane)
        form.addRow("聚类距离", self.cluster)
        form.addRow(QLabel("把一个工件平放在空料框底，正面朝上拍一次、反面朝上拍一次，分别保存。"))
        form.addRow(b_run)

        from ui.scene3d import CloudView
        self.view = CloudView(self)
        self.info = QLabel("")
        self.name = QLineEdit()
        self.name.setPlaceholderText("工件名称，例如 支架A_正面")
        self.b_save = QPushButton("保存为工件")
        self.b_save.setObjectName("primary")
        self.b_save.setEnabled(False)
        self.b_save.clicked.connect(self._save)
        b_close = QPushButton("关闭")
        b_close.clicked.connect(self.reject)
        bottom = QHBoxLayout()
        bottom.addWidget(QLabel("名称"))
        bottom.addWidget(self.name, 1)
        bottom.addWidget(self.b_save)
        bottom.addWidget(b_close)

        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(self.view, 1)
        lay.addWidget(self.info)
        lay.addLayout(bottom)

    def _frame(self) -> Frame | None:
        path = self.source.currentData()
        if path is not None:
            return Frame.load(path)
        cam = devices.camera
        if cam is None or devices.status["camera"] != "已连接":
            raise RuntimeError(f"相机未连接（{devices.status['camera']}）")
        return cam.capture()

    def _run(self) -> None:
        from vision.modeling import extract_part
        frame = busy(self, self._frame)
        if frame is None:
            return
        r = busy(self, extract_part, frame.points, load_roi(),
                 plane_dist=self.plane.value() / 1000, cluster_eps=self.cluster.value() / 1000)
        if r is None:
            return
        self.result_model = r
        size = (r.points.max(0) - r.points.min(0)) * 1000
        top = r.points[:, 2].max() * 1000            # 离箱底的最高点 = 工件高度
        self.view.clear_overlays()
        self.view.show_points(r.points)
        self.info.setText(f"提取出 {len(r.points)} 点，长 {size[0]:.1f} × 宽 {size[1]:.1f} × 高 {top:.1f} mm；"
                          f"删掉平面点 {r.plane_points}；平面以上共 {r.clusters} 块。"
                          "外形不对时调整参数再提取。")
        self.b_save.setEnabled(True)

    def _save(self) -> None:
        r = self.result_model
        part = busy(self, parts.add_part_from_points, self.name.text(), r.points, r.normals)
        if part:
            self.part = part
            self.accept()


class GraspDialog(QDialog):
    """自动生成抓取点的参数（保存到 config/local.yaml，下次默认使用）。"""

    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("自动生成抓取点")
        g = cfg.get("grasp") or {}
        self.diameter = _spin(5, 200, g.get("magnet_diameter_mm", 30), " mm", "电磁铁吸合面直径")
        self.flat = _spin(0.1, 5, g.get("flat_tol_mm", 0.8), " mm", "吸合区域允许的最大不平度")
        self.spacing = _spin(2, 200, g.get("spacing_mm", 15), " mm", "抓取点之间的最小距离")
        self.count = QSpinBox()
        self.count.setRange(1, 50)
        self.count.setValue(g.get("max_count", 8))
        f = QFormLayout(self)
        f.addRow("电磁铁直径", self.diameter)
        f.addRow("平面度容差", self.flat)
        f.addRow("最小间距", self.spacing)
        f.addRow("最多个数", self.count)
        f.addRow(QLabel("规则：圆盘大小的区域要够平、完全落在工件上、上方没有凸起；\n"
                        "靠近工件中心（重心）的优先。生成后会覆盖这个工件原来的抓取点。"))
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def params(self):
        from vision.grasp import GraspParams
        save_local({"grasp": {"magnet_diameter_mm": self.diameter.value(), "flat_tol_mm": self.flat.value(),
                              "spacing_mm": self.spacing.value(), "max_count": self.count.value()}})
        return GraspParams.from_config()


def generate_for_part(parent, part_id: str):
    """弹出参数框，在工件模型上生成抓取点并保存。返回抓取点列表，取消或失败返回 None。"""
    from vision.grasp import generate_grasps
    dlg = GraspDialog(parent)
    if dlg.exec() != QDialog.Accepted:
        return None
    prm = dlg.params()
    model = busy(parent, parts.load_model, part_id)
    if model is None:
        return None
    pts, nrm = model
    if len(nrm) != len(pts) or not np.any(nrm):
        QMessageBox.warning(parent, "抓取点", "模型没有法向量，请重新导入")
        return None
    grasps = busy(parent, generate_grasps, pts, nrm, prm)
    if grasps is None:
        return None
    parts.save_grasps(part_id, grasps)
    if not grasps:
        QMessageBox.information(parent, "抓取点", "没有找到满足条件的抓取点：电磁铁比工件平面大，"
                                                  "或平面度容差太小。可以减小直径或放宽容差再试。")
    return grasps


def _spin(lo, hi, value, suffix, tip) -> QDoubleSpinBox:
    sb = QDoubleSpinBox()
    sb.setRange(lo, hi)
    sb.setDecimals(1)
    sb.setValue(value)
    sb.setSuffix(suffix)
    sb.setToolTip(tip)
    return sb
