"""工件配方页：工件库（导入 STL / 点云、拍照建模、重命名、删除）、自动生成抓取点、3D 预览。

A/B 放置位示教、运动参数等配方内容在 M5 后续开发，也放在这一页。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QDialog, QDialogButtonBox, QFileDialog,
                               QFormLayout, QGroupBox, QHBoxLayout, QHeaderView, QInputDialog, QLabel,
                               QLineEdit, QMessageBox, QPushButton, QSpinBox, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

from app.config import cfg
from ui.pages.part_dialogs import PhotoModelDialog, generate_for_part
from ui.widgets import busy
from vision import parts

FILE_FILTER = "工件模型 (*.stl *.obj *.ply *.pcd *.xyz);;所有文件 (*)"
TODO = "后续（M5）：抓取点手动增删 · A/B 放置位示教 · 运动参数 · 相机参数组"


class ImportDialog(QDialog):
    """导入工件：名称、单位、采样点数。"""

    def __init__(self, parent, path: str):
        super().__init__(parent)
        self.setWindowTitle("导入工件")
        self.name = QLineEdit(Path(path).stem)
        self.unit = QComboBox()
        self.unit.addItem("自动判断", "auto")
        self.unit.addItem("毫米 mm", "mm")
        self.unit.addItem("米 m", "m")
        self.points = QSpinBox()
        self.points.setRange(1000, 200000)
        self.points.setSingleStep(5000)
        self.points.setValue(20000)
        f = QFormLayout(self)
        f.addRow("文件", QLabel(Path(path).name))
        f.addRow("工件名称", self.name)
        f.addRow("文件单位", self.unit)
        f.addRow("模型点数", self.points)
        f.addRow(QLabel("STL 在表面均匀采样成点云；点云文件点数过多时自动抽稀"))
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)


class RecipePage(QWidget):
    COLS = ["名称", "编号", "来源", "尺寸 (mm)", "点数", "抓取点", "导入时间"]

    def __init__(self):
        super().__init__()
        self.view = None   # 3D 预览，第一次显示本页时创建

        self.table = QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.COLS)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.verticalHeader().setVisible(False)
        self.table.itemSelectionChanged.connect(self._selected)
        self.table.cellDoubleClicked.connect(lambda *_: self._rename())

        b_imp, b_photo = QPushButton("导入模型…"), QPushButton("拍照建模…")
        b_ren, b_del = QPushButton("重命名"), QPushButton("删除")
        b_grasp, b_gclr = QPushButton("生成抓取点…"), QPushButton("清除抓取点")
        b_imp.setObjectName("primary")
        b_imp.clicked.connect(self._import)
        b_photo.clicked.connect(self._photo)
        b_ren.clicked.connect(self._rename)
        b_del.clicked.connect(self._delete)
        b_grasp.clicked.connect(self._grasps)
        b_gclr.clicked.connect(self._clear_grasps)
        btns = QHBoxLayout()
        for b in (b_imp, b_photo, b_ren, b_del, b_grasp, b_gclr):
            btns.addWidget(b)
        btns.addStretch(1)

        g = QGroupBox("工件库（STL / OBJ / PLY / PCD）")
        gv = QVBoxLayout(g)
        gv.addWidget(self.table)
        gv.addLayout(btns)
        todo = QLabel(TODO)
        todo.setStyleSheet("color:#6b7380;")
        left = QVBoxLayout()
        left.addWidget(g, 1)
        left.addWidget(todo)

        self.holder = QLabel("3D 预览加载中……")
        self.holder.setAlignment(Qt.AlignCenter)
        self.lbl_info = QLabel()
        self.right = QVBoxLayout()
        self.right.addWidget(self.holder, 1)
        self.right.addWidget(self.lbl_info)

        lay = QHBoxLayout(self)
        lay.addLayout(left, 5)
        lay.addLayout(self.right, 6)
        self._reload()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self.view is None:
            from ui.scene3d import CloudView
            self.view = CloudView(self)
            self.right.replaceWidget(self.holder, self.view)
            self.holder.deleteLater()
            self._selected()

    # ------------------------------------------------------------------
    def _reload(self, select_id: str = "") -> None:
        self.parts = parts.list_parts()
        self.table.setRowCount(len(self.parts))
        for r, p in enumerate(self.parts):
            size = " × ".join(f"{v:.1f}" for v in p.size_mm)
            n_grasp = len(parts.load_grasps(p.id))
            for c, text in enumerate((p.name, p.id, p.source, size, str(p.n_points), str(n_grasp), p.created)):
                self.table.setItem(r, c, QTableWidgetItem(text))
        ids = [p.id for p in self.parts]
        if ids:
            self.table.selectRow(ids.index(select_id) if select_id in ids else 0)
        else:
            self._selected()

    def _current(self) -> parts.Part | None:
        rows = self.table.selectionModel().selectedRows()
        return self.parts[rows[0].row()] if rows else None

    def _selected(self) -> None:
        p = self._current()
        if self.view is None:
            return
        if p is None:
            self.view.show_points(np.zeros((0, 3)))
            self.lbl_info.setText("还没有工件：点“导入工件…”选择 STL 或点云文件")
            return
        model = busy(self, parts.load_model, p.id)
        if model is None:
            return
        grasps = parts.load_grasps(p.id)
        self.view.clear_overlays()
        self.view.show_points(model[0])
        self.view.show_grasps(grasps, radius=(cfg.get("grasp") or {}).get("magnet_diameter_mm", 30) / 2000)
        self.lbl_info.setText(f"{p.name}（{p.id}）  来源 {p.source}  "
                              f"尺寸 {' × '.join(f'{v:.1f}' for v in p.size_mm)} mm  点数 {p.n_points}  "
                              f"抓取点 {len(grasps)} 个（红色为最优）")

    def _import(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择工件模型", "", FILE_FILTER)
        if not path:
            return
        dlg = ImportDialog(self, path)
        if dlg.exec() != QDialog.Accepted:
            return
        part = busy(self, parts.import_part, path, dlg.name.text(), dlg.unit.currentData(), dlg.points.value())
        if part:
            self._reload(part.id)

    def _photo(self) -> None:
        dlg = PhotoModelDialog(self)
        if dlg.exec() == QDialog.Accepted and dlg.part:
            self._reload(dlg.part.id)

    def _grasps(self) -> None:
        p = self._current()
        if p is None:
            QMessageBox.information(self, "抓取点", "请先选中一个工件")
            return
        if generate_for_part(self, p.id) is not None:
            self._reload(p.id)

    def _clear_grasps(self) -> None:
        p = self._current()
        if p and QMessageBox.question(self, "抓取点", f"清除“{p.name}”的全部抓取点？") == QMessageBox.Yes:
            parts.save_grasps(p.id, [])
            self._reload(p.id)

    def _rename(self) -> None:
        p = self._current()
        if p is None:
            return
        name, ok = QInputDialog.getText(self, "重命名工件", f"工件 {p.id} 的新名称：", text=p.name)
        if ok and busy(self, parts.rename_part, p.id, name):
            self._reload(p.id)

    def _delete(self) -> None:
        p = self._current()
        if p is None:
            return
        if QMessageBox.question(self, "删除工件", f"删除工件“{p.name}”（{p.id}）？删除后不能恢复。") \
                == QMessageBox.Yes:
            parts.delete_part(p.id)
            self._reload()
