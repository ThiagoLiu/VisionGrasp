"""工件库页（左侧导航“工件库”）。

- 导入工件：STL / OBJ 网格或 PLY / PCD / XYZ 点云，可以一次选多个；也可以拍照建模
- 导入后存在 data/parts/ 里，一直保留，直到点“删除”；可以重命名（双击名称也行）
- 生成抓取点：按电磁铁大小自动找够平、够大、上方没遮挡的位置，3D 里显示
- 调整抓取点：在 3D 模型上点选添加 / 移动，或输入坐标；删除；设为首选。
  手动放的点只吸到模型表面上（位置和法向取局部表面），不做平面度等检查：用户放的点就是对的。修改后自动保存
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
                               QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QHeaderView, QInputDialog, QLabel,
                               QLineEdit, QMessageBox, QPushButton, QSpinBox, QSplitter, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

from app.config import cfg
from ui import i18n
from ui.pages.part_dialogs import PhotoModelDialog, generate_for_part
from ui.widgets import busy
from vision import parts

FILE_FILTER = "工件模型 (*.stl *.obj *.ply *.pcd *.xyz);;所有文件 (*)"
PART_COLS = ["名称", "编号", "尺寸 (mm)", "点数", "抓取点"]
GRASP_COLS = ["#", "X mm", "Y mm", "Z mm", "来源"]
PICK_HINT = "按下“点选添加”或“点选移动”后，在右边 3D 模型上单击左键选位置（拖动仍是旋转视角）"


class ImportDialog(QDialog):
    """导入一个工件：名称、单位、采样点数。"""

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


def _table(cols: int) -> QTableWidget:
    t = QTableWidget(0, cols)
    t.setSelectionBehavior(QAbstractItemView.SelectRows)
    t.setSelectionMode(QAbstractItemView.SingleSelection)
    t.setEditTriggers(QAbstractItemView.NoEditTriggers)
    t.verticalHeader().setVisible(False)
    t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
    t.horizontalHeader().setStretchLastSection(True)
    return t


def _coord_spin() -> QDoubleSpinBox:
    sb = QDoubleSpinBox()
    sb.setRange(-5000, 5000)
    sb.setDecimals(1)
    sb.setSingleStep(0.5)
    sb.setSuffix(" mm")
    return sb


class LibraryPage(QWidget):
    def __init__(self):
        super().__init__()
        self.view = None            # 3D 视图，第一次显示时创建（VTK 导入慢）
        self.parts: list[parts.Part] = []
        self.part: parts.Part | None = None
        self.model = None           # (points, normals) 当前工件模型
        self.grasps: list = []
        self.sel = -1               # 选中的抓取点

        # ---- 工件列表（名称是用户起的，不翻译；表头自己翻）
        self.ptable = _table(len(PART_COLS))
        self.ptable.setProperty("i18n_skip", True)
        self.ptable.itemSelectionChanged.connect(self._part_selected)
        self.ptable.cellDoubleClicked.connect(lambda *_: self._rename())
        b_imp, b_photo = QPushButton("导入…"), QPushButton("拍照建模…")
        b_ren, b_del = QPushButton("重命名"), QPushButton("删除")
        b_imp.setObjectName("primary")
        b_imp.clicked.connect(self._import)
        b_photo.clicked.connect(self._photo)
        b_ren.clicked.connect(self._rename)
        b_del.clicked.connect(self._delete)
        g1 = QGroupBox("工件库（STL / OBJ / PLY / PCD）")
        v1 = QVBoxLayout(g1)
        v1.addWidget(self.ptable)
        v1.addLayout(_row(b_imp, b_photo, b_ren, b_del))

        # ---- 抓取点
        self.gtable = _table(len(GRASP_COLS))
        self.gtable.setHorizontalHeaderLabels(GRASP_COLS)
        self.gtable.itemSelectionChanged.connect(self._grasp_selected)
        b_gen, b_gclr = QPushButton("生成抓取点…"), QPushButton("清除全部")
        b_gen.setObjectName("primary")
        b_gen.clicked.connect(self._generate)
        b_gclr.clicked.connect(self._clear_grasps)
        self.b_add, self.b_move = QPushButton("点选添加"), QPushButton("点选移动")
        for b in (self.b_add, self.b_move):
            b.setCheckable(True)
            b.toggled.connect(self._pick_mode)
        b_gdel, b_first = QPushButton("删除"), QPushButton("设为首选")
        b_gdel.clicked.connect(self._delete_grasp)
        b_first.clicked.connect(self._make_first)
        self.sx, self.sy, self.sz = _coord_spin(), _coord_spin(), _coord_spin()
        b_go = QPushButton("移到坐标")
        b_go.setToolTip("把选中的抓取点移到输入的坐标（会吸到最近的模型表面上）")
        b_go.clicked.connect(self._move_to_coords)
        coords = QHBoxLayout()
        for name, sb in (("X", self.sx), ("Y", self.sy), ("Z", self.sz)):
            coords.addWidget(QLabel(name))
            coords.addWidget(sb, 1)
        coords.addWidget(b_go)
        hint = QLabel(PICK_HINT)
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#9aa4b2;")
        g2 = QGroupBox("抓取点（工件坐标系，修改后自动保存）")
        v2 = QVBoxLayout(g2)
        v2.addLayout(_row(b_gen, b_gclr))
        v2.addWidget(self.gtable, 1)
        v2.addLayout(_row(self.b_add, self.b_move, b_gdel, b_first))
        v2.addLayout(coords)
        v2.addWidget(hint)

        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.addWidget(g1, 2)
        lv.addWidget(g2, 3)

        # ---- 右边：3D 模型 + 说明
        self.holder = QLabel("3D 预览加载中……")
        self.holder.setAlignment(Qt.AlignCenter)
        self.lbl_info = QLabel()
        self.lbl_info.setWordWrap(True)
        self.lbl_info.setProperty("i18n_skip", True)    # 里面有工件名、文件名，只翻固定的字（见 _refresh）
        self.right = QVBoxLayout()
        self.right.addWidget(self.holder, 1)
        self.right.addWidget(self.lbl_info)
        rw = QWidget()
        rw.setLayout(self.right)

        split = QSplitter(Qt.Horizontal)
        split.addWidget(left)
        split.addWidget(rw)
        split.setSizes([520, 900])
        lay = QHBoxLayout(self)
        lay.addWidget(split)

        i18n.on_change(self._headers)
        i18n.on_change(self._refresh)
        self._headers()
        self.reload()

    def _headers(self) -> None:
        self.ptable.setHorizontalHeaderLabels([i18n.tr(c) for c in PART_COLS])

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self.view is None:
            from ui.scene3d import CloudView
            self.view = CloudView(self)
            self.right.replaceWidget(self.holder, self.view)
            self.holder.deleteLater()
        self.reload(self.part.id if self.part else "")   # 另一个页面可能改过工件库

    # ------------------------------------------------------------------ 工件
    def reload(self, select_id: str = "") -> None:
        self.parts = parts.list_parts()
        self.ptable.blockSignals(True)
        self.ptable.setRowCount(len(self.parts))
        for r, p in enumerate(self.parts):
            size = " × ".join(f"{v:.1f}" for v in p.size_mm)
            n_grasp = len(parts.load_grasps(p.id))
            for c, text in enumerate((p.name, p.id, size, str(p.n_points), str(n_grasp))):
                self.ptable.setItem(r, c, QTableWidgetItem(text))
        self.ptable.blockSignals(False)
        ids = [p.id for p in self.parts]
        if ids:
            self.ptable.selectRow(ids.index(select_id) if select_id in ids else 0)
        self._part_selected()

    def _current_part(self) -> parts.Part | None:
        rows = self.ptable.selectionModel().selectedRows()
        return self.parts[rows[0].row()] if rows else None

    def _part_selected(self) -> None:
        p = self._current_part()
        changed = (p.id if p else None) != (self.part.id if self.part else None)
        self.part = p
        if self.view is None:
            return
        self._stop_pick()
        if p is None:
            self.model, self.grasps = None, []
            self.view.clear_overlays()
            self.view.show_points(np.zeros((0, 3)))
            self._refresh()
            return
        if changed or self.model is None:
            self.model = busy(self, parts.load_model, p.id)
            if self.model is None:
                return
            self.view.clear_overlays()          # 先去掉上一个工件的抓取点，视角才按新工件居中
            self.view.show_points(self.model[0])
            self._face_view(self.model[1])
        self.grasps = parts.load_grasps(p.id)
        self.sel = 0 if self.grasps else -1
        self._refresh()

    def _face_view(self, normals: np.ndarray) -> None:
        """从法向量平均朝向那一面斜着看过去，抓取点（在朝外的表面上）不会被工件挡住。

        Mech-Vision 导出的模型在相机坐标系里（表面朝 −Z，Y 朝下），STL 一般是 Z 朝上，都能看到正面。
        法向四面八方（完整的 STL）时平均朝向不明显，保持默认的斜上方视角。
        """
        n = np.asarray(normals, dtype=float).mean(axis=0) if len(normals) else np.zeros(3)
        if np.linalg.norm(n) < 0.3:
            return
        n /= np.linalg.norm(n)
        up = np.array([0.0, -1.0, 0.0]) if n[2] < -0.7 else np.array([0.0, 1.0, 0.0]) if n[2] > 0.7 \
            else np.array([0.0, 0.0, 1.0])
        up -= (up @ n) * n
        up /= np.linalg.norm(up)
        self.view.view_vector(n + 0.6 * up, viewup=up)    # 稍微斜一点，看得出立体
        self.view.reset_camera()

    def _import(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "选择工件模型", "", FILE_FILTER)
        if not paths:
            return
        if len(paths) == 1:
            dlg = ImportDialog(self, paths[0])
            if dlg.exec() != QDialog.Accepted:
                return
            part = busy(self, parts.import_part, paths[0], dlg.name.text(), dlg.unit.currentData(),
                        dlg.points.value())
            if part:
                self.reload(part.id)
            return
        # 一次选了多个：都用文件名当工件名、自动判断单位
        done, errors = [], []
        for path in paths:
            try:
                done.append(parts.import_part(path))
            except Exception as e:
                errors.append(f"{Path(path).name}：{e}")
        self.reload(done[-1].id if done else "")
        msg = f"已导入 {len(done)} 个工件"
        if errors:
            msg += "；失败 " + str(len(errors)) + " 个：\n" + "\n".join(errors)
        QMessageBox.information(self, "导入工件", msg)

    def _photo(self) -> None:
        dlg = PhotoModelDialog(self)
        if dlg.exec() == QDialog.Accepted and dlg.part:
            self.reload(dlg.part.id)

    def _rename(self) -> None:
        p = self._current_part()
        if p is None:
            return
        name, ok = QInputDialog.getText(self, "重命名工件", f"工件 {p.id} 的新名称：", text=p.name)
        if ok and busy(self, parts.rename_part, p.id, name):
            self.reload(p.id)

    def _delete(self) -> None:
        p = self._current_part()
        if p is None:
            return
        if QMessageBox.question(self, "删除工件", f"删除工件“{p.name}”（{p.id}）？删除后不能恢复。") \
                == QMessageBox.Yes:
            parts.delete_part(p.id)
            self.part = None
            self.reload()

    # ------------------------------------------------------------------ 抓取点
    def _radius(self) -> float:
        return (cfg.get("grasp") or {}).get("magnet_diameter_mm", 30) / 2000

    def _refresh(self) -> None:
        """抓取点表、3D 叠加、说明文字按当前数据重画（不动视角）。"""
        self._fill_grasps()
        if self.view is not None:
            self.view.clear_overlays()
            self.view.show_grasps(self.grasps, radius=self._radius(), selected=self.sel, numbers=True)
        p = self.part
        tr = i18n.tr
        if p is None:
            self.lbl_info.setText(tr("还没有工件：点“导入…”选择 STL 或点云文件"))
            return
        self.lbl_info.setText(f"{p.name}（{p.id}）  {tr('来源')} {p.source}  {tr('尺寸 (mm)')} "
                              f"{' × '.join(f'{v:.1f}' for v in p.size_mm)}  {tr('抓取点')} {len(self.grasps)}"
                              f"{tr(' 个（红 = 首选，黄 = 选中）')}")

    def _fill_grasps(self) -> None:
        self.gtable.blockSignals(True)
        self.gtable.setRowCount(len(self.grasps))
        for r, g in enumerate(self.grasps):
            x, y, z = g.position * 1000
            vals = (str(r + 1), f"{x:.1f}", f"{y:.1f}", f"{z:.1f}", "手动" if g.manual else "自动")
            for c, text in enumerate(vals):
                self.gtable.setItem(r, c, QTableWidgetItem(text))
        if 0 <= self.sel < len(self.grasps):
            self.gtable.selectRow(self.sel)
            x, y, z = self.grasps[self.sel].position * 1000
            for sb, v in ((self.sx, x), (self.sy, y), (self.sz, z)):
                sb.setValue(v)
        self.gtable.blockSignals(False)

    def _grasp_selected(self) -> None:
        rows = self.gtable.selectionModel().selectedRows()
        self.sel = rows[0].row() if rows else -1
        self._refresh()

    def _save(self) -> None:
        parts.save_grasps(self.part.id, self.grasps)
        self._refresh()
        # 工件表里的抓取点个数
        r = self.parts.index(next(p for p in self.parts if p.id == self.part.id))
        self.ptable.setItem(r, 4, QTableWidgetItem(str(len(self.grasps))))

    def _generate(self) -> None:
        if self.part is None:
            QMessageBox.information(self, "抓取点", "请先选中一个工件")
            return
        if any(g.manual for g in self.grasps) and QMessageBox.question(
                self, "抓取点", "重新生成会覆盖现有的抓取点（包括手动调整过的）。继续？") != QMessageBox.Yes:
            return
        if generate_for_part(self, self.part.id) is not None:
            self.grasps = parts.load_grasps(self.part.id)
            self.sel = 0 if self.grasps else -1
            self._save()

    def _clear_grasps(self) -> None:
        if self.part and self.grasps and \
                QMessageBox.question(self, "抓取点", f"清除“{self.part.name}”的全部抓取点？") == QMessageBox.Yes:
            self.grasps, self.sel = [], -1
            self._save()

    def _delete_grasp(self) -> None:
        if 0 <= self.sel < len(self.grasps):
            del self.grasps[self.sel]
            self.sel = min(self.sel, len(self.grasps) - 1)
            self._save()

    def _make_first(self) -> None:
        if 0 < self.sel < len(self.grasps):
            self.grasps.insert(0, self.grasps.pop(self.sel))
            self.sel = 0
            self._save()

    def _place(self, position: np.ndarray, add: bool) -> None:
        """把抓取点放到 position（米）：吸到模型表面上，然后保存。"""
        from vision.grasp import snap_grasp
        if self.model is None:
            return
        g = busy(self, snap_grasp, self.model[0], self.model[1], position)
        if g is None:
            return
        if add or not (0 <= self.sel < len(self.grasps)):
            self.grasps.append(g)
            self.sel = len(self.grasps) - 1
        else:
            self.grasps[self.sel] = g
        self._save()

    def _move_to_coords(self) -> None:
        if not (0 <= self.sel < len(self.grasps)):
            QMessageBox.information(self, "抓取点", "请先在表格里选中一个抓取点")
            return
        self._place(np.array([self.sx.value(), self.sy.value(), self.sz.value()]) / 1000, add=False)

    # ---- 在 3D 里点选
    def _pick_mode(self, on: bool) -> None:
        btn = self.sender()
        other = self.b_move if btn is self.b_add else self.b_add
        if self.view is None or self.model is None:
            btn.setChecked(False)
            return
        if on:
            if btn is self.b_move and not (0 <= self.sel < len(self.grasps)):
                btn.setChecked(False)
                QMessageBox.information(self, "抓取点", "请先在表格里选中要移动的抓取点")
                return
            other.blockSignals(True)
            other.setChecked(False)
            other.blockSignals(False)
            self.view.start_pick(self._picked)
        elif not other.isChecked():
            self.view.stop_pick()

    def _picked(self, point: np.ndarray) -> None:
        add = self.b_add.isChecked()
        if not (add or self.b_move.isChecked()):
            return
        self._stop_pick()          # 点一次就退出点选模式
        self._place(point, add=add)

    def _stop_pick(self) -> None:
        for b in (self.b_add, self.b_move):
            b.blockSignals(True)
            b.setChecked(False)
            b.blockSignals(False)
        if self.view is not None:
            self.view.stop_pick()


def _row(*widgets) -> QHBoxLayout:
    row = QHBoxLayout()
    for w in widgets:
        row.addWidget(w)
    return row
