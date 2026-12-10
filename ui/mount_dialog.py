"""主界面“点云位置…”：手眼标定之前，手动调点云（相机）在 3D 场景里的摆放，边调边看，确定后保存。

相机位置 X Y Z（基座坐标系）+ 姿态 Rx Ry Rz（[180, 0, 0] = 镜头朝下）。
“自动对到料框”：把拍到的箱底中心对到 3D 料框底面中心（只改位置）。标定做好后用标定结果，这里只能看不能改。
"""
from __future__ import annotations

from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QDoubleSpinBox, QGridLayout, QLabel, QMessageBox,
                               QPushButton, QVBoxLayout)

from vision import calib


class MountDialog(QDialog):
    def __init__(self, parent, frame=None, roi=None):
        super().__init__(parent)
        self.setWindowTitle("点云位置（相机示意摆放）")
        self.frame, self.roi = frame, roi
        self.old = calib.mount()
        xyz, rpy = self.old
        v = QVBoxLayout(self)
        tip = QLabel("还没做手眼标定，点云按这里的相机位置摆放；调到点云里的料框和 3D 料框重合。\n"
                     "边调边看，“确定”保存，“取消”恢复原样。标定做好后自动改用标定结果。")
        tip.setWordWrap(True)
        v.addWidget(tip)
        g = QGridLayout()
        self.sp = []
        for i, (text, val, lo, hi, step, suf) in enumerate((
                ("X", xyz[0] * 1000, -3000, 3000, 10, " mm"), ("Y", xyz[1] * 1000, -3000, 3000, 10, " mm"),
                ("Z", xyz[2] * 1000, -1000, 4000, 10, " mm"), ("Rx", rpy[0], -180, 180, 1, "°"),
                ("Ry", rpy[1], -180, 180, 1, "°"), ("Rz", rpy[2], -180, 180, 1, "°"))):
            s = QDoubleSpinBox()
            s.setRange(lo, hi)
            s.setDecimals(1)
            s.setSingleStep(step)
            s.setSuffix(suf)
            s.setValue(val)
            s.setKeyboardTracking(False)            # 输完再更新，免得每敲一个字重画一次
            s.valueChanged.connect(self._apply)
            self.sp.append(s)
            g.addWidget(QLabel(text), i % 3, (i // 3) * 2)
            g.addWidget(s, i % 3, (i // 3) * 2 + 1)
        v.addLayout(g)
        b_fit = QPushButton("自动对到料框")
        b_fit.setToolTip("找拍到的箱底，把它的中心对到 3D 料框底面中心（只改 X Y Z）")
        b_fit.clicked.connect(self._fit)
        b_reset = QPushButton("恢复默认")
        b_reset.clicked.connect(self._reset)
        v.addWidget(b_fit)
        v.addWidget(b_reset)
        if calib.is_calibrated():
            for s in self.sp:
                s.setEnabled(False)
            b_fit.setEnabled(False)
            b_reset.setEnabled(False)
            tip.setText("已经做了手眼标定，点云按标定结果摆放，这里不能改。")
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self._ok)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)

    def _values(self):
        x, y, z, rx, ry, rz = (s.value() for s in self.sp)
        return [x / 1000, y / 1000, z / 1000], [rx, ry, rz]

    def _set(self, xyz, rpy) -> None:
        for s, val in zip(self.sp, [*(c * 1000 for c in xyz), *rpy]):
            s.blockSignals(True)
            s.setValue(val)
            s.blockSignals(False)
        self._apply()

    def _apply(self) -> None:
        calib.set_mount(*self._values(), save=False)      # 只改内存，主界面跟着重画

    def _fit(self) -> None:
        if self.frame is None:
            QMessageBox.information(self, "点云位置", "先拍照")
            return
        try:
            xyz = calib.fit_to_bin(self.frame.points, self.roi)
        except ValueError as e:
            QMessageBox.warning(self, "点云位置", str(e))
            return
        self._set(xyz, self._values()[1])

    def _reset(self) -> None:
        self._set(calib.DEFAULT_MOUNT["xyz"], calib.DEFAULT_MOUNT["rpy_deg"])

    def _ok(self) -> None:
        calib.set_mount(*self._values(), save=True)
        self.accept()

    def reject(self) -> None:
        calib.set_mount(*self.old, save=False)            # 取消：恢复原样
        super().reject()
