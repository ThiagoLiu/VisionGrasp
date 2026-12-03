"""界面公用小工具（不依赖 VTK，导入快）。"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QApplication, QLabel, QMessageBox, QWidget


def show_bgr(label: QLabel, bgr: np.ndarray | None, empty_text: str = "无 2D 图像") -> None:
    """在 QLabel 里按比例显示 BGR 图像；没有图像时显示文字。"""
    if bgr is None:
        label.setPixmap(QPixmap())
        label.setText(empty_text)
        return
    rgb = np.ascontiguousarray(bgr[..., ::-1])
    h, w, _ = rgb.shape
    qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
    label.setPixmap(QPixmap.fromImage(qimg).scaled(label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))


class ImageView(QLabel):
    """2D 图显示控件：按比例缩放显示；可以用鼠标拖框（框选 ROI）；可以叠加 ROI 区域和抓取点标记。

    信号 rect_drawn(u0, v0, u1, v1)：拖框结束时发出，坐标是原图像素。
    """
    rect_drawn = Signal(float, float, float, float)

    def __init__(self, empty_text: str = "无 2D 图像"):
        super().__init__(empty_text)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(300, 200)
        self.setStyleSheet("background:#15181c; color:#6b7380;")
        self.empty_text = empty_text
        self.bgr = None
        self.mask = None           # (H, W) 布尔：ROI 内的像素（外面压暗显示）
        self.marks = []            # [(u, v, 是否最佳)]
        self.select_mode = False   # True 时可以拖框
        self._drag = None          # 拖框起点、终点（控件坐标）

    def set_image(self, bgr: np.ndarray | None, mask=None, marks=()) -> None:
        self.bgr, self.mask, self.marks = bgr, mask, list(marks)
        self._redraw()

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        self._redraw()

    def _layout(self):
        """图像在控件里的缩放比例和左上角偏移。"""
        h, w = self.bgr.shape[:2]
        s = min(self.width() / w, self.height() / h)
        return s, (self.width() - w * s) / 2, (self.height() - h * s) / 2

    def _redraw(self) -> None:
        if self.bgr is None:
            self.setPixmap(QPixmap())
            self.setText(self.empty_text)
            return
        img = self.bgr
        if self.mask is not None and self.mask.shape == img.shape[:2]:
            img = img.copy()
            img[~self.mask] = (img[~self.mask] * 0.35).astype(np.uint8)   # ROI 外压暗
        rgb = np.ascontiguousarray(img[..., ::-1])
        h, w, _ = rgb.shape
        pm = QPixmap.fromImage(QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy())
        s, ox, oy = self._layout()
        pm = pm.scaled(int(w * s), int(h * s), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        p = QPainter(pm)
        for u, v, best in self.marks:
            p.setPen(QPen(QColor("#e5484d" if best else "#3ddc97"), 3))
            p.drawEllipse(QPointF(u * s, v * s), 7, 7)
        if self._drag:
            (x0, y0), (x1, y1) = self._drag
            p.setPen(QPen(QColor("#f5a524"), 2, Qt.DashLine))
            p.drawRect(QRectF(QPointF(x0 - ox, y0 - oy), QPointF(x1 - ox, y1 - oy)))
        p.end()
        self.setPixmap(pm)

    def mousePressEvent(self, e) -> None:
        if self.select_mode and self.bgr is not None:
            pos = (e.position().x(), e.position().y())
            self._drag = [pos, pos]

    def mouseMoveEvent(self, e) -> None:
        if self._drag:
            self._drag[1] = (e.position().x(), e.position().y())
            self._redraw()

    def mouseReleaseEvent(self, e) -> None:
        if not self._drag:
            return
        (x0, y0), (x1, y1) = self._drag
        self._drag = None
        self._redraw()
        s, ox, oy = self._layout()
        if abs(x1 - x0) > 5 and abs(y1 - y0) > 5:
            self.rect_drawn.emit((x0 - ox) / s, (y0 - oy) / s, (x1 - ox) / s, (y1 - oy) / s)


def project_points(organized: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """把相机坐标系的 3D 点投影到 2D 图像素 (N, 2)。

    没有相机内参时，从有序点云本身拟合出针孔模型：u = fx·x/z + cx，v = fy·y/z + cy。
    """
    h, w = organized.shape[:2]
    v, u = np.mgrid[0:h:7, 0:w:7]
    p = organized[::7, ::7]
    ok = np.isfinite(p).all(axis=2) & (p[..., 2] > 0)
    fx, cx = np.polyfit(p[ok][:, 0] / p[ok][:, 2], u[ok], 1)
    fy, cy = np.polyfit(p[ok][:, 1] / p[ok][:, 2], v[ok], 1)
    pts = np.atleast_2d(pts)
    return np.stack([fx * pts[:, 0] / pts[:, 2] + cx, fy * pts[:, 1] / pts[:, 2] + cy], axis=1)


def busy(parent: QWidget, func, *args, **kwargs):
    """执行耗时操作（几秒以内）：显示等待光标，出错时弹窗提示。成功返回结果，失败返回 None。"""
    QApplication.setOverrideCursor(Qt.WaitCursor)
    try:
        return func(*args, **kwargs)
    except Exception as e:
        QApplication.restoreOverrideCursor()
        QMessageBox.warning(parent, "操作失败", str(e))
        return None
    finally:
        if QApplication.overrideCursor() is not None:
            QApplication.restoreOverrideCursor()
