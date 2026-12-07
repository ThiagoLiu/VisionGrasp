"""ROI（感兴趣区域）：相机坐标系下的一个长方体，只处理框内的点（料框内部）。

还没有手眼标定，所以 ROI 定义在相机坐标系（米）：X 向右、Y 向下、Z 向前（深度）。
标定完成后可以换算到机械臂基座坐标系，ROI 本身不用重新设置。

ROI 一直都有：没设置过时用 config 的 vision.roi_default（默认框），拍照前就能看到。
设置方法（视觉页，和 Mech-Vision 的 3D ROI 一样）：
- “调整 ROI”：3D 视图里出现可拖动的框，拖面上的小球改大小、拖中间移动，点“确定”保存
- “2D 框选”：在 2D 图上框住料框内部，自动算出 X/Y 范围和深度范围
- “ROI 数值…”：直接改数字
保存在 config/local.yaml 的 vision.roi 里（现场参数，不进 git）。

主要接口：
    Roi.from_pixels(frame, (u0, v0, u1, v1))   由 2D 图上的框选区域生成
    roi.mask(points) / roi.crop(points)       判断 / 裁剪框内的点
    load_roi() / save_roi(roi)                读写配置
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from app.config import cfg, save_local


@dataclass
class Roi:
    xmin: float
    xmax: float
    ymin: float
    ymax: float
    zmin: float     # 离相机最近（料框边沿以上留一点余量）
    zmax: float     # 离相机最远（料框底）

    def mask(self, points: np.ndarray) -> np.ndarray:
        """points (..., 3) → 布尔数组 (...)，True 表示在 ROI 里（NaN 点为 False）。"""
        with np.errstate(invalid="ignore"):
            x, y, z = points[..., 0], points[..., 1], points[..., 2]
            return ((x >= self.xmin) & (x <= self.xmax) & (y >= self.ymin) & (y <= self.ymax)
                    & (z >= self.zmin) & (z <= self.zmax))

    def crop(self, points: np.ndarray) -> np.ndarray:
        """返回 ROI 内的有效点 (N, 3)。"""
        p = points.reshape(-1, 3)
        return p[self.mask(p)]

    def bounds(self) -> tuple:
        return (self.xmin, self.xmax, self.ymin, self.ymax, self.zmin, self.zmax)

    def center(self) -> np.ndarray:
        return np.array([(self.xmin + self.xmax) / 2, (self.ymin + self.ymax) / 2, (self.zmin + self.zmax) / 2])

    @staticmethod
    def from_pixels(points: np.ndarray, rect: tuple, z_margin: float = 0.03, min_height: float = 0.35) -> "Roi":
        """由有序点云 (H, W, 3) 上的像素框 (u0, v0, u1, v1) 生成 ROI。

        X/Y 取框内点的范围；深度从最低点（箱底）往下 1 cm，往上到框内最高点再高 z_margin，
        并且至少 min_height 高（在空箱上框选时，满箱的工件也不会被裁掉）。
        """
        u0, v0, u1, v1 = (int(round(v)) for v in rect)
        u0, u1 = sorted((u0, u1))
        v0, v1 = sorted((v0, v1))
        p = points[max(v0, 0):v1 + 1, max(u0, 0):u1 + 1].reshape(-1, 3)
        p = p[np.isfinite(p).all(axis=1)]
        if len(p) < 100:
            raise ValueError("框选区域里有效点太少，请重新框选")
        lo, hi = np.percentile(p, 0.5, axis=0), np.percentile(p, 99.5, axis=0)   # 去掉零星噪点
        zmax = float(hi[2] + 0.01)
        zmin = max(min(float(lo[2] - z_margin), zmax - min_height), 0.05)
        return Roi(float(lo[0]), float(hi[0]), float(lo[1]), float(hi[1]), zmin, zmax)


def load_roi() -> Roi | None:
    """当前 ROI：设置过的，没设置过就用默认框（config 里也没有默认框时返回 None）。"""
    v = cfg.get("vision") or {}
    d = v.get("roi") or v.get("roi_default")
    return Roi(**d) if d else None


def default_roi() -> Roi | None:
    """config 里的默认框（vision.roi_default）。"""
    d = (cfg.get("vision") or {}).get("roi_default")
    return Roi(**d) if d else None


def is_default() -> bool:
    """现在用的是不是默认框（还没设置过）。"""
    return not (cfg.get("vision") or {}).get("roi")


_listeners = []


def on_change(func) -> None:
    """登记 ROI 保存后要调用的函数（主界面用它重新显示点云和 ROI 框）。"""
    _listeners.append(func)


def save_roi(roi: Roi | None) -> None:
    save_local({"vision": {"roi": {k: round(v, 4) for k, v in asdict(roi).items()} if roi else None}})
    for f in _listeners:
        f()
