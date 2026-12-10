"""回放相机：从文件夹里依次读取以前存下的 .npz 拍照数据，接口和真相机一样。

用途：没有相机时调试界面和算法；改算法后用历史数据做回归测试。
文件夹为空时生成一张合成点云（一个平面箱底），保证软件能跑起来。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from vision.camera.base import CameraBase, CameraError, CameraInfo, Frame


class ReplayCamera(CameraBase):
    def __init__(self, folder: str | Path, loop: bool = True):
        self.folder = Path(folder)
        self.loop = loop
        self.files: list[Path] = []
        self.index = 0

    def connect(self) -> CameraInfo:
        self.files = sorted(self.folder.glob("*.npz")) if self.folder.exists() else []
        self.index = 0
        return CameraInfo(model="回放", serial=str(len(self.files)) + " 帧", ip=str(self.folder))

    def use(self, folder: str | Path, index: int = 0) -> None:
        """换一个文件夹回放，下一次拍照从第 index 帧开始（视觉页切换场景、选中某一帧时用）。"""
        self.folder = Path(folder)
        self.files = sorted(self.folder.glob("*.npz")) if self.folder.exists() else []
        self.index = index if 0 <= index < len(self.files) else 0

    def disconnect(self) -> None:
        pass

    def capture(self) -> Frame:
        if not self.files:
            return synthetic_frame()
        if self.index >= len(self.files):
            if not self.loop:
                raise CameraError("回放数据已经读完")
            self.index = 0
        f = Frame.load(self.files[self.index])
        self.index += 1
        return f

    def intrinsics(self) -> np.ndarray:
        return np.array([[1000.0, 0, 640], [0, 1000.0, 512], [0, 0, 1]])

    def param_groups(self) -> list[str]:
        return ["default"]

    def select_param_group(self, name: str) -> None:
        pass


def synthetic_frame(w: int = 320, h: int = 256, depth: float = 1.5) -> Frame:
    """合成一帧：相机正下方 depth 米处的一个平面（带一点噪声）。"""
    fx = 400.0
    u, v = np.meshgrid(np.arange(w) - w / 2, np.arange(h) - h / 2)
    z = depth + np.random.default_rng(0).normal(0, 0.0005, (h, w))
    pts = np.stack([u * z / fx, v * z / fx, z], axis=2).astype(np.float32)
    color = np.full((h, w, 3), 90, np.uint8)
    return Frame(color=color, points=pts)
