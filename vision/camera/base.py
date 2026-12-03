"""相机接口定义。上层代码只用这里的接口，不关心背后是真相机（mecheye.py）还是回放（replay.py）。

统一约定：
- 点云单位：米，形状 (H, W, 3)，与 2D 图像素一一对应；无效点为 NaN
  （从别的软件导入的无序点云没有像素对应关系，形状为 (1, N, 3)）
- 2D 图：BGR，uint8，形状 (H, W, 3)；导入的数据可能没有 2D 图，此时为 None
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Frame:
    """一次拍照的结果。"""
    color: np.ndarray | None = None      # 2D 彩色图 (H, W, 3) BGR uint8
    points: np.ndarray | None = None     # 有序点云 (H, W, 3) float32，单位米，相机坐标系
    timestamp: float = field(default_factory=time.time)

    def valid_points(self) -> np.ndarray:
        """去掉无效点后的点云 (N, 3)。"""
        p = self.points.reshape(-1, 3)
        return p[np.isfinite(p).all(axis=1)]

    def save(self, path: str | Path) -> Path:
        """存成 .npz 文件（回放、回归测试都读这个格式）。"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"points": self.points, "timestamp": self.timestamp}
        if self.color is not None:
            data["color"] = self.color
        np.savez_compressed(path, **data)
        return path

    @staticmethod
    def load(path: str | Path) -> "Frame":
        d = np.load(path)
        color = d["color"] if "color" in d.files else None
        return Frame(color=color, points=d["points"], timestamp=float(d["timestamp"]))


@dataclass
class CameraInfo:
    model: str = ""
    serial: str = ""
    ip: str = ""
    firmware: str = ""


class CameraBase(ABC):
    @abstractmethod
    def connect(self) -> CameraInfo:
        """连接相机，返回相机信息。失败抛出 CameraError。"""

    @abstractmethod
    def disconnect(self) -> None:
        """断开相机。"""

    @abstractmethod
    def capture(self) -> Frame:
        """拍一次照，同时返回 2D 图和点云。失败抛出 CameraError。"""

    @abstractmethod
    def intrinsics(self) -> np.ndarray:
        """2D 相机内参矩阵 3x3。"""

    @abstractmethod
    def param_groups(self) -> list[str]:
        """相机里保存的参数组名称列表（在 Mech-Eye Viewer 里配置曝光等参数）。"""

    @abstractmethod
    def select_param_group(self, name: str) -> None:
        """切换参数组（每种工件可以绑定一个参数组）。"""


class CameraError(Exception):
    """相机错误（连接失败、拍照失败等）。"""
