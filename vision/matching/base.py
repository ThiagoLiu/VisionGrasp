"""识别（3D 匹配）接口：在料框里找出每个工件的位姿和正 / 反面。

两种实现，在视觉页的“识别方式”下拉框里切换（保存到 config 的 matcher.backend）：
- own         自研：用我们自己拍的点云 + 工件库模型匹配（M6 开发中）
- mechvision  Mech-Vision：Mech-Vision 自己拍照、识别，我们通过它的“标准接口”（TCP）取结果

上层代码只调用 create() 和 Matcher.match()，不关心是哪种实现。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

BACKENDS = {"own": "自研", "mechvision": "Mech-Vision"}


class MatchError(Exception):
    """识别失败，信息直接显示给用户。"""


@dataclass
class Match:
    pose: np.ndarray            # 4x4 工件位姿（米），坐标系见 frame
    side: str = ""              # "正" / "反"，分不出时为空
    label: int = 0              # 识别软件给的标签编号（Mech-Vision 的标签映射）
    score: float = 0.0          # 得分 / 置信度，没有时为 0
    frame: str = "base"         # "base" = 机械臂基座坐标系，"camera" = 相机坐标系
    extra: dict = field(default_factory=dict)


class Matcher(ABC):
    name = ""
    needs_frame = True          # True：要我们先拍照把点云传进来；False：识别软件自己拍照

    def connect(self) -> None:
        """连接（需要时）。失败抛出 MatchError。"""

    def close(self) -> None:
        """断开。"""

    @abstractmethod
    def match(self, frame=None, part_id: str = "") -> list[Match]:
        """识别一次，返回所有找到的工件（按得分从高到低）。没找到返回空列表。"""


def current_backend() -> str:
    from app.config import cfg
    return (cfg.get("matcher") or {}).get("backend", "own")


def create(backend: str | None = None) -> Matcher:
    """按配置创建识别器。没选中的实现不会被导入。"""
    backend = backend or current_backend()
    if backend == "mechvision":
        from vision.matching.mechvision import MechVisionMatcher
        return MechVisionMatcher.from_config()
    if backend == "own":
        from vision.matching.own import OwnMatcher
        return OwnMatcher()
    raise MatchError(f"未知的识别方式: {backend}")
