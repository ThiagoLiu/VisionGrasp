"""识别（3D 匹配）接口：在料框里找出每个工件的位姿和正 / 反面。

三种实现，在视觉页的“识别方式”下拉框里切换（保存到 config 的 matcher.backend）：
- own         自研：用我们自己拍的点云 + 工件库模型匹配
- mechvision  Mech-Vision：Mech-Vision 自己拍照、识别，我们通过它的“标准接口”（TCP）取结果
- mvlite      MVlite：我们自己的视觉软件，gRPC 请求，它拍照、识别，返回点云和每个工件的抓取点

上层代码只调用 create() 和 Matcher.match()，不关心是哪种实现。识别完调用 publish()，主界面通过 on_result() 同步显示。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

BACKENDS = {"own": "自研", "mechvision": "Mech-Vision", "mvlite": "MVlite"}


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
    frame = None                # 识别软件自己拍照、并把点云发回来时（MVlite），match() 之后是那一帧，主界面显示它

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
    if backend == "mvlite":
        from vision.matching.mvlite import MVliteMatcher
        return MVliteMatcher.from_config()
    if backend == "own":
        from vision.matching.own import OwnMatcher
        return OwnMatcher()
    raise MatchError(f"未知的识别方式: {backend}")


# ---------------------------------------------------------------- 最近一次识别结果（视觉页、主界面共用）
_last: tuple | None = None          # (frame, [Match, ...])
_listeners = []


def on_result(func) -> None:
    """登记识别完成后要调用的函数 func(frame, matches)（主界面用它同步显示视觉页的识别结果）。"""
    _listeners.append(func)


def publish(frame, matches: list) -> None:
    """识别完成（视觉页“识别测试”或主界面“识别”）：记下结果并通知登记的函数。"""
    global _last
    _last = (frame, matches)
    for f in _listeners:
        f(frame, matches)


def last_result() -> tuple | None:
    return _last
