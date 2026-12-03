"""自研识别（M6 开发中）：用我们自己拍的点云和工件库模型做 3D 匹配，判别正反面。"""
from __future__ import annotations

from vision.matching.base import Match, MatchError, Matcher


class OwnMatcher(Matcher):
    name = "自研"
    needs_frame = True

    def match(self, frame=None, part_id: str = "") -> list[Match]:
        raise MatchError("自研识别还在开发中（M6）。现在可以先用 Mech-Vision；"
                         "视觉页的“抓取点预览”可以检查点云和 ROI（不分正反面）。")
