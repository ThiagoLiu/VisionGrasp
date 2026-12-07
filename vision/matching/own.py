"""自研识别：用我们自己拍的点云和工件库模型做 3D 匹配，判别正反面（算法在 vision/matching/geometric.py）。

工件库里正反面是两个工件，名称最后一个字是“正”或“反”（例如 A正、A反），这里按名称配成一对：
去掉最后一个字是工件种类，最后一个字是哪一面。名称不以正 / 反结尾的工件只有一面。

match(frame, part_id)：
    part_id 给出时只用这种工件的正、反两个模型（生产时配方已知，快：每幅约 4 s）；
    不给时看 config 的 matcher.own.kind（主界面“识别”旁边的下拉框选的种类，例如 "A"），
    也没有就用工件库里全部模型（同时判断种类，12 个模型每幅约 25 s）。
返回的位姿在相机坐标系（frame="camera"），手眼标定后由上层换算到机械臂基座坐标系。
extra 里有：name 种类、part_id、fitness / coverage / distinct 三项得分、tried 每个模型的得分、
points 识别出的模型点、center 工件中心（相机坐标系，显示用；模型坐标系原点不一定在工件上，所以位姿的平移不是中心）。
"""
from __future__ import annotations

import numpy as np

from app.config import cfg
from vision import parts
from vision.matching import geometric as geo
from vision.matching.base import Match, MatchError, Matcher

_cache: dict = {}       # part_id → (model.ply 修改时间, Model)：准备模型（抽稀、FPFH、区别点）只做一次


def split_name(name: str) -> tuple[str, str]:
    """"A正" → ("A", "正")；不以正 / 反结尾 → (name, "")。"""
    if len(name) > 1 and name[-1] in "正反":
        return name[:-1], name[-1]
    return name, ""


def kinds() -> list[str]:
    """工件库里的工件种类（正反面算一种），按名称排序。"""
    return sorted({split_name(p.name)[0] for p in parts.list_parts()})


def load_models(part_id: str = "", kind: str = "") -> list[geo.Model]:
    """工件库里的模型；part_id 或 kind 给出时只要这一种工件（正、反两面）。"""
    lib = parts.list_parts()
    if part_id:
        kind = split_name(parts.get_part(part_id).name)[0]
    if kind:
        lib = [p for p in lib if split_name(p.name)[0] == kind]
    if not lib:
        raise MatchError(f"工件库里没有工件“{kind}”" if kind else "工件库是空的：先在“工件库”页导入工件模型")
    models = []
    for p in lib:
        f = p.folder / "model.ply"
        if not f.exists():
            continue
        mtime = f.stat().st_mtime
        hit = _cache.get(p.id)
        if hit is None or hit[0] != mtime:
            pts, nrm = parts.load_model(p.id)
            name, side = split_name(p.name)
            m = geo.Model.from_points(name, side, pts, nrm)
            m.part_id = p.id
            hit = _cache[p.id] = (mtime, m)
        models.append(hit[1])
    return models


class OwnMatcher(Matcher):
    name = "自研"
    needs_frame = True

    def match(self, frame=None, part_id: str = "") -> list[Match]:
        if frame is None:
            raise MatchError("自研识别要先拍照")
        from vision.roi import load_roi
        c = (cfg.get("matcher") or {}).get("own") or {}
        models = load_models(part_id, "" if part_id else c.get("kind", ""))
        dets = geo.match_scene(frame.points, models, load_roi(), min_fitness=c.get("min_fitness", 0.6),
                               max_height=c.get("max_height", 0.06))
        out = []
        for d in dets:
            m = d.model
            out.append(Match(pose=d.pose, side=m.side, score=round(d.score, 3), frame="camera", extra={
                "name": m.name, "part_id": getattr(m, "part_id", ""),
                "fitness": round(d.fitness, 3), "coverage": round(d.coverage, 3), "distinct": round(d.distinct, 3),
                "tried": d.tried, "center": d.center,
                "points": np.asarray(m.pcd.points) @ d.pose[:3, :3].T + d.pose[:3, 3]}))
        return out
