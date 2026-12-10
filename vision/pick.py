"""识别结果 → 抓取位姿：工件位姿 × 工件模型上的抓取点（工件库里生成 / 手动设置的），换算到机械臂基座坐标系。
识别软件直接给了抓取点时（MVlite，Match.extra["grasps"]），直接用它的，只换算坐标系、去掉太斜的。

抓取位姿（4x4，基座坐标系，和轨迹规划 robot/planner.py 的约定一样）：
    原点 = 工件表面上的抓取点；Z 轴 = 表面法向（朝外），电磁铁沿 −Z 吸上去；
    X 轴 = 工件长轴（投影到吸合面上），所以放置时工件按放置位姿的朝向摆好。
每个工件的抓取点按优先顺序排好（poses）：表面倾角（Z 轴和竖直向上的夹角）超过 grasp.max_tilt_deg 的不要，
抓取点得分高的优先，得分一样时倾角小的优先。轨迹规划先用第一个，规划不通（例如靠框壁太近）再试下一个。
一个都不合适时这个工件不抓（reason 写原因）。

抓取难度（预演推荐）：每个工件都用轨迹规划预演一遍（robot/planner.py 的 rehearse），按下面几项算难度 0~100，
难度最低的推荐先抓：
    离周围最近距离（框壁等）  越近越难，50 mm 以上不扣分          权重 40
    吸合面倾角                 越斜越难，到 max_tilt_deg 扣满      权重 20
    被别的工件压住的比例       压住的越多越难（抓起来会带动别的件）权重 20
    识别得分                   得分低位姿可能不准                  权重 10
    机械臂关节总转角           转得多慢、也更容易出问题，2π 扣满   权重 10
规划不通的工件不推荐（难度 = 100）。

主要接口：
    grasp_frame(position, normal, long_axis) -> 4x4（工件坐标系）
    targets(matches, camera_to_base) -> list[Target]（顺序和识别结果一样 = 抓取顺序，最多 matcher.count 个）
    difficulty(...) -> (难度, 说明)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from app.config import cfg


@dataclass
class Target:
    index: int                  # 识别结果里的序号（从 1 开始）
    label: str                  # 例如 "A正"
    score: float                # 识别得分
    pose: np.ndarray | None     # 首选抓取位姿 4x4（基座坐标系）；None = 这个工件不抓
    tilt_deg: float = 0.0       # 首选抓取点吸合面倾角
    reason: str = ""            # 不抓的原因
    poses: list = field(default_factory=list)   # 全部可用的抓取位姿，按优先顺序（poses[0] = pose）
    visible: float = 1.0        # 工件露出来的比例（被别的工件压住的部分不算），自研识别给出
    difficulty: float | None = None   # 预演后的抓取难度 0~100（None = 还没预演）
    note: str = ""              # 难度说明，例如“离框壁 32 mm、倾角 8°”


def difficulty(clearance_m: float, tilt_deg: float, visible: float, score: float, travel_rad: float,
               max_tilt_deg: float = 40) -> tuple[float, str]:
    """抓取难度 0~100（越小越好抓）和说明。权重见模块说明。"""
    parts = {
        "离周围最近": 40 * (1 - min(max(clearance_m, 0) / 0.05, 1)),
        "倾角": 20 * min(tilt_deg / max(max_tilt_deg, 1), 1),
        "被压住": 20 * (1 - min(max(visible, 0), 1)),
        "识别得分": 10 * (1 - min(max(score, 0), 1)),
        "关节转角": 10 * min(travel_rad / (2 * np.pi), 1),
    }
    note = (f"离周围最近 {clearance_m * 1000:.0f} mm、倾角 {tilt_deg:.0f}°、露出 {visible * 100:.0f}%、"
            f"关节转 {np.degrees(travel_rad):.0f}°")
    return round(sum(parts.values()), 1), note


def grasp_frame(position, normal, long_axis) -> np.ndarray:
    """工件坐标系里的抓取坐标系：Z = 法向，X = 长轴去掉法向分量。"""
    z = np.asarray(normal, float)
    z = z / np.linalg.norm(z)
    x = np.asarray(long_axis, float) - np.dot(long_axis, z) * z
    if np.linalg.norm(x) < 1e-6:                    # 长轴正好和法向平行（几乎不会）：随便取一个垂直方向
        x = np.cross(z, [1.0, 0, 0]) if abs(z[0]) < 0.9 else np.cross(z, [0, 1.0, 0])
    x /= np.linalg.norm(x)
    t = np.eye(4)
    t[:3, 0], t[:3, 1], t[:3, 2], t[:3, 3] = x, np.cross(z, x), z, position
    return t


def targets(matches, camera_to_base: np.ndarray, max_tilt_deg: float | None = None) -> list[Target]:
    from vision import parts
    if max_tilt_deg is None:
        max_tilt_deg = cfg["grasp"].get("max_tilt_deg", 40)
    count = int((cfg.get("matcher") or {}).get("count", 5))
    out = []
    for i, m in enumerate(matches[:count], 1):
        label = m.extra.get("name", "") + m.side
        tg = Target(i, label, m.score, None, visible=float(m.extra.get("visible", 1.0)))
        out.append(tg)
        to_base = camera_to_base if m.frame == "camera" else np.eye(4)
        if "grasps" in m.extra:                     # 识别软件直接给了抓取点（MVlite）：不用工件库里的
            ok = []
            for k, g in enumerate(m.extra["grasps"]):
                t = to_base @ g
                tilt = float(np.degrees(np.arccos(np.clip(t[2, 2], -1, 1))))
                if tilt <= max_tilt_deg:
                    ok.append((t, tilt))
            if not ok:
                tg.reason = ("识别软件没有给这个工件抓取点" if not m.extra["grasps"]
                             else f"所有抓取点表面倾角都超过 {max_tilt_deg:.0f}°（工件翻过来了？）")
                continue
            tg.poses = [t for t, _ in ok]           # 顺序按识别软件给的优先顺序
            tg.pose, tg.tilt_deg = ok[0]
            continue
        pid = m.extra.get("part_id", "")
        if not pid or "axes" not in m.extra:
            tg.reason = "识别结果里没有工件库编号（Mech-Vision 结果要在 Mech-Vision 里设置抓取点）"
            continue
        grasps = parts.load_grasps(pid)
        if not grasps:
            tg.reason = "这个工件还没有抓取点：到“工件库”页生成"
            continue
        part = to_base @ m.pose                    # 工件坐标系 → 基座坐标系
        ok = []
        for g in grasps:
            t = part @ grasp_frame(g.position, g.normal, m.extra["axes"][:, 0])
            tilt = float(np.degrees(np.arccos(np.clip(t[2, 2], -1, 1))))
            if tilt <= max_tilt_deg:
                ok.append(((-round(g.score, 2), tilt), t, tilt))
        if not ok:
            tg.reason = f"所有抓取点表面倾角都超过 {max_tilt_deg:.0f}°（工件翻过来了？）"
            continue
        ok.sort(key=lambda x: x[0])
        tg.poses = [t for _, t, _ in ok]
        tg.pose, tg.tilt_deg = ok[0][1], ok[0][2]
    return out
