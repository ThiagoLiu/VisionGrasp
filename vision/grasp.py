"""抓取点自动生成（电磁铁吸取）。

电磁铁要贴住工件，所以抓取点就是工件表面上一块“够大、够平、上方没有遮挡”的圆形区域的中心：
- 够大：以候选点为圆心、电磁铁直径为直径的圆盘，圆盘内外圈各个方向都有点（不在边上、不在孔上）
- 够平：圆盘内的点到拟合平面的最大偏差 ≤ 平面度容差
- 无遮挡：圆盘正上方（沿法向）没有别的点（例如凸起的螺母、相邻工件），否则电磁铁会撞上
- 倾角：给定“朝上”方向时，法向和它的夹角不超过上限（料框里倾斜太大的面吸不了）

评分：平面度 + 偏好（工件模型上偏好靠近中心，重心稳；料框场景里偏好位置高的）。
最后按间距去重，取得分最高的若干个。

主要接口：
    GraspParams.from_config()                    电磁铁直径等参数（config 的 grasp 段）
    generate_grasps(points, normals, params)     在工件模型上生成抓取点
    scene_grasps(points, roi, params)            在料框点云里直接找可吸的位置（不用模型，仅预览）
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from scipy.spatial import cKDTree

from app.config import cfg


@dataclass
class Grasp:
    position: np.ndarray        # 抓取点（米）
    normal: np.ndarray          # 表面法向（朝外），电磁铁沿 -normal 方向吸上去
    score: float = 0.0          # 0~1，越大越好
    flatness: float = 0.0       # 圆盘内最大不平度（米）

    def to_dict(self) -> dict:
        return {"position": [round(float(v), 5) for v in self.position],
                "normal": [round(float(v), 5) for v in self.normal],
                "score": round(float(self.score), 3), "flatness_mm": round(self.flatness * 1000, 3)}

    @staticmethod
    def from_dict(d: dict) -> "Grasp":
        return Grasp(np.array(d["position"]), np.array(d["normal"]), d.get("score", 0.0),
                     d.get("flatness_mm", 0.0) / 1000)


@dataclass
class GraspParams:
    diameter: float = 0.030       # 电磁铁吸合面直径（米）
    flat_tol: float = 0.0008      # 平面度容差（米）
    spacing: float = 0.015        # 抓取点之间最小间距（米）
    max_count: int = 8            # 最多输出几个
    max_tilt_deg: float = 40.0    # 与“朝上”方向的最大夹角（只在给了 up 时检查）
    up: np.ndarray | None = field(default=None, repr=False)   # “朝上”方向；None 表示不限制
    prefer: str = "center"        # center：靠近工件中心优先；top：位置高的优先

    @staticmethod
    def from_config(**override) -> "GraspParams":
        c = cfg.get("grasp") or {}
        p = GraspParams(diameter=c.get("magnet_diameter_mm", 30) / 1000, flat_tol=c.get("flat_tol_mm", 0.8) / 1000,
                        spacing=c.get("spacing_mm", 15) / 1000, max_count=c.get("max_count", 8),
                        max_tilt_deg=c.get("max_tilt_deg", 40))
        for k, v in override.items():
            setattr(p, k, v)
        return p


def generate_grasps(points: np.ndarray, normals: np.ndarray, params: GraspParams | None = None) -> list[Grasp]:
    """在点云上生成抓取点。points、normals (N,3)，法向必须朝外。"""
    prm = params or GraspParams()
    pts = np.asarray(points, dtype=np.float64)
    nrm = np.asarray(normals, dtype=np.float64)
    nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    R = prm.diameter / 2
    tree = cKDTree(pts)
    # 点间距（中位数）：判断圆盘有没有支撑时，离实际点多远以内算“有点”
    sub = pts[:: max(len(pts) // 2000, 1)]
    spacing = float(np.median(tree.query(sub, k=2)[0][:, 1]))
    gap = max(2.5 * spacing, R / 10)

    # 候选点：按 R/3 的网格取代表点
    step = R / 3
    _, first = np.unique(np.floor(pts / step).astype(np.int64), axis=0, return_index=True)
    cand = np.sort(first)
    if prm.up is not None:   # 先按倾角粗筛，省时间
        up = np.asarray(prm.up, float) / np.linalg.norm(prm.up)
        cand = cand[nrm[cand] @ up >= np.cos(np.radians(prm.max_tilt_deg))]

    centroid = pts.mean(axis=0)
    extent = max(float(np.linalg.norm(pts.max(0) - pts.min(0))), 1e-6)
    found = []      # (圆盘中心, 法向, 平面度, 偏好值)
    for ci, ball in zip(cand, tree.query_ball_point(pts[cand], 1.6 * R)):
        ball = np.asarray(ball)
        c0, n0 = pts[ci], nrm[ci]
        d = pts[ball] - c0
        same = (nrm[ball] @ n0 > 0.8) & (np.einsum("ij,ij->i", d, d) <= R * R)
        if same.sum() < 15:
            continue
        # 拟合局部平面（只用同一朝向的点：薄板另一面的点不参与）
        q = pts[ball][same]
        m = q.mean(axis=0)
        n = np.linalg.svd(q - m, full_matrices=False)[2][2]
        n = n if n @ n0 >= 0 else -n
        rel = pts[ball] - m
        h = rel @ n                                               # 高出平面的距离
        rp = np.linalg.norm(rel - np.outer(h, n), axis=1)          # 到圆盘中心轴的距离
        disk = same & (rp < R)
        flat = float(np.abs(h[disk]).max()) if disk.any() else 1.0
        if flat > prm.flat_tol:
            continue
        # 遮挡：圆盘上方有点（凸起、相邻工件）
        if np.count_nonzero((rp < R * 1.1) & (h > max(2 * prm.flat_tol, 0.002)) & (h < 0.15)) > 2:
            continue
        # 支撑：圆盘面积几乎全部落在工件表面上（不在边上、不在孔上）
        if _coverage(rel[disk] - np.outer(h[disk], n), n, R, gap) < 0.97:
            continue
        if prm.up is not None and n @ up < np.cos(np.radians(prm.max_tilt_deg)):
            continue
        if prm.prefer == "top" and prm.up is not None:
            pref = float(m @ up)                                   # 高度，下面再归一化
        else:
            pref = 1 - float(np.linalg.norm(m - centroid)) / extent
        found.append((m, n, flat, pref))
    if not found:
        return []

    prefs = np.array([f[3] for f in found])
    if prm.prefer == "top" and prm.up is not None:                 # 高度归一化到 0~1
        prefs = (prefs - prefs.min()) / max(prefs.max() - prefs.min(), 1e-6)
    out = [Grasp(m, n, 0.4 * (1 - flat / prm.flat_tol) + 0.6 * pref, flat)
           for (m, n, flat, _), pref in zip(found, prefs)]

    # 按得分排序，间距去重
    out.sort(key=lambda g: -g.score)
    chosen: list[Grasp] = []
    for g in out:
        if all(np.linalg.norm(g.position - k.position) >= prm.spacing for k in chosen):
            chosen.append(g)
            if len(chosen) >= prm.max_count:
                break
    return chosen


def _disk_samples(n_rings: int = 6) -> np.ndarray:
    """单位圆盘上均匀分布的检查点 (M, 2)（同心圆环，每环点数和半径成正比）。"""
    pts = [(0.0, 0.0)]
    for i in range(1, n_rings + 1):
        r = i / n_rings * 0.97
        k = 6 * i
        a = np.arange(k) * 2 * np.pi / k + i * 0.3
        pts += list(zip(r * np.cos(a), r * np.sin(a)))
    return np.array(pts)


_DISK = _disk_samples()


def _coverage(v: np.ndarray, n: np.ndarray, R: float, gap: float) -> float:
    """圆盘覆盖率：v 是圆盘内的点投影到平面后相对圆心的向量 (K,3)。

    在圆盘上均匀撒检查点，离最近的实际点不超过 gap 的检查点算“有支撑”，返回有支撑的比例。
    """
    if len(v) < 10:
        return 0.0
    a = np.cross(n, [1.0, 0, 0]) if abs(n[0]) < 0.9 else np.cross(n, [0, 1.0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(n, a)
    uv = np.stack([v @ a, v @ b], axis=1)
    d, _ = cKDTree(uv).query(_DISK * R)
    return float(np.mean(d <= gap))


def scene_grasps(points: np.ndarray, roi=None, params: GraspParams | None = None,
                 voxel: float = 0.002, remove_floor: bool = True) -> tuple[list[Grasp], np.ndarray]:
    """在料框点云（相机坐标系）里直接找电磁铁能吸的位置，返回 (抓取点, 参与计算的点)。

    不用工件模型，所以分不出正反面，只用来预览和检查参数；正式抓取要先做 3D 匹配（M6）。
    """
    import open3d as o3d
    p = points.reshape(-1, 3)
    p = roi.crop(p) if roi is not None else p[np.isfinite(p).all(axis=1)]
    if len(p) < 100:
        return [], p
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(p.astype(np.float64))).voxel_down_sample(voxel)
    if remove_floor and len(pc.points) > 1000:
        # 料框底：最大的平面，而且在最深处，就去掉（避免把箱底当成可吸的面）
        plane, idx = pc.segment_plane(distance_threshold=0.003, ransac_n=3, num_iterations=500)
        z = np.asarray(pc.points)[:, 2]
        rest = np.delete(z, idx)
        if len(idx) > 0.15 * len(z) and (len(rest) == 0 or np.median(z[idx]) > np.median(rest)):
            pc = pc.select_by_index(idx, invert=True)
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 4, max_nn=30))
    pc.orient_normals_towards_camera_location(np.zeros(3))
    # 相机坐标系里“朝上”= 朝相机 = -Z；料框里位置高（离相机近）的优先
    prm = replace(params or GraspParams.from_config(), up=np.array([0.0, 0.0, -1.0]), prefer="top")
    pts = np.asarray(pc.points)
    return generate_grasps(pts, np.asarray(pc.normals), prm), pts
