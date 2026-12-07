"""自研 3D 匹配原型（只用 CPU，M6 验证用）。

思路和 Mech-Vision 的“3D 匹配”一样，都是几何方法，不用显卡：
1. 分割：裁出料框 ROI → 抽稀 → 去掉箱底平面 → 按距离聚类，每一团大致是一个工件
2. 粗配准：模型和这一团各自做主成分分析（长轴、短轴、法向），对齐后试 4 种朝向；
   都对不上（例如两个工件挨在一起成了一团）时，再用 FPFH 特征 + RANSAC 全局配准
3. 精配准：ICP（点到面），先粗后细
4. 打分：模型点有多少落在场景表面上（fitness）+ 这一团有多少被模型解释（coverage）
   + 正反面“区别点”的贴合率（distinct）。正面、反面两个模型都配一次，得分高的就是这一面。
   区别点：把反面模型配到正面模型上，正面里对不上的点（孔位、缺口、折弯方向不同的地方），反过来也一样。
   正反面大部分形状一样，整体贴合率只差 2~3%（B 件），只看区别点就差得很开（B 件 1.0 对 0.3）
5. 去重：两个结果中心离得太近的只留得分高的；排序：得分够的按高度（上层先抓），其余按得分

主要接口：
    Model.from_points(name, side, points, normals)    准备一个模型（抽稀、算法向）
    segment(points, roi=None) -> (clusters, objs, scene)  分割出一团一团的点
    pair_sides(models)                                  算正反面区别点（match_scene 会自动调用）
    match_scene(points, models, roi=None) -> list[Detection]
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

VOXEL = 0.002            # 抽稀体素（米）
FLOOR_TOL = 0.003        # 离箱底平面多近算箱底
CLUSTER_EPS = 0.005      # 聚类：点间距多少以内算同一团
INLIER = 0.0015          # 打分：离表面多近算贴合
DISTINCT_GAP = 0.002     # 正反面区别点：离另一面模型多远算对不上
CONFIDENT = 0.8          # 得分到这个数算可靠，按高度排在前面
RANSAC_TRIES = 3         # FPFH + RANSAC 最多试几次


@dataclass
class Model:
    name: str
    side: str
    pcd: o3d.geometry.PointCloud          # 抽稀后带法向的模型点（模型坐标系）
    centroid: np.ndarray
    axes: np.ndarray                      # 3x3 主轴（列向量），第 3 列是法向
    fpfh: object = None
    extent: float = 0.0
    distinct: np.ndarray | None = None    # 和另一面对不上的点（模型坐标系），pair_sides() 算
    other: "Model | None" = None          # 另一面的模型
    other_T: np.ndarray | None = None     # 本模型坐标系 → 另一面模型坐标系（两面配得最好时）

    @staticmethod
    def from_points(name: str, side: str, points: np.ndarray, normals: np.ndarray | None = None) -> "Model":
        pcd = _cloud(points, normals).voxel_down_sample(VOXEL)
        if not pcd.has_normals():
            pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=VOXEL * 3, max_nn=30))
        pts = np.asarray(pcd.points)
        c, axes = _pca(pts)
        m = Model(name, side, pcd, c, axes, extent=float(np.linalg.norm(pts.max(0) - pts.min(0))))
        m.fpfh = _fpfh(pcd)
        return m


@dataclass
class Detection:
    model: Model
    pose: np.ndarray            # 4x4，模型坐标系 → 场景（相机）坐标系
    fitness: float              # 模型点贴合场景的比例
    coverage: float             # 这一团被模型解释的比例
    rmse: float                 # 贴合点的均方根距离（米）
    cluster: int                # 第几团
    distinct: float = 0.0       # 正反面区别点的贴合比例（没有另一面时 = fitness）
    seconds: float = 0.0
    tried: dict = field(default_factory=dict)   # 每个模型的得分，例如 {"A正": 0.95, "A反": 0.62}

    @property
    def score(self) -> float:
        return 0.5 * self.fitness + 0.2 * self.coverage + 0.3 * self.distinct

    @property
    def center(self) -> np.ndarray:
        """工件中心（相机坐标系）。"""
        return self.pose[:3, :3] @ self.model.centroid + self.pose[:3, 3]


# ---------------------------------------------------------------- 工具
def _cloud(points, normals=None) -> o3d.geometry.PointCloud:
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64)))
    if normals is not None and len(normals) == len(points) and np.any(normals):
        pcd.normals = o3d.utility.Vector3dVector(np.asarray(normals, dtype=np.float64))
    return pcd


def _pca(pts: np.ndarray):
    c = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    axes = vt.T.copy()
    if np.linalg.det(axes) < 0:
        axes[:, 2] *= -1
    return c, axes


def _fpfh(pcd):
    return o3d.pipelines.registration.compute_fpfh_feature(
        pcd, o3d.geometry.KDTreeSearchParamHybrid(radius=VOXEL * 5, max_nn=100))


def _pose(R, t) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


# ---------------------------------------------------------------- 分割
def segment(points: np.ndarray, roi=None, min_points: int = 150, max_height: float | None = None):
    """返回 (clusters, objs, scene)：objs 是去掉箱底后的点，clusters 是每一团在 objs 里的下标；
    scene 是抽稀后的整个 ROI（含箱底），打分用。

    roi：vision.roi.Roi（相机坐标系的轴对齐框），或 Mech-Vision 的有向框 (中心 3, 旋转 3x3, 半长 3)，None 表示不裁。
    max_height：只留箱底以上这么高（米）以内的点。箱壁、箱沿比工件高得多，不去掉的话挨着箱壁的工件
    会和箱壁连成一大团（现场 1 号场景实测：7 个工件只认出 4 个，去掉后 7 个全认出）。None 表示不限。
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    pts = pts[np.isfinite(pts).all(axis=1)]
    if hasattr(roi, "mask"):
        pts = pts[roi.mask(pts)]
    elif roi is not None:
        c, R, half = roi
        local = (pts - c) @ R
        pts = pts[np.all(np.abs(local) <= half, axis=1)]
    pcd = _cloud(pts).voxel_down_sample(VOXEL)
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=VOXEL * 3, max_nn=30))
    pcd.orient_normals_towards_camera_location(np.zeros(3))      # 相机在原点
    # 箱底：最大的平面
    plane, _ = pcd.segment_plane(FLOOR_TOL, 3, 300)
    n, d0 = np.asarray(plane[:3]), plane[3]
    if d0 < 0:                                  # 让法向指向相机（原点）一侧，高度 = 离箱底的距离
        n, d0 = -n, -d0
    h = np.asarray(pcd.points) @ n + d0
    keep = h > FLOOR_TOL                        # 箱底和箱底以下的噪点不要
    if max_height is not None:
        keep &= h < max_height
    objs = pcd.select_by_index(np.flatnonzero(keep))
    labels = np.asarray(objs.cluster_dbscan(CLUSTER_EPS, 10))
    clusters = [np.flatnonzero(labels == k) for k in range(labels.max() + 1)]
    clusters = [c for c in clusters if len(c) >= min_points]
    return clusters, objs, pcd


# ---------------------------------------------------------------- 配准
def _icp(model: Model, target, init: np.ndarray):
    reg = o3d.pipelines.registration
    T = init
    for dist in (VOXEL * 4, VOXEL * 1.5):
        T = reg.registration_icp(model.pcd, target, dist, T, reg.TransformationEstimationPointToPlane(),
                                 reg.ICPConvergenceCriteria(max_iteration=40)).transformation
    return T


def _distinct_fit(model: Model, T: np.ndarray, scene_tree: cKDTree, fitness: float) -> float:
    """区别点里有多少落在场景表面上。没有另一面的模型直接用 fitness。"""
    if model.distinct is None or len(model.distinct) == 0:
        return fitness
    d, _ = scene_tree.query(model.distinct @ T[:3, :3].T + T[:3, 3])
    return float((d < INLIER * 1.5).mean())


def pair_sides(models: list[Model]) -> None:
    """同一种工件的正、反两个模型互相配一下，记下各自的区别点（每对算一次，约 0.5 s）。"""
    by_name = {}
    for m in models:
        by_name.setdefault(m.name, {})[m.side] = m
    for pair in by_name.values():
        if set(pair) != {"正", "反"} or all(m.distinct is not None for m in pair.values()):
            continue
        for a, b in ((pair["正"], pair["反"]), (pair["反"], pair["正"])):
            ap = np.asarray(a.pcd.points)
            o3d.utility.random.seed(0)
            T, *_ = align(b, a.pcd, cKDTree(ap))
            d, _ = cKDTree(np.asarray(b.pcd.points) @ T[:3, :3].T + T[:3, 3]).query(ap)
            a.distinct = ap[d > DISTINCT_GAP]
            b.other, b.other_T = a, T


def _evaluate(model: Model, T: np.ndarray, target_pts: np.ndarray, scene_tree: cKDTree):
    """fitness 对整个场景（含箱底）算：平放的工件贴着箱底，它的大平面会被当成箱底去掉，
    只对这一团算的话贴合比例会偏低（E反 实测只剩 0.45）。coverage 只对这一团算。"""
    mp = np.asarray(model.pcd.points) @ T[:3, :3].T + T[:3, 3]
    d, _ = scene_tree.query(mp)
    inl = d < INLIER
    fitness = float(inl.mean())
    rmse = float(np.sqrt(np.mean(d[inl] ** 2))) if inl.any() else 1.0
    d2, _ = cKDTree(mp).query(target_pts)
    coverage = float((d2 < INLIER * 1.5).mean())
    return fitness, coverage, rmse


def align(model: Model, target, scene_tree: cKDTree):
    """把模型配到一团点上，返回 (pose, fitness, coverage, rmse)。"""
    tp = np.asarray(target.points)
    ct, at = _pca(tp)
    best = None
    # 粗配准 1：主轴对齐，长轴、短轴的正负号有 4 种组合（保持右手系）
    for sx, sy in ((1, 1), (-1, -1), (1, -1), (-1, 1)):
        S = np.diag([sx, sy, sx * sy])
        R0 = at @ S @ model.axes.T
        T = _icp(model, target, _pose(R0, ct - R0 @ model.centroid))
        f, cov, r = _evaluate(model, T, tp, scene_tree)
        if best is None or f + 0.3 * cov > best[1] + 0.3 * best[2]:
            best = (T, f, cov, r)
    # 粗配准 2：对不上时用 FPFH + RANSAC（两个工件挨在一起成了一团时有用）。
    # Open3D 的 RANSAC 是多线程的，固定种子结果也不完全一样，偶尔一次没找到：最多试 RANSAC_TRIES 次
    reg = o3d.pipelines.registration
    feat = None
    for _ in range(RANSAC_TRIES):
        if best[1] >= 0.75:
            break
        feat = feat if feat is not None else _fpfh(target)
        res = reg.registration_ransac_based_on_feature_matching(
            model.pcd, target, model.fpfh, feat, True, VOXEL * 2,
            reg.TransformationEstimationPointToPoint(False), 3,
            [reg.CorrespondenceCheckerBasedOnEdgeLength(0.9), reg.CorrespondenceCheckerBasedOnDistance(VOXEL * 2)],
            reg.RANSACConvergenceCriteria(20000, 0.999))
        T = _icp(model, target, res.transformation)
        f, cov, r = _evaluate(model, T, tp, scene_tree)
        if f + 0.3 * cov > best[1] + 0.3 * best[2]:
            best = (T, f, cov, r)
    return best


def merge_clusters(clusters: list, pts: np.ndarray, max_extent: float, gap: float = 0.015) -> list:
    """把一个工件被拆开的几团并回来：折弯处侧壁陡、相机几乎拍不到点，工件常在折弯处断成两团。

    两团最近距离 < gap，并且合起来的外形不超过一个工件的大小（max_extent × 1.1），就合并。
    两个挨着的工件合起来比一个工件长，不会被合并。
    """
    groups = [np.asarray(c) for c in clusters]
    changed = True
    while changed:
        changed = False
        trees = [cKDTree(pts[g]) for g in groups]
        pairs = []
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                d = trees[i].query(pts[groups[j]], distance_upper_bound=gap)[0].min()
                if d < gap:
                    pairs.append((d, i, j))
        for _, i, j in sorted(pairs):
            both = pts[np.concatenate([groups[i], groups[j]])]
            if np.linalg.norm(both.max(0) - both.min(0)) <= max_extent * 1.1:
                groups[i] = np.concatenate([groups[i], groups[j]])
                del groups[j]
                changed = True
                break
    return groups


def match_scene(points: np.ndarray, models: list[Model], roi=None, min_fitness: float = 0.6,
                max_height: float | None = None) -> list[Detection]:
    """在场景点云里找工件。每一团用所有模型试一遍，取得分最高的模型（= 工件种类和正反面）。"""
    o3d.utility.random.seed(0)                  # RANSAC 固定随机种子：同一幅点云每次结果一样
    pair_sides(models)
    clusters, objs, scene = segment(points, roi, max_height=max_height)
    scene_tree = cKDTree(np.asarray(scene.points))
    clusters = merge_clusters(clusters, np.asarray(objs.points), max(m.extent for m in models))
    out = []
    min_pts = min(len(m.pcd.points) for m in models)
    for k, idx in enumerate(clusters):
        target = objs.select_by_index(idx)
        # 一团里可能有几个挨着的工件：找到一个，就把它解释掉的点去掉，剩下的再找，最多 4 次
        for _ in range(4):
            tp = np.asarray(target.points)
            if len(tp) < 0.3 * min_pts:
                break
            t0 = time.perf_counter()
            size = float(np.linalg.norm(tp.max(0) - tp.min(0)))
            cand = {}
            for m in models:
                if size < 0.5 * m.extent:          # 这一团比模型小很多：不可能是它
                    continue
                T, f, cov, r = align(m, target, scene_tree)
                cand[id(m)] = Detection(m, T, f, cov, r, k, _distinct_fit(m, T, scene_tree, f))
            # 正反面公平比较：另一面配得更好时，用另一面的位置（换算到本模型）再配一次本模型，
            # 免得本模型只是粗配准没找对位置就输了（挨着别的工件时常见）
            for m in models:
                o = cand.get(id(m.other)) if m.other is not None else None
                if id(m) not in cand or o is None or o.score <= cand[id(m)].score:
                    continue
                T = _icp(m, target, o.pose @ np.linalg.inv(m.other.other_T))
                f, cov, r = _evaluate(m, T, tp, scene_tree)
                det = Detection(m, T, f, cov, r, k, _distinct_fit(m, T, scene_tree, f))
                if det.score > cand[id(m)].score:
                    cand[id(m)] = det
            best = max(cand.values(), key=lambda d: d.score, default=None)
            tried = {d.model.name + d.model.side: round(d.score, 3) for d in cand.values()}
            if best is None or best.fitness < min_fitness:
                break
            best.seconds = time.perf_counter() - t0
            best.tried = tried
            out.append(best)
            mp = np.asarray(best.model.pcd.points) @ best.pose[:3, :3].T + best.pose[:3, 3]
            rest = cKDTree(mp).query(tp)[0] > VOXEL * 2.5
            if rest.sum() == len(tp):
                break
            target = target.select_by_index(np.flatnonzero(rest))
    return order(dedupe(out))


def dedupe(dets: list[Detection]) -> list[Detection]:
    """去重：两个结果中心距离小于小的那个工件尺寸的 30%，算同一个工件，只留得分高的。"""
    keep = []
    for d in sorted(dets, key=lambda d: -d.score):
        if all(np.linalg.norm(d.center - k.center) > 0.3 * min(d.model.extent, k.model.extent) for k in keep):
            keep.append(d)
    return keep


def order(dets: list[Detection]) -> list[Detection]:
    """抓取顺序：得分可靠的在前，按高度从上到下（相机坐标系 Z 小 = 离相机近 = 高）；不可靠的放后面，按得分。"""
    good = sorted([d for d in dets if d.score >= CONFIDENT], key=lambda d: d.center[2])
    rest = sorted([d for d in dets if d.score < CONFIDENT], key=lambda d: -d.score)
    return good + rest


def rotation_error_deg(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
