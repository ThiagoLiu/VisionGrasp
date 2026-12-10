"""自研 3D 匹配（只用 CPU）。

思路和 Mech-Vision 的“3D 匹配”一样，都是几何方法，不用显卡：
1. 分割：裁出料框 ROI → 抽稀 → 去掉箱底平面 → 按“表面是否连续”切成一块一块的面片。
   相邻两点法向夹角小、又在同一个切平面上才连在一起：叠在一起的工件之间有高度台阶，
   钣金折弯处法向突变，都会被切开。所以一个面片只属于一个工件（一个工件可能有几个面片）。
   以前按距离聚类，堆在一起的工件会连成一大团，2、3 号场景几乎认不出来。
2. 粗配准：模型也预先切成面片。场景面片和模型面片各自做主成分分析（长轴、短轴、法向）对齐，
   试几种朝向；场景面片被别的工件压住一截时，再试两头对齐。所有初始位姿一起做查表 ICP（_Grid + _icp_batch，
   numpy 向量化，最近点查表），快速打分选出最好的几个。
3. 精配准：点到面 ICP（Open3D）；最好的结果还不够好时，再用广义 ICP（面到面）配一次。
4. 打分（考虑遮挡）：模型点沿相机视线看，
   - 前面有别的东西挡着 → 被遮挡，不算；拍不到点 → 不知道，不算；
   - 剩下露出来的点里有多少贴着场景表面 = fitness；
   - 场景表面在模型点后面（模型悬在“看得见是空的”地方）= conflict，扣分，用来排除错误位姿；
   - coverage：这块面片被模型解释的比例；distinct：正反面“区别点”的贴合率。
   区别点：把反面模型配到正面模型上，正面里对不上的点（孔位、缺口、折弯方向不同的地方），反过来也一样。
5. 选结果：每个面片各找一次（主程序里分给几个子进程同时算，见 own.py），得分高的先收下，它占掉的点别的结果不能再用。
   先找大面片，不够数再找小面片（two_rounds）。
6. 排序：得分够的按高度（上层先抓），其余按得分。

主要接口：
    Model.from_points(name, side, points, normals)    准备一个模型（抽稀、算法向、切面片）
    segment(points, roi=None) -> (objs, scene, floor)   去掉箱底后的点、整个 ROI（打分用）、箱底平面
    surface_facets(pcd) -> list[下标数组]               按表面连续性切面片，从大到小
    pair_sides(models)                                  算正反面区别点（match_scene 会自动调用）
    prepare / match_facets / two_rounds / select       分开的几步（own.py 多进程用）
    match_scene(points, models, roi=None) -> list[Detection]   本进程多线程的完整流程
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import open3d as o3d
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

VOXEL = 0.002            # 抽稀体素（米）
COARSE = 0.005           # 粗配准用的更稀的体素：点数约 1/6，快很多
FLOOR_TOL = 0.003        # 离箱底平面多近算箱底
FACET_ANGLE = 20         # 面片：相邻点法向夹角小于这个（度）才算连着
FACET_STEP = 0.0008      # 面片：相邻点离对方切平面小于这个（米）才算连着（叠放工件之间的台阶比这大）
FACET_BIG = 400          # 大面片（2 mm 一个点，约 16 cm²）：先用它们找工件
FACET_MIN = 150          # 小面片（多是边角碎片、被压住的工件露出的一角）：大面片找完还不够数时才找，跳过已认出的
INLIER = 0.0015          # 打分：离表面多近算贴合
OCCLUDE = 0.004          # 视线方向前后差多少算“被挡住”/“悬空”
MIN_VISIBLE = 0.3        # 模型至少露出这么多才算认出（全被压在下面的不要）
MIN_SCORE = 0.6          # 得分低于这个不算认出（位姿多半不对，抓不准）
DISTINCT_GAP = 0.002     # 正反面区别点：离另一面模型多远算对不上
CONFIDENT = 0.8          # 得分到这个数算可靠，按高度排在前面
THREADS = 4              # 同时算几个面片
KINDS_KEEP = 2           # 不知道是哪种工件时，粗配准后只精配最像的几种
KEEP_HYPO = 2            # 每个模型粗配准后留几个位姿去精配
QUICK_MIN = 0.6          # 粗配准快速得分（满分 1.5）低于这个，直接放弃这个面片
FINE_VOXEL = 0.003       # 精配准用的模型点间距
FINE_ITER = 30           # 精配准 ICP 最多迭代次数
HOPELESS = 0.4           # 精配准后最好得分低于这个，就不再做正反面公平比较和广义 ICP
FINE_MARGIN = 0.15       # 粗配准快速得分和最好的差不超过这个的模型才精配
START_ICP = 5            # 每个模型最多拿几个初始位姿去做粗配准 ICP
GRID_CELL = 0.0025       # 最近点查表的格子大小（米）
COARSE_ITER = 10         # 粗配准（查表 ICP）迭代次数
ICP_PTS = 250            # 粗配准每个模型最多用多少个点


@dataclass
class Model:
    name: str
    side: str
    pcd: o3d.geometry.PointCloud          # 抽稀后带法向的模型点（模型坐标系）
    centroid: np.ndarray
    axes: np.ndarray                      # 3x3 主轴（列向量），第 3 列是法向
    extent: float = 0.0
    distinct: np.ndarray | None = None    # 和另一面对不上的点（模型坐标系），pair_sides() 算
    other: "Model | None" = None          # 另一面的模型
    other_T: np.ndarray | None = None     # 本模型坐标系 → 另一面模型坐标系（两面配得最好时）
    coarse: o3d.geometry.PointCloud | None = None   # 粗配准用的稀疏模型点
    facets: list = field(default_factory=list)      # 最大的几个面片 + 整个模型：(中心, 主轴 3x3, 长宽(米), 平均法向)
    oriented: bool = False                # 法向是否都朝着拍模型时的相机（Mech-Vision 导出的模型是）
    coarse_pts: np.ndarray | None = None
    icp_pts: np.ndarray | None = None
    icp_nrm: np.ndarray | None = None
    fine: object = None
    grid: "_Grid | None" = None

    @staticmethod
    def from_points(name: str, side: str, points: np.ndarray, normals: np.ndarray | None = None) -> "Model":
        pcd = _cloud(points, normals).voxel_down_sample(VOXEL)
        oriented = pcd.has_normals()
        if not oriented:
            pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=VOXEL * 3, max_nn=30))
        pts, nrm = np.asarray(pcd.points), np.asarray(pcd.normals)
        if oriented:            # 法向朝着原点（拍模型的相机）的比例够高，才相信法向的正负
            oriented = float(((nrm * -pts).sum(1) > 0).mean()) > 0.9
        c, axes = _pca(pts)
        m = Model(name, side, pcd, c, axes, extent=float(np.linalg.norm(pts.max(0) - pts.min(0))), oriented=oriented)
        m.coarse = pcd.voxel_down_sample(COARSE)
        m.fine = pcd.voxel_down_sample(FINE_VOXEL)     # 精配准用（点数约一半，快一倍；打分仍用全部点）
        m.coarse_pts = np.asarray(m.coarse.points)
        step = max(1, len(m.coarse_pts) // ICP_PTS)       # 粗配准用的点：再隔几个取一个，够用、快
        m.icp_pts, m.icp_nrm = m.coarse_pts[::step], np.asarray(m.coarse.normals)[::step]
        m.grid = _Grid(m.coarse_pts)               # 快速打分时查场景面片点离模型多远
        for idx in surface_facets(pcd)[:3]:
            if len(idx) >= max(40, 0.1 * len(pts)):
                m.facets.append(_facet_frame(pts[idx], nrm[idx]))
        # 整个模型也当一个面片：折弯很缓时，场景里整个工件可能连成一块（模型却在折弯处断开），反过来也一样
        m.facets.append(_facet_frame(pts, nrm))
        return m


@dataclass
class Detection:
    model: Model
    pose: np.ndarray            # 4x4，模型坐标系 → 场景（相机）坐标系
    fitness: float              # 露出来的模型点里贴合场景的比例
    coverage: float             # 起点面片被模型解释的比例
    rmse: float                 # 贴合点的均方根距离（米）
    cluster: int                # 从第几个面片找到的
    distinct: float = 0.0       # 正反面区别点的贴合比例（没有另一面时 = fitness）
    visible: float = 1.0        # 模型露出来的比例（被别的工件压住的部分不算）
    conflict: float = 0.0       # 模型悬空（场景表面在它后面）的比例，正确位姿接近 0
    seconds: float = 0.0
    tried: dict = field(default_factory=dict)   # 每个模型的得分，例如 {"A正": 0.95, "A反": 0.62}
    claim: np.ndarray | None = None             # 它解释掉的场景点（objs 里的下标）

    @property
    def score(self) -> float:
        return 0.5 * self.fitness + 0.2 * self.coverage + 0.3 * self.distinct - self.conflict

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


def _facet_frame(pts: np.ndarray, nrm: np.ndarray):
    """面片的中心、主轴、长宽、平均法向。"""
    c, axes = _pca(pts)
    local = (pts - c) @ axes
    return c, axes, np.ptp(local[:, :2], axis=0), nrm.mean(axis=0)


def _pose(R, t) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, t
    return T


def _move(pts: np.ndarray, T: np.ndarray) -> np.ndarray:
    return pts @ T[:3, :3].T + T[:3, 3]


# ---------------------------------------------------------------- 最近点查表、批量 ICP
class _Grid:
    """最近点查表：点放进 GRID_CELL 的格子，距离变换算出每个格子最近的有点的格子（建一次约 0.1~0.3 s），
    之后查最近点只是查表，比 KD 树快几十倍、也不占 Python 的全局锁。结果是近似最近点（差一个格子以内），
    粗配准、快速打分够用；精配准仍用 Open3D 的 ICP。R：格子的坐标轴（列向量），让格子贴着箱底摆、少用格子。"""

    def __init__(self, pts: np.ndarray, normals: np.ndarray | None = None, R: np.ndarray | None = None,
                 margin: float = 0.01):
        self.pts, self.normals = pts, normals
        self.R = np.eye(3) if R is None else R
        local = pts @ self.R
        self.lo = local.min(0) - margin
        self.shape = np.ceil((local.max(0) + margin - self.lo) / GRID_CELL).astype(int) + 1
        ijk = tuple(((local - self.lo) / GRID_CELL).astype(int).T)
        empty = np.ones(self.shape, bool)
        empty[ijk] = False
        owner = np.zeros(self.shape, np.int32)
        owner[ijk] = np.arange(len(pts), dtype=np.int32)
        ind = ndimage.distance_transform_edt(empty, return_distances=False, return_indices=True)
        self.near = owner[tuple(ind)].ravel()

    def query(self, q: np.ndarray):
        """q (..., 3) → (最近点下标, 距离)，形状和 q 去掉最后一维一样。"""
        flat = q.reshape(-1, 3)
        c = np.floor((flat @ self.R - self.lo) / GRID_CELL).astype(np.int64)
        np.clip(c, 0, self.shape - 1, out=c)
        idx = self.near[np.ravel_multi_index(c.T, self.shape)]
        d = np.linalg.norm(flat - self.pts[idx], axis=1)
        return idx.reshape(q.shape[:-1]), d.reshape(q.shape[:-1])


def _rot(v: np.ndarray) -> np.ndarray:
    """一批旋转向量 (H,3) → 旋转矩阵 (H,3,3)（罗德里格斯公式）。"""
    th = np.linalg.norm(v, axis=1)[:, None, None]
    k = v / np.maximum(th[:, :, 0], 1e-12)
    K = np.zeros((len(v), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -k[:, 2], k[:, 1], -k[:, 0]
    K -= K.transpose(0, 2, 1)
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def _pad(srcs: list) -> tuple[np.ndarray, np.ndarray]:
    """几组点数不同的点拼成 (H,n,3)，不足的补 0，mask 标出哪些是真点。"""
    n = max(len(a) for a in srcs)
    out = np.zeros((len(srcs), n, 3))
    mask = np.zeros((len(srcs), n), bool)
    for i, a in enumerate(srcs):
        out[i, :len(a)], mask[i, :len(a)] = a, True
    return out, mask


def _icp_batch(src: np.ndarray, Ts: np.ndarray, grid: _Grid, center: np.ndarray,
               dist: float = COARSE * 2, iters: int = COARSE_ITER, mask: np.ndarray | None = None,
               src_n: np.ndarray | None = None) -> np.ndarray:
    """一批初始位姿同时做点到面 ICP（numpy 向量化 + 查表找最近点）。返回 (H,4,4)。
    src：(n,3) 所有位姿共用一组模型点，或 (H,n,3) 每个位姿一组（不同模型，用 _pad 拼，mask 标真点）。
    src_n：模型点的法向（和 src 同形状），给了就丢掉法向差太多（> 45°）的对应点——查表是近似最近点，
    墙角处会找到旁边另一个面上的点，不丢的话会把位姿推偏几毫米。
    线性化时绕 center（面片中心）转，数值上比绕相机原点稳。"""
    T = np.array(Ts, dtype=float)
    if src.ndim == 2:
        src = np.broadcast_to(src, (len(T), *src.shape))
        if src_n is not None:
            src_n = np.broadcast_to(src_n, src.shape)
    for _ in range(iters):
        P = src @ T[:, :3, :3].transpose(0, 2, 1) + T[:, None, :3, 3]            # (H,n,3)
        idx, d = grid.query(P)
        w = d < dist
        if mask is not None:
            w &= mask
        q, nq = grid.pts[idx], grid.normals[idx]
        if src_n is not None:
            w &= np.abs(((src_n @ T[:, :3, :3].transpose(0, 2, 1)) * nq).sum(2)) > 0.7
        w = w[..., None]
        a = P - center
        J = np.concatenate([a[..., [1]] * nq[..., [2]] - a[..., [2]] * nq[..., [1]],      # a × n（手写比 np.cross 快）
                            a[..., [2]] * nq[..., [0]] - a[..., [0]] * nq[..., [2]],
                            a[..., [0]] * nq[..., [1]] - a[..., [1]] * nq[..., [0]], nq], axis=2) * w   # (H,n,6)
        r = ((P - q) * nq).sum(2, keepdims=True) * w                              # (H,n,1)
        Jt = J.transpose(0, 2, 1)
        x = np.linalg.solve(Jt @ J + np.eye(6) * 1e-6, -(Jt @ r))[..., 0]         # (H,6)
        dR = _rot(x[:, :3])
        D = np.tile(np.eye(4), (len(T), 1, 1))
        D[:, :3, :3] = dR
        D[:, :3, 3] = center - dR @ center + x[:, 3:]
        T = D @ T
    return T


# ---------------------------------------------------------------- 分割
def segment(points: np.ndarray, roi=None, max_height: float | None = None):
    """返回 (objs, scene, floor_n)：floor_n 是箱底平面法向（朝相机）；objs 是去掉箱底后的点（带法向，朝相机），scene 是抽稀后的整个 ROI（含箱底），打分用。

    roi：vision.roi.Roi（相机坐标系的轴对齐框），或 Mech-Vision 的有向框 (中心 3, 旋转 3x3, 半长 3)，None 表示不裁。
    max_height：只留箱底以上这么高（米）以内的点，去掉箱壁、箱沿。None 表示不限。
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
    return pcd.select_by_index(np.flatnonzero(keep)), pcd, (n, d0)


def surface_facets(pcd, angle: float = FACET_ANGLE, step: float = FACET_STEP) -> list[np.ndarray]:
    """按表面连续性切面片，返回每块的点下标，从大到小。全部向量化，3 万点约 0.1 s。"""
    p, nr = np.asarray(pcd.points), np.asarray(pcd.normals)
    if len(p) < 3:
        return []
    pairs = cKDTree(p).query_pairs(VOXEL * 1.8, output_type="ndarray")
    if len(pairs) == 0:
        return []
    i, j = pairs[:, 0], pairs[:, 1]
    d = p[j] - p[i]
    ok = ((np.abs((nr[i] * nr[j]).sum(1)) > np.cos(np.radians(angle)))
          & (np.abs((nr[i] * d).sum(1)) < step) & (np.abs((nr[j] * d).sum(1)) < step))
    graph = coo_matrix((np.ones(ok.sum()), (i[ok], j[ok])), shape=(len(p), len(p)))
    _, lab = connected_components(graph, directed=False)
    order = np.argsort(lab, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(lab[order])) + 1)
    return sorted(groups, key=len, reverse=True)


# ---------------------------------------------------------------- 打分
class _Scene:
    """打分要用的场景数据：整个 ROI 的点（含箱底）、去掉箱底后的点，以及按相机视线方向查找的索引。"""

    def __init__(self, objs, scene, floor=None, max_height: float | None = None):
        self.sp = np.asarray(scene.points)
        # 查表用的点：箱底以上（含箱底）一层，格子贴着箱底摆，格子少、建得快
        sn = np.asarray(scene.normals)
        if floor is not None:
            n, d0 = floor
            h = self.sp @ n + d0
            band = (h > -FLOOR_TOL) & (h < (max_height or 0.1) + 0.01)
            z = np.asarray(n, float)
            x = np.cross(z, [0, 1.0, 0]) if abs(z[1]) < 0.9 else np.cross(z, [1.0, 0, 0])
            x /= np.linalg.norm(x)
            R = np.c_[x, np.cross(z, x), z]
        else:
            band, R = np.ones(len(self.sp), bool), None
        self.grid = _Grid(self.sp[band], sn[band], R)
        self.tree = cKDTree(self.sp)
        self.ray_tree = cKDTree(self.sp[:, :2] / self.sp[:, 2:3])      # 视线方向 (x/z, y/z)
        self.objs = objs
        self.op = np.asarray(objs.points)
        self.otree = cKDTree(self.op)

    def __getstate__(self):
        """传给识别子进程用：Open3D 的点云不能直接序列化，换成数组，到了子进程再建回来。"""
        d = self.__dict__.copy()
        d["objs"] = (self.op, np.asarray(self.objs.normals))
        return d

    def __setstate__(self, d):
        pts, nrm = d["objs"]
        d["objs"] = _cloud(pts, nrm)
        self.__dict__.update(d)

    def classify(self, mp: np.ndarray):
        """模型点分类，返回 (贴合, 露出, 悬空, 离表面距离)。露出 = 没被挡住、也不是拍不到。"""
        d, _ = self.tree.query(mp, distance_upper_bound=INLIER)      # 只关心贴不贴合：限定距离查得快
        inl = d < INLIER
        visible, conflict = inl.copy(), np.zeros(len(mp), bool)
        rest = np.flatnonzero(~inl)
        if len(rest):
            q = mp[rest]
            r = 1.5 * VOXEL / float(np.median(mp[:, 2]))
            dd, ii = self.ray_tree.query(q[:, :2] / q[:, 2:3], distance_upper_bound=r)
            found = np.isfinite(dd)
            dz = np.zeros(len(q))
            dz[found] = self.sp[ii[found], 2] - q[found, 2]
            visible[rest] = found & (dz > -OCCLUDE)          # 前面没东西挡着、也拍到了点
            conflict[rest] = found & (dz > OCCLUDE)          # 场景表面在模型后面：模型悬空
        return inl, visible, conflict, d


def _evaluate(model: Model, T: np.ndarray, ctx: _Scene, seed: np.ndarray):
    """返回 (fitness, coverage, rmse, distinct, visible, conflict)。seed 是起点面片的点。"""
    mp = _move(np.asarray(model.pcd.points), T)
    inl, vis, con, d = ctx.classify(mp)
    nv = max(int(vis.sum()), 1)
    fitness = float(inl.sum()) / nv
    rmse = float(np.sqrt(np.mean(d[inl] ** 2))) if inl.any() else 1.0
    coverage = float((cKDTree(mp).query(seed, distance_upper_bound=INLIER * 1.5)[0] < INLIER * 1.5).mean())
    distinct = fitness
    if model.distinct is not None and len(model.distinct):
        di, dv, _, _ = ctx.classify(_move(model.distinct, T))
        if dv.sum() >= 10:
            distinct = float(di.sum()) / float(dv.sum())
    return fitness, coverage, rmse, distinct, float(vis.mean()), float(con.sum()) / nv


def _icp(model: Model, target, init: np.ndarray, dists=(VOXEL * 4, VOXEL * 1.5), source=None, iters=40):
    reg = o3d.pipelines.registration
    T = init
    for dist in dists:
        T = reg.registration_icp(source or model.pcd, target, dist, T, reg.TransformationEstimationPointToPlane(),
                                 reg.ICPConvergenceCriteria(max_iteration=iters)).transformation
    return T


def _gicp(model: Model, target, init: np.ndarray, dists=(VOXEL * 3, VOXEL * 1.5)):
    """广义 ICP（面到面）：工件斜搭在别的工件上时，点到面 ICP 常常滑到旁边的工件上，它更稳（2 号场景实测）。"""
    reg = o3d.pipelines.registration
    T = init
    for dist in dists:
        T = reg.registration_generalized_icp(model.pcd, target, dist, T,
                                             reg.TransformationEstimationForGeneralizedICP(),
                                             reg.ICPConvergenceCriteria(max_iteration=40)).transformation
    return T


# ---------------------------------------------------------------- 配准
def _starts(model: Model, fc, fa, fext, fn):
    """场景面片 (中心 fc, 主轴 fa, 长宽 fext, 平均法向 fn) 对上模型面片的初始位姿。"""
    out = []
    for gc, ga, gext, gn in model.facets:
        if fext[0] > gext[0] * 1.25 + 0.005 or fext[1] > gext[1] * 1.4 + 0.005:   # 场景面片比模型面片大：不可能
            continue
        # 场景面片短一截（被压住）：中心对齐之外，再试两头对齐
        shifts = [0.0]
        if fext[0] < 0.8 * gext[0]:
            s = (gext[0] - fext[0]) / 2
            shifts += [s, -s]
        for sx, sy in ((1, 1), (-1, -1), (1, -1), (-1, 1)):
            S = np.diag([sx, sy, sx * sy])
            R0 = fa @ S @ ga.T
            if model.oriented and (R0 @ gn) @ fn <= 0:        # 法向反了：模型的这一面朝着箱底
                continue
            for s in shifts:
                out.append(_pose(R0, fc + fa[:, 0] * s * sx - R0 @ gc))
    return out


def _quick_batch(model: Model, Ts: np.ndarray, ctx: "_Scene", seed_c: np.ndarray) -> np.ndarray:
    """一批位姿的快速得分（查表，近似）：稀疏模型点贴合场景的比例 + 0.5 × 面片被模型解释的比例。满分 1.5。"""
    P = model.coarse_pts @ Ts[:, :3, :3].transpose(0, 2, 1) + Ts[:, None, :3, 3]
    f = (ctx.grid.query(P)[1] < INLIER * 2).mean(1)
    S = (seed_c[None] - Ts[:, None, :3, 3]) @ Ts[:, :3, :3]          # 面片点换到模型坐标系
    cov = (model.grid.query(S)[1] < COARSE).mean(1)
    return f + 0.5 * cov


def align(model: Model, target, scene_tree: cKDTree | None = None):
    """把模型配到一块点（target，带法向）上，不考虑遮挡，返回 (pose, fitness)。pair_sides 用。"""
    tp = np.asarray(target.points)
    tf = _facet_frame(tp, np.asarray(target.normals))
    tc = target.voxel_down_sample(COARSE)
    tree = scene_tree or cKDTree(tp)
    best = (np.eye(4), -1.0)
    m2 = Model(model.name, model.side, model.pcd, model.centroid, model.axes, coarse=model.coarse,
               facets=[_facet_frame(np.asarray(model.pcd.points), np.asarray(model.pcd.normals))])
    for T0 in _starts(m2, *tf) or [np.eye(4)]:
        T = _icp(model, tc, T0, (COARSE * 2,), model.coarse)
        T = _icp(model, target, T, (VOXEL * 3, VOXEL * 1.5))
        f = float((tree.query(_move(np.asarray(model.pcd.points), T))[0] < INLIER).mean())
        if f > best[1]:
            best = (T, f)
    return best


def pair_sides(models: list[Model]) -> None:
    """同一种工件的正、反两个模型互相配一下，记下各自的区别点（每对算一次）。"""
    by_name = {}
    for m in models:
        by_name.setdefault(m.name, {})[m.side] = m
    for pair in by_name.values():
        if set(pair) != {"正", "反"} or all(m.distinct is not None for m in pair.values()):
            continue
        for a, b in ((pair["正"], pair["反"]), (pair["反"], pair["正"])):
            ap = np.asarray(a.pcd.points)
            T, _ = align(b, a.pcd, cKDTree(ap))
            d, _ = cKDTree(_move(np.asarray(b.pcd.points), T)).query(ap)
            a.distinct = ap[d > DISTINCT_GAP]
            b.other, b.other_T = a, T


def _match_facet(k: int, seed_idx: np.ndarray, models: list[Model], ctx: _Scene,
                 min_fitness: float) -> Detection | None:
    """从一个面片出发找工件：返回得分最高的结果（够格的话）。"""
    t0 = time.perf_counter()
    sp, sn = ctx.op[seed_idx], np.asarray(ctx.objs.normals)[seed_idx]
    fc, fa, fext, fn = _facet_frame(sp, sn)
    seed_c = np.asarray(_cloud(sp).voxel_down_sample(COARSE).points)
    # 只用面片周围的点精配准（快）：半径 = 最大的模型尺寸
    reach = max(m.extent for m in models) * 1.05
    crop_idx = np.asarray(ctx.otree.query_ball_point(fc, reach), dtype=int)
    crop = ctx.objs.select_by_index(crop_idx)
    # 粗配准：每个模型的初始位姿先不做 ICP 快速打分，最像的 START_ICP 个一起做查表 ICP，再打分留最好的几个
    hypo = {}
    for m in models:
        starts = _starts(m, fc, fa, fext, fn)
        if not starts:
            continue
        Ts = np.array(starts)
        if len(Ts) > START_ICP:
            Ts = Ts[np.argsort(-_quick_batch(m, Ts, ctx, seed_c))[:START_ICP]]
        Ts = _icp_batch(m.icp_pts, Ts, ctx.grid, fc, src_n=m.icp_nrm)
        q = _quick_batch(m, Ts, ctx, seed_c)
        hypo[id(m)] = [(float(q[i]), Ts[i]) for i in np.argsort(-q)[:KEEP_HYPO]]
    if max((h[0][0] for h in hypo.values()), default=0) < QUICK_MIN:    # 粗配准就很差：不是工件库里的东西
        return None
    use = [m for m in models if id(m) in hypo]
    kinds = {m.name for m in use}
    if len(kinds) > KINDS_KEEP:        # 种类多时只精配最像的几种（正反面一起留）
        best_of = {n: max(hypo[id(m)][0][0] for m in use if m.name == n) for n in kinds}
        keep = sorted(kinds, key=lambda n: -best_of[n])[:KINDS_KEEP]
        use = [m for m in use if m.name in keep]
    # 只精配得分接近最好的几个模型，加上最好的那个的另一面（正反面要比较）
    top = max(use, key=lambda m: hypo[id(m)][0][0])
    q_top = hypo[id(top)][0][0]
    use = [m for m in use if m is top or m is top.other or hypo[id(m)][0][0] >= q_top - FINE_MARGIN]

    def refine(m: Model, T0: np.ndarray, gicp: bool = False) -> Detection:
        """精配准（Open3D）：目标只取预测的工件中心周围的点（点少、快）。粗配准已经很近，点到面 ICP 一级就够；
        gicp=True 用广义 ICP（慢 3 倍）。"""
        c = T0[:3, :3] @ m.centroid + T0[:3, 3]
        idx = np.asarray(ctx.otree.query_ball_point(c, m.extent * 0.6 + 0.01), dtype=int)
        tgt = ctx.objs.select_by_index(idx) if len(idx) >= 30 else crop
        T = _gicp(m, tgt, T0) if gicp else _icp(m, tgt, T0, (VOXEL * 2,), source=m.fine, iters=FINE_ITER)
        return Detection(m, T, *_eval_args(m, T, ctx, sp, k))

    cand = {}
    for m in use:
        for _, T0 in hypo[id(m)]:
            det = refine(m, T0)
            if id(m) not in cand or det.score > cand[id(m)].score:
                cand[id(m)] = det
            if cand[id(m)].score >= CONFIDENT:      # 已经配得很好，不用再试下一个粗配准位姿
                break
    if max(d.score for d in cand.values()) < HOPELESS:      # 精配完还差得远：不是工件（或挡得太多），不再补救
        return None
    # 正反面公平比较：另一面配得更好时，用另一面的位置（换算到本模型）再配一次本模型
    for m in use:
        o = cand.get(id(m.other)) if m.other is not None else None
        if id(m) not in cand or o is None or o.score <= cand[id(m)].score:
            continue
        det = refine(m, o.pose @ np.linalg.inv(m.other.other_T))
        if det.score > cand[id(m)].score:
            cand[id(m)] = det
    best = max(cand.values(), key=lambda d: d.score, default=None)
    if best is not None and best.score < CONFIDENT:
        # 还不够好：最像的模型从粗配准位姿出发，用广义 ICP 再配一次（斜搭在别的工件上时常见）
        for d in sorted(cand.values(), key=lambda d: -d.score)[:1]:
            det = refine(d.model, hypo[id(d.model)][0][1], gicp=True)
            if det.score > cand[id(d.model)].score:
                cand[id(d.model)] = det
        best = max(cand.values(), key=lambda d: d.score)
    if best is None or best.score < MIN_SCORE or best.fitness < min_fitness or best.visible < MIN_VISIBLE or best.coverage < 0.5:
        return None
    best.tried = {d.model.name + d.model.side: round(d.score, 3) for d in cand.values()}
    mp = _move(np.asarray(best.model.pcd.points), best.pose)
    near = cKDTree(mp).query(ctx.op[crop_idx], distance_upper_bound=VOXEL * 2)[0] < VOXEL * 2
    best.claim = crop_idx[near]
    best.seconds = time.perf_counter() - t0
    return best


def _eval_args(m, T, ctx, seed, k):
    f, cov, r, dis, vis, con = _evaluate(m, T, ctx, seed)
    return f, cov, r, k, dis, vis, con


def prepare(points: np.ndarray, models: list[Model], roi=None, max_height: float | None = None):
    """识别前的准备：分割、建打分用的场景数据、切面片（从高到低排）。返回 (ctx, seeds)，没东西时 ctx = None。"""
    o3d.utility.random.seed(0)
    pair_sides(models)
    objs, scene, floor = segment(points, roi, max_height=max_height)
    if len(objs.points) < 10:
        return None, []
    ctx = _Scene(objs, scene, floor, max_height)
    seeds = [s for s in surface_facets(objs) if len(s) >= FACET_MIN]
    seeds.sort(key=lambda s: ctx.op[s, 2].mean())           # 高的面片先找（相机坐标系 Z 小 = 高）
    return ctx, seeds


def two_rounds(ctx: "_Scene", seeds: list, run, max_results: int | None = None) -> list[Detection]:
    """先用大面片找；不够 max_results 个时，再用小面片找（跳过有把握的结果已经占掉的）。
    run([(序号, 点下标), ...]) → 对应的 Detection 或 None 列表（多线程或多进程地算）。"""
    big = [(k, s) for k, s in enumerate(seeds) if len(s) >= FACET_BIG]
    found = list(run(big)) if big else []
    out = select(found, ctx, max_results)
    if max_results is None or len(out) < max_results:
        claimed = np.zeros(len(ctx.op), bool)      # 只跳过有把握的结果占掉的；没把握的（可能认错面）让小面片再试
        for d in out:
            if d.score >= CONFIDENT:
                claimed[d.claim] = True
        small = [(k, s) for k, s in enumerate(seeds) if len(s) < FACET_BIG and claimed[s].mean() < 0.5]
        if small:
            found += list(run(small))
            out = select(found, ctx, max_results)
    return out


def select(found: list, ctx: "_Scene", max_results: int | None = None) -> list[Detection]:
    """从各面片的结果里挑：得分高的先收下，它解释的点别的结果不能再用（重叠 > 30% 的丢掉），中心太近的算同一个；
    收够 max_results 个就停。返回排好抓取顺序的结果。"""
    claimed = np.zeros(len(ctx.op), bool)
    out: list[Detection] = []
    for d in sorted((d for d in found if d is not None), key=lambda d: -d.score):
        if len(d.claim) and claimed[d.claim].mean() > 0.3:
            continue
        if any(np.linalg.norm(d.center - k.center) < 0.3 * min(d.model.extent, k.model.extent) for k in out):
            continue
        out.append(d)
        claimed[d.claim] = True
        if max_results is not None and len(out) >= max_results:
            break
    return order(out)


def match_facets(ctx: "_Scene", seeds: list, models: list[Model], min_fitness: float = 0.6) -> list:
    """一批面片各找一次工件（seeds：[(序号, 点下标), ...]），返回和 seeds 对应的 Detection 或 None。"""
    return [_match_facet(k, sd, models, ctx, min_fitness) for k, sd in seeds]


def match_scene(points: np.ndarray, models: list[Model], roi=None, min_fitness: float = 0.6,
                max_height: float | None = None, max_results: int | None = None) -> list[Detection]:
    """在场景点云里找工件，返回排好抓取顺序的结果（本进程里多线程算；
    主程序用 vision/matching/own.py 的多进程版本，快几倍）。max_results：最多返回几个。"""
    ctx, seeds = prepare(points, models, roi, max_height)
    if ctx is None:
        return []
    with ThreadPoolExecutor(max_workers=THREADS) as pool:
        return two_rounds(ctx, seeds, lambda todo: pool.map(
            lambda a: _match_facet(a[0], a[1], models, ctx, min_fitness), todo), max_results)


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
