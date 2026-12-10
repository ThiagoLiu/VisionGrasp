"""机械臂和周围环境的碰撞检测（运动前在软件里先算一遍，防止真机撞上）。

做法：
- 机械臂每节连杆用 1~3 个"胶囊体"（一段线段 + 半径）近似，由 tools/fit_capsules.py 按艾利特官方碰撞网格拟合，
  完全包住网格（略大于真实外形）
- 柜子（台面）、地面、右侧另一台机械臂、料框（框壁、框底、支架）、放置台、配置里额外加的障碍物（长方体）
- 检查三类：自身碰撞（不相邻的连杆之间）、和柜子 / 地面 / 障碍物、和另一台机械臂
- 距离小于安全余量（collision.margin_m）就算碰撞
- 路径检查：movej 是控制器在关节空间里线性插补，所以按关节角每 1° 取一个姿态检查，和真机走的路径一致

只是软件层的预防。最后一道保护仍是示教器里的安全平面、碰撞检测灵敏度和急停按钮。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from robot import kinematics as kin

# 连杆名字：0 = 底座，1~6 = 关节 1~6 带动的部分，7 = 末端工具（电磁铁）
LINK_NAMES = ["底座", "转座", "大臂", "小臂", "腕部 1", "腕部 2", "法兰", "电磁铁"]

# 每节连杆的胶囊体：(连杆号, 起点, 终点, 半径)，起点终点在该连杆自己的坐标系里（和网格相同），单位米。
# 由 tools/fit_capsules.py 用艾利特官方碰撞网格（ROS2 描述包 meshes/cs620/collision）拟合，网格所有顶点都在胶囊体内
LINK_CAPSULES = [
    (0, (0.0000, 0.0000, 0.0328), (0.0000, 0.0000, 0.0328), 0.1248),
    (1, (-0.0000, -0.0079, -0.0934), (-0.0000, -0.0079, 0.0494), 0.1017),
    (1, (0.0000, -0.1070, 0.0010), (0.0000, -0.1070, 0.0581), 0.0920),
    (2, (-0.8853, 0.0000, 0.1570), (-0.8853, 0.0000, 0.2593), 0.0935),
    (2, (-0.7630, -0.0000, 0.2250), (-0.1164, -0.0000, 0.2250), 0.0921),
    (2, (-0.0079, 0.0000, 0.1313), (-0.0079, 0.0000, 0.2773), 0.1017),
    (3, (-0.7557, 0.0005, 0.0041), (-0.7557, 0.0005, 0.0934), 0.0672),
    (3, (-0.6496, -0.0000, 0.0613), (-0.0785, -0.0000, 0.0613), 0.0769),
    (3, (-0.0000, -0.0000, 0.0509), (-0.0000, -0.0000, 0.1211), 0.0770),
    (4, (0.0004, 0.0334, -0.0392), (0.0004, 0.0334, -0.0034), 0.0592),
    (4, (-0.0000, -0.0334, -0.0443), (-0.0000, -0.0334, -0.0012), 0.0599),
    (5, (-0.0004, -0.0334, -0.0392), (-0.0004, -0.0334, -0.0034), 0.0592),
    (5, (0.0000, 0.0334, -0.0443), (0.0000, 0.0334, -0.0012), 0.0599),
    (6, (0.0000, 0.0000, -0.0308), (0.0000, 0.0000, -0.0302), 0.0555),
]

# 自身碰撞检查哪些连杆对：相邻的连杆本来就连在一起，不查；另外几对结构上紧挨着、实际碰不到，也不查：
# 大臂和底座（横向错开）、小臂末端外壳和腕部 2、腕部 1 和法兰、腕部 2 和电磁铁
SELF_PAIRS = [(i, j) for i in range(8) for j in range(i + 2, 8) if (i, j) not in ((0, 2), (3, 5), (4, 6), (5, 7))]


@dataclass
class Hit:
    """一处碰撞：我们机械臂的哪节连杆，撞到什么，距离（负数表示已经穿进去）。"""
    link: int
    other: str
    distance: float

    def text(self) -> str:
        return f"{LINK_NAMES[self.link]} ↔ {self.other}（间距 {self.distance * 1000:.0f} mm）"


def _seg_seg_dist(p0, p1, q0, q1) -> np.ndarray:
    """多对线段之间的最近距离（向量化）。p0, p1, q0, q1 都是 (N, 3)。"""
    d1, d2, r = p1 - p0, q1 - q0, p0 - q0
    a = np.einsum("ij,ij->i", d1, d1)
    e = np.einsum("ij,ij->i", d2, d2)
    f = np.einsum("ij,ij->i", d2, r)
    c = np.einsum("ij,ij->i", d1, r)
    b = np.einsum("ij,ij->i", d1, d2)
    eps = 1e-12
    denom = a * e - b * b
    s = np.where(denom > eps, np.clip((b * f - c * e) / np.maximum(denom, eps), 0, 1), 0.0)
    t = (b * s + f) / np.maximum(e, eps)
    # t 超出 [0,1] 时夹紧，再反算 s
    s = np.where(t < 0, np.clip(-c / np.maximum(a, eps), 0, 1), np.where(t > 1, np.clip((b - c) / np.maximum(a, eps), 0, 1), s))
    t = np.clip(t, 0, 1)
    diff = (p0 + d1 * s[:, None]) - (q0 + d2 * t[:, None])
    return np.linalg.norm(diff, axis=1)


def _box_dist(pts: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """多个点到多个长方体（和坐标轴对齐）的距离，pts (N,3)，lo/hi (M,3) → (N,M)。点在盒子里面时为负的穿入深度。"""
    d_lo = lo[None] - pts[:, None]           # (N,M,3)
    d_hi = pts[:, None] - hi[None]
    out = np.linalg.norm(np.maximum(np.maximum(d_lo, d_hi), 0), axis=2)
    depth = np.min(np.minimum(-d_lo, -d_hi), axis=2)
    return np.where(depth > 0, -depth, out)


def _frames(q, base: np.ndarray | None = None) -> np.ndarray:
    """底座 + 6 个关节坐标系 + 电磁铁（和法兰同一坐标系），共 8 个 4x4 矩阵。"""
    f = [np.eye(4), *kin.fk_all(q)]
    f.append(f[-1])
    f = np.array(f)
    return f if base is None else base @ f


def _world_capsules(q, tool_len: float, tool_r: float, base: np.ndarray | None = None):
    """按关节角算出每个胶囊体在（我们机械臂）基座坐标系里的位置。返回 (连杆号, 起点, 终点, 半径) 列表（显示、调试用）。"""
    frames = _frames(q, base)
    caps = []
    for link, a, b, r in LINK_CAPSULES:
        f = frames[link]
        caps.append((link, f[:3, :3] @ a + f[:3, 3], f[:3, :3] @ b + f[:3, 3], r))
    if tool_len > 0:
        f = frames[7]
        caps.append((7, f[:3, 3].copy(), f[:3, 3] + f[:3, 2] * max(tool_len - tool_r, 0.0), tool_r))
    return caps


class CollisionChecker:
    """按 config 里的 scene（柜子、另一台机械臂、料框、放置台）和 collision（余量、电磁铁尺寸、障碍物）建立检查器。

    为了让轨迹规划能快速检查几千个姿态，所有几何关系在创建时准备好，每次检查只做一次正解和几次 numpy 运算（约 0.2 ms）。
    """

    def __init__(self, scene: dict | None = None, col: dict | None = None):
        scene, col = scene or {}, col or {}
        self.enabled = bool(col.get("enabled", True))
        self.margin = float(col.get("margin_m", 0.02))
        self.tool_len = float(col.get("tool_length_m", 0.15))
        self.tool_r = float(col.get("tool_radius_m", 0.05))

        # 我们机械臂的胶囊体（连杆坐标系下），最后一个是电磁铁：线段终点退回一个半径，半球端头正好到电磁铁端面
        # （终点在检查时还会按 tip_free 缩短）
        self.tool_end = max(self.tool_len - self.tool_r, 0.0)
        caps = list(LINK_CAPSULES) + ([(7, (0, 0, 0), (0, 0, self.tool_end), self.tool_r)] if self.tool_len > 0 else [])
        self.link = np.array([c[0] for c in caps])
        self.a_loc = np.array([c[1] for c in caps], float)
        self.b_loc = np.array([c[2] for c in caps], float)
        self.r = np.array([c[3] for c in caps], float)

        # 胶囊对胶囊：自身碰撞的胶囊对
        n = len(caps)
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)
                 if (min(self.link[i], self.link[j]), max(self.link[i], self.link[j])) in SELF_PAIRS]
        self.pi = np.array([p[0] for p in pairs], int)
        self.pj = np.array([p[1] for p in pairs], int)

        # 长方体障碍物：柜子（台面以下整个柜体）、地面、料框、放置台、配置里加的
        self.box_names, lo, hi = [], [], []

        def add_box(name, b):
            x0, x1, y0, y1, z0, z1 = b
            self.box_names.append(name)
            lo.append((x0, y0, z0))
            hi.append((x1, y1, z1))

        for name, b in scene_boxes(scene):
            add_box(name, b)
        for ob in col.get("obstacles") or []:
            add_box(ob.get("name", "障碍物"), ob["bounds"])
        self.lo, self.hi = np.array(lo, float), np.array(hi, float)

        # 胶囊体沿轴线取点（每 1 cm 一个）用来算到长方体的距离；底座、转座本来就装在台面上，不查
        self.samples = []       # (胶囊序号, 参数 t)
        for k in range(n):
            if self.link[k] < 2:
                continue
            m = max(2, int(np.linalg.norm(self.b_loc[k] - self.a_loc[k]) / 0.01) + 2)
            self.samples += [(k, t) for t in np.linspace(0, 1, m)]
        self.s_cap = np.array([s[0] for s in self.samples], int)
        self.s_t = np.array([s[1] for s in self.samples], float)

        # 右侧另一台机械臂：按它显示的固定姿态算一次
        self.other_a = self.other_b = self.other_r = np.zeros((0, 3))
        sr = scene.get("second_robot") or {}
        if sr.get("show", False):
            other = _world_capsules(np.radians(sr.get("joints_deg", [0, -90, 0, -90, 0, 0])), 0, 0,
                                    second_robot_base(scene))
            self.other_a = np.array([c[1] for c in other])
            self.other_b = np.array([c[2] for c in other])
            self.other_r = np.array([c[3] for c in other])

    # ------------------------------------------------------------------
    def _capsules(self, q, tip_free: float):
        """胶囊体在基座坐标系里的起点、终点 (n,3)。tip_free：电磁铁末端这一段不参与检查（抓取、放置时它就是要接触工件）。"""
        f = _frames(q)[self.link]                               # (n,4,4)
        b_loc = self.b_loc
        if tip_free > 0 and self.tool_len > 0:
            b_loc = b_loc.copy()
            b_loc[-1, 2] = max(self.tool_end - tip_free, 0.0)
        a = np.einsum("nij,nj->ni", f[:, :3, :3], self.a_loc) + f[:, :3, 3]
        b = np.einsum("nij,nj->ni", f[:, :3, :3], b_loc) + f[:, :3, 3]
        return a, b

    def _distances(self, q, tip_free: float):
        """三组间距：自身胶囊对 (P,)、对另一台机械臂 (n,K)、对长方体 (S,M)。"""
        a, b = self._capsules(q, tip_free)
        d_self = _seg_seg_dist(a[self.pi], b[self.pi], a[self.pj], b[self.pj]) - self.r[self.pi] - self.r[self.pj]
        n, k = len(a), len(self.other_a)
        if k:
            d_other = _seg_seg_dist(np.repeat(a, k, 0), np.repeat(b, k, 0),
                                    np.tile(self.other_a, (n, 1)), np.tile(self.other_b, (n, 1))).reshape(n, k)
            d_other -= self.r[:, None] + self.other_r[None, :]
        else:
            d_other = np.zeros((n, 0))
        pts = a[self.s_cap] + (b[self.s_cap] - a[self.s_cap]) * self.s_t[:, None]
        d_box = _box_dist(pts, self.lo, self.hi) - self.r[self.s_cap][:, None] if len(self.lo) else np.zeros((len(pts), 0))
        return d_self, d_other, d_box

    def is_free(self, q, tip_free: float = 0.0) -> bool:
        """这个姿态是否安全（轨迹规划用，只要结果不要细节）。"""
        if not self.enabled:
            return True
        d_self, d_other, d_box = self._distances(q, tip_free)
        m = self.margin
        return not ((d_self < m).any() or (d_other < m).any() or (d_box < m).any())

    def clearance(self, q, tip_free: float = 0.0) -> float:
        """机械臂（含电磁铁）离周围物体（料框、桌子等长方体）最近的距离（米），抓取难度评估用。"""
        if not len(self.lo):
            return 1.0
        return float(self._distances(q, tip_free)[2].min())

    def check(self, q, tip_free: float = 0.0) -> list[Hit]:
        """检查一个姿态，返回所有碰撞（空列表 = 安全）。"""
        if not self.enabled:
            return []
        d_self, d_other, d_box = self._distances(q, tip_free)
        m, hits = self.margin, []
        for k in np.nonzero(d_self < m)[0]:
            li, lj = self.link[self.pi[k]], self.link[self.pj[k]]
            hits += [Hit(li, LINK_NAMES[lj], float(d_self[k])), Hit(lj, LINK_NAMES[li], float(d_self[k]))]
        for i, _ in zip(*np.nonzero(d_other < m)):
            hits.append(Hit(int(self.link[i]), "另一台机械臂", float(d_other[i].min())))
        for s, j in zip(*np.nonzero(d_box < m)):
            hits.append(Hit(int(self.link[self.s_cap[s]]), self.box_names[j], float(d_box[s, j])))
        return _dedup(hits)

    def path_free(self, q0, q1, step_deg: float = 2.0, tip_free: float = 0.0) -> bool:
        """关节空间直线路径（movej）是否安全，轨迹规划用。"""
        q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
        if not kin.within_limits(q1):
            return False
        n = max(1, int(np.ceil(np.degrees(np.max(np.abs(q1 - q0))) / step_deg)))
        return all(self.is_free(q0 + (q1 - q0) * k / n, tip_free) for k in range(1, n + 1))

    def check_path(self, q0, q1, step_deg: float = 1.0, tip_free: float = 0.0):
        """检查从 q0 到 q1 的关节空间直线路径（movej）。

        返回 None 表示整条路径安全；否则返回 (第一个碰撞的姿态, 碰撞列表)。
        """
        if not self.enabled:
            return None
        q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
        n = max(1, int(np.ceil(np.degrees(np.max(np.abs(q1 - q0))) / step_deg)))
        for k in range(n + 1):
            q = q0 + (q1 - q0) * k / n
            if not self.is_free(q, tip_free):
                return q, self.check(q, tip_free)
        return None


def _yaw_pose(x: float, y: float, yaw_deg: float) -> np.ndarray:
    t = np.eye(4)
    a = np.radians(yaw_deg)
    t[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    t[:2, 3] = (x, y)
    return t


def table_to_base(scene: dict) -> np.ndarray:
    """台面坐标系 → 我们机械臂基座坐标系（4x4）。

    台面坐标系：原点在台面中心（台面高度），X 沿长边向右，Y 朝里（-Y 是人站的前面），Z 朝上。
    机械臂在台面上的位置 robot_on_table_xy、朝向 robot_yaw_deg 都在台面坐标系里给：
    朝向 0 = 基座 X 轴沿台面 X；-90 = 顺时针转 90°（俯视），基座 X 轴朝台子前面。
    """
    x, y = scene.get("robot_on_table_xy", [0.0, 0.0])
    return np.linalg.inv(_yaw_pose(x, y, scene.get("robot_yaw_deg", 0)))


def second_robot_base(scene: dict) -> np.ndarray:
    """另一台机械臂的基座在我们基座坐标系里的位姿（它的位置、朝向也在台面坐标系里给）。"""
    c = scene.get("second_robot") or {}
    x, y = c.get("xy_on_table", [0.6, 0.0])
    return table_to_base(scene) @ _yaw_pose(x, y, c.get("yaw_deg", 0))


def scene_boxes(scene: dict) -> list[tuple[str, tuple]]:
    """现场的长方体：柜子、地面、料框（4 面框壁 + 底 + 支架）、放置台。返回 [(名字, (xmin,xmax,ymin,ymax,zmin,zmax))]。

    3D 显示也用这份数据，保证看到的和碰撞检测用的一致。坐标都是我们机械臂的基座坐标系，米。
    """
    lx, ly, h = scene.get("table_size", [2.3, 1.4, 0.7])
    t = table_to_base(scene)            # 台子转到基座坐标系（朝向是 90° 的倍数时仍是正放的长方体）
    corners = np.array([[sx * lx / 2, sy * ly / 2, 0, 1] for sx in (-1, 1) for sy in (-1, 1)]) @ t.T
    (x0, y0), (x1, y1) = corners[:, :2].min(0), corners[:, :2].max(0)
    boxes = [("柜子台面", (x0, x1, y0, y1, -h, 0.0)),
             ("地面", (-10, 10, -10, 10, -h - 1.0, -h))]
    bin_ = scene.get("bin") or {}
    if bin_.get("show", False):
        bx, by = bin_["center_xy"]
        sx, sy, sz = bin_["size"]
        w, top = bin_.get("wall", 0.01), bin_.get("top_z", 0.0)
        x0, x1, y0, y1, z0 = bx - sx / 2, bx + sx / 2, by - sy / 2, by + sy / 2, top - sz
        boxes += [("料框", (x0, x0 + w, y0, y1, z0, top)), ("料框", (x1 - w, x1, y0, y1, z0, top)),
                  ("料框", (x0, x1, y0, y0 + w, z0, top)), ("料框", (x0, x1, y1 - w, y1, z0, top)),
                  ("料框底", (x0, x1, y0, y1, z0, z0 + w))]
        if bin_.get("stand", True) and z0 > -h:
            boxes.append(("料框支架", (x0 + 0.02, x1 - 0.02, y0 + 0.02, y1 - 0.02, -h, z0)))
    place = scene.get("place") or {}
    if place.get("show", False):
        px, py, pz = place["xyz"]
        sx, sy = place.get("stand_size", [0.2, 0.2])
        boxes.append(("放置台", (px - sx / 2, px + sx / 2, py - sy / 2, py + sy / 2, 0.0, pz)))
    return boxes


def _dedup(hits: list[Hit]) -> list[Hit]:
    """同一节连杆撞同一个东西只留最近的那条。"""
    best: dict[tuple[int, str], Hit] = {}
    for h in hits:
        key = (h.link, h.other)
        if key not in best or h.distance < best[key].distance:
            best[key] = h
    return sorted(best.values(), key=lambda h: h.distance)


_checker: CollisionChecker | None = None


def checker() -> CollisionChecker:
    """全局检查器（按当前配置创建一次）。改了配置后调用 reset() 重新创建。"""
    global _checker
    if _checker is None:
        from app.config import cfg
        _checker = CollisionChecker(cfg.get("scene"), cfg.get("collision"))
    return _checker


def reset() -> None:
    global _checker
    _checker = None
