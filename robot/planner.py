"""轨迹规划：已知抓取点，规划机械臂从当前位置 → 料框里抓取 → 放置位的整条轨迹，避开障碍物。

输入是 6D 抓取位姿（4x4）：原点 = 工件表面抓取点，Z 轴 = 表面法向（朝外），X、Y 随工件。放置位也是 6D：
放好时这个抓取坐标系应在的位姿。工件被电磁铁吸住后刚性跟着走，所以放下时工件正好到位。

一次抓放拆成 8 段，每段用合适的方法：
    1 去料框上方    当前位置 → 料框上方过渡点（固定点）    关节运动；直连会撞就用 RRT-Connect 绕障
    2 进料框        过渡点 → 预抓取点（抓取点沿法向退出）  同上
    3 下降抓取      预抓取点 → 抓取点                      沿电磁铁轴线直线运动，到点后吸合
    4 提起          抓取点 → 预抓取点                      直线原路退出
    5 出料框        预抓取点 → 过渡点                      关节运动
    6 去放置位      过渡点 → 放置点上方                    关节运动 / RRT-Connect
    7 下降放置      放置点上方 → 放置点                    直线运动，到点后释放
    8 离开          放置点 → 放置点上方                    直线运动

- 结果是一串关节角路点（Waypoint），每个点、以及相邻两点之间（每 2°）都做过碰撞检查（robot/collision.py）
- 直线段每 5 mm 求一次逆解并检查碰撞，每 30 mm 留一个路点
- 电磁铁绕自身轴线转多少度都能吸，这个转角 psi 自动挑（J6 转得最少）；放置时用同一个 psi，工件才能对准
- RRT-Connect：从起点、终点各长一棵随机树，直到两棵树接上；之后"捷径简化"去掉多余的弯。随机种子固定，
  同样的输入总得到同样的轨迹
- 执行：逐点模式每个点停一下（调试）；连续模式一次下发整段脚本，关节路点带交融半径，直线段用 movel（生产）
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from robot import kinematics as kin
from robot.collision import CollisionChecker

HOME_DEG = [0, -90, 90, -90, -90, 0]
DOWN = np.array([0.0, 0.0, -1.0])
FLIP = np.diag([1.0, -1.0, -1.0, 1.0])     # 绕 X 轴转 180°：抓取坐标系（Z 朝外）→ 电磁铁末端坐标系（Z 指向工件）


class PlanError(Exception):
    """规划失败（目标到不了、或者找不到不碰撞的路径），消息直接给操作员看。"""


@dataclass
class Waypoint:
    q: np.ndarray               # 关节角（弧度）
    seg: str                    # 所属的段，例如 "下降抓取"
    linear: bool = False        # True：从上一个点直线运动到这里（movel）
    action: str = ""            # 到达后执行："吸合" / "释放"
    manual: bool = False        # 操作员手动调整过


@dataclass
class Plan:
    q_start: np.ndarray
    points: list[Waypoint] = field(default_factory=list)
    info: list[str] = field(default_factory=list)       # 规划过程说明（哪段用了 RRT、用时等）
    seconds: float = 0.0

    def tip_positions(self, tool_len: float) -> np.ndarray:
        """每个路点电磁铁末端（吸合面中心）的位置 (N,3)，界面画轨迹用。"""
        t = _tool(tool_len)
        return np.array([(kin.fk(w.q) @ t)[:3, 3] for w in self.points])


def _tool(length: float) -> np.ndarray:
    t = np.eye(4)
    t[2, 3] = length
    return t


def tool_frame(p, z_axis, yaw: float) -> np.ndarray:
    """电磁铁末端的目标位姿：位置 p，电磁铁轴线（伸出方向）z_axis，绕轴线转 yaw（弧度）。"""
    z = np.asarray(z_axis, float)
    z = z / np.linalg.norm(z)
    ref = np.array([1.0, 0, 0]) if abs(z[0]) < 0.9 else np.array([0, 1.0, 0])
    x = ref - z * (ref @ z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    c, s = np.cos(yaw), np.sin(yaw)
    x, y = c * x + s * y, -s * x + c * y
    t = np.eye(4)
    t[:3, :3] = np.column_stack([x, y, z])
    t[:3, 3] = p
    return t


class Planner:
    def __init__(self, checker: CollisionChecker, scene: dict, pcfg: dict | None = None):
        self.chk = checker
        self.scene = scene or {}
        c = pcfg or {}
        self.approach = c.get("approach_mm", 120) / 1000
        self.above_bin = c.get("above_bin_mm", 150) / 1000
        self.place_approach = c.get("place_approach_mm", 120) / 1000
        self.line_check = c.get("line_check_mm", 5) / 1000
        self.line_point = c.get("line_point_mm", 30) / 1000
        self.tip_free = c.get("tip_free_mm", 40) / 1000
        self.rrt_step = np.radians(c.get("rrt_step_deg", 10))
        self.rrt_iter = int(c.get("rrt_max_iter", 3000))
        self.point_max = np.radians(c.get("point_max_deg", 15))
        self.seed = int(c.get("seed", 1))
        self.tool = _tool(checker.tool_len)
        self.home = np.radians(HOME_DEG)
        self._cache = {}

    # ================================================================== 对外
    def plan_pick(self, q_start, grasp: np.ndarray) -> Plan:
        """规划一次完整的抓取 + 放置。失败抛 PlanError。

        grasp：抓取位姿（4x4，基座坐标系）。原点 = 工件表面上的抓取点，Z 轴 = 表面法向（朝外），
        X、Y 轴随工件转动（以后由视觉识别的工件位姿 × 工件模型上的抓取点得到）。
        放置位姿 place_pose()：放好时这个抓取坐标系应该在的位姿，工件跟着电磁铁刚性移动，所以放下时正好到位。
        """
        t0 = time.perf_counter()
        q_start = np.asarray(q_start, float)
        grasp = np.asarray(grasp, float)
        plan = Plan(q_start=q_start)
        if not self.chk.is_free(q_start):
            raise PlanError("机械臂当前姿态已经和周围物体太近（碰撞检查不通过），先手动移到安全位置")
        rng = np.random.default_rng(self.seed)

        q_above = self.above_bin_q()
        q_pre, down, psi = self._grasp_qs(grasp, q_above)
        q_pl_above, pl_down = self._place_qs(psi, down[-1][5])
        plan.info.append(f"电磁铁绕自身轴线转角 {np.degrees(psi):.0f}°（J6 尽量少转），放置时工件按放置位姿对准")

        self._add(plan, "去料框上方", self._connect(q_start, q_above, rng, plan, "去料框上方"))
        self._add(plan, "进料框", self._connect(q_above, q_pre, rng, plan, "进料框"))
        self._add(plan, "下降抓取", down, linear=True, action="吸合")
        self._add(plan, "提起", [*down[-2::-1], q_pre], linear=True)
        self._add(plan, "出料框", self._connect(q_pre, q_above, rng, plan, "出料框"))
        self._add(plan, "去放置位", self._connect(q_above, q_pl_above, rng, plan, "去放置位"))
        self._add(plan, "下降放置", pl_down, linear=True, action="释放")
        self._add(plan, "离开", [*pl_down[-2::-1], q_pl_above], linear=True)
        plan.seconds = time.perf_counter() - t0
        plan.info.insert(0, f"规划完成：{len(plan.points)} 个路点，用时 {plan.seconds:.2f} s")
        return plan

    def rehearse(self, q_start, poses) -> tuple:
        """预演一个工件：按顺序试它的抓取点，返回 (plan, 第几个抓取点, 料框里离周围最近距离 m)；
        都规划不通返回 (None, -1, 原因)。料框里 = 进料框、下降、提起、出料框这几段（下降、提起时电磁铁末端本来就贴着工件，不算）。"""
        err = ""
        for k, pose in enumerate(poses):
            try:
                plan = self.plan_pick(q_start, pose)
            except PlanError as e:
                err = str(e)
                continue
            near = [self.chk.clearance(w.q, self.tip_free if w.linear else 0.0) for w in plan.points
                    if w.seg in ("进料框", "下降抓取", "提起", "出料框")]
            return plan, k, min(near, default=1.0)
        return None, -1, err or "没有抓取点"

    # ================================================================== 手动调整路点
    def editable(self, plan: Plan, i: int) -> str:
        """第 i 个路点能不能手动调整：能返回空字符串，不能返回原因。

        直线段（下降抓取、提起、下降放置、离开）的点由抓取 / 放置位姿决定；直线段的起点（预抓取点、
        放置点上方）也不能动，否则直线下降就对不准了。其余关节运动的点（绕障、过渡）都可以调。
        """
        pts = plan.points
        if pts[i].linear:
            return "直线段的点由抓取 / 放置位姿决定，不能单独调整"
        if i + 1 < len(pts) and pts[i + 1].linear:
            return "这是直线下降的起点（预抓取点 / 放置点上方），调整它直线段就对不准了"
        return ""

    def _check_edge(self, qa, qb, what: str) -> None:
        r = self.chk.check_path(qa, qb, step_deg=2.0)
        if r is not None:
            hits = "；".join(h.text() for h in r[1][:2])
            raise PlanError(f"{what}会碰撞：{hits}")

    def move_waypoint(self, plan: Plan, i: int, tip_xyz) -> np.ndarray:
        """把第 i 个路点的电磁铁末端移到 tip_xyz（米，基座坐标系），姿态不变。

        检查：能到达、这个姿态不碰撞、和前后两个路点之间的关节运动不碰撞。通过就改 plan 并返回新关节角，
        否则抛 PlanError（plan 不变）。
        """
        why = self.editable(plan, i)
        if why:
            raise PlanError(why)
        w = plan.points[i]
        t = kin.fk(w.q) @ self.tool
        t[:3, 3] = tip_xyz
        q = kin.ik(t, w.q, tool=self.tool)
        if q is None:
            raise PlanError("这个位置机械臂够不到（或超出关节限位）")
        hits = self.chk.check(q)
        if hits:
            raise PlanError("这个位置会碰撞：" + "；".join(h.text() for h in hits[:2]))
        prev = plan.points[i - 1].q if i > 0 else plan.q_start
        self._check_edge(prev, q, "从上一个路点过来")
        if i + 1 < len(plan.points):
            self._check_edge(q, plan.points[i + 1].q, "到下一个路点")
        w.q, w.manual = q, True
        return q

    def delete_waypoint(self, plan: Plan, i: int) -> None:
        """删掉第 i 个路点：前后两个路点直接连起来不碰撞才删，否则抛 PlanError。"""
        why = self.editable(plan, i)
        if why:
            raise PlanError(why)
        if plan.points[i].action:
            raise PlanError("这个路点要执行吸合 / 释放，不能删")
        prev = plan.points[i - 1].q if i > 0 else plan.q_start
        if i + 1 < len(plan.points):
            self._check_edge(prev, plan.points[i + 1].q, "删掉后前后两个路点直接连起来")
        del plan.points[i]

    def place_pose(self) -> np.ndarray:
        """放置位姿（4x4）：放好时抓取坐标系的位姿。config 的 scene.place：xyz + rpy_deg（默认 Z 朝上）。"""
        c = self.scene["place"]
        t = kin.pose6_to_matrix([*c["xyz"], *np.radians(c.get("rpy_deg", [0, 0, 0]))], "rpy")
        return t

    def above_bin_q(self) -> np.ndarray:
        """料框上方过渡点（固定点）：电磁铁朝下，末端在料框中心上方。"""
        if "above" not in self._cache:
            b = self.scene["bin"]
            p = [*b["center_xy"], b.get("top_z", 0.0) + self.above_bin]
            self._cache["above"] = self._solve(tool_frame(p, DOWN, 0.0), "料框上方过渡点")
        return self._cache["above"]

    # ================================================================== 目标点
    def _solve(self, t_tip: np.ndarray, name: str) -> np.ndarray:
        """电磁铁末端到 t_tip 的关节角：多试几个初值，取不碰撞、离原点姿态最近的解（J6 另行调整）。"""
        best = None
        for j1 in np.radians(np.arange(-180, 180, 30)):
            seed = self.home.copy()
            seed[0] = j1
            for q0 in self._seeds(seed):
                q = kin.ik(t_tip, q0, tool=self.tool)
                if q is None or not self.chk.is_free(q):
                    continue
                d = np.linalg.norm((q - self.home)[:5])
                if best is None or d < best[0]:
                    best = (d, q)
        if best is None:
            raise PlanError(f"{name}到不了或会碰撞，检查料框 / 放置位的位置")
        return best[1]

    def _line(self, q_from, t_from: np.ndarray, t_to: np.ndarray, tip_free: float):
        """末端从 t_from 直线运动到 t_to（姿态不变）：每 line_check 求一次逆解并检查碰撞。

        返回路点关节角列表（不含起点，每 line_point 一个，最后一个是终点），失败返回 None。
        """
        dist = np.linalg.norm(t_to[:3, 3] - t_from[:3, 3])
        n = max(1, int(np.ceil(dist / self.line_check)))
        keep = max(1, int(round(self.line_point / self.line_check)))
        q, out = np.asarray(q_from, float), []
        for k in range(1, n + 1):
            t = t_from.copy()
            t[:3, 3] = t_from[:3, 3] + (t_to[:3, 3] - t_from[:3, 3]) * k / n
            qn = kin.ik(t, q, tool=self.tool)
            if qn is None or np.max(np.abs(qn - q)) > np.radians(5) or not self.chk.is_free(qn, tip_free):
                return None
            q = qn
            if k % keep == 0 or k == n:
                out.append(q)
        return out

    def _seeds(self, q_ref):
        """逆解初值：参考姿态本身，加上手腕换几种构型（J4 转 ±90°/180°、J5 翻面），得到手腕朝不同方向伸出的解。"""
        out = []
        for d4 in np.radians([0, 90, -90, 180]):
            for flip in (False, True):
                q = np.array(q_ref, float)
                q[3] += d4
                if flip:
                    q[4] = -q[4]
                out.append(q)
        return out

    @staticmethod
    def _wrap6(q, target6: float):
        """J6 加减 360° 取离 target6 最近、又不超限的值（转 360° 姿态不变）。"""
        q = np.array(q, float)
        lo, hi = kin.JOINT_LIMITS[5]
        opts = [q[5] + k * 2 * np.pi for k in range(-2, 3)]
        opts = [v for v in opts if lo <= v <= hi]
        q[5] = min(opts, key=lambda v: abs(v - target6))
        return q

    def _grasp_qs(self, grasp, q_above):
        """预抓取点的关节角、下降直线段、电磁铁绕轴线的转角 psi。

        电磁铁末端坐标系 = 抓取坐标系绕 X 轴翻转 180°（Z 轴指向工件），再绕 Z 轴转 psi。
        电磁铁是圆的，psi 取多少都能吸；而 psi 只是 J6 在转（电磁铁轴线就是 J6 轴线），所以先按 psi = 0 求逆解
        挑手腕构型，再把 J6 转到和过渡点一样（转得最少），由此得到 psi。放置时用同一个 psi，工件才能对准。
        """
        t_grasp = grasp @ FLIP
        t_pre = t_grasp.copy()
        t_pre[:3, 3] = grasp[:3, 3] + grasp[:3, 2] * self.approach
        cands = []
        for seed in self._seeds(q_above):
            q_pre = kin.ik(t_pre, seed, tool=self.tool)
            if q_pre is None:
                continue
            q_pre = self._wrap6(q_pre, q_pre[5])
            psi0 = q_pre[5]
            q_pre[5] = q_above[5]
            if not kin.within_limits(q_pre) or not self.chk.is_free(q_pre):
                continue
            if any(np.allclose(q_pre, c[1], atol=1e-3) for c in cands):
                continue
            cands.append((np.linalg.norm(q_pre - q_above), q_pre, q_above[5] - psi0))
        cands.sort(key=lambda c: c[0])
        for _, q_pre, psi in cands:
            t_from = kin.fk(q_pre) @ self.tool
            t_to = t_from.copy()
            t_to[:3, 3] = grasp[:3, 3]
            down = self._line(q_pre, t_from, t_to, self.tip_free)
            if down is not None:
                return q_pre, down, float(np.arctan2(np.sin(psi), np.cos(psi)))
        if not cands:
            raise PlanError("预抓取点（抓取点沿法向退出）到不了或会碰撞：抓取点可能太靠近框壁，或倾斜太大")
        raise PlanError("从预抓取点直线下降到抓取点的过程中会碰撞（框壁或机械臂自身），换一个抓取点")

    def _place_qs(self, psi: float, q6_grasp: float):
        """放置点上方的关节角和下降直线段。

        电磁铁末端在放置时 = 放置位姿 @ 翻转 @ 绕 Z 转 psi（和抓取时同一个 psi，工件刚性跟着走）。
        J1~J5 和 psi 无关，先按 psi = 0 算好缓存；psi 只加到 J6 上。
        放置位 yaw_free（工件对放置轴旋转对称）时，psi 可以任意，J6 就保持和抓取时一样。
        """
        if "place" not in self._cache:
            gp = self.place_pose()
            t_place = gp @ FLIP
            t_above = t_place.copy()
            t_above[:3, 3] = gp[:3, 3] + gp[:3, 2] * self.place_approach
            q_above = self._solve(t_above, "放置点上方")
            q_above = self._wrap6(q_above, 0.0)
            # _solve 取的解 J6 不一定正好对应 psi = 0：按实际姿态算出它对应的 psi，后面统一减掉
            t_real = kin.fk(q_above) @ self.tool
            r = t_above[:3, :3].T @ t_real[:3, :3]
            psi_real = float(np.arctan2(r[1, 0], r[0, 0]))
            t_from, t_to = t_real, t_real.copy()
            t_to[:3, 3] = gp[:3, 3]
            down = self._line(q_above, t_from, t_to, self.tip_free)
            if down is None:
                raise PlanError("放置点直线下降的过程中会碰撞，检查放置位的位置")
            self._cache["place"] = (q_above, down, psi_real)
        q_above, down, psi_real = self._cache["place"]
        yaw_free = bool(self.scene["place"].get("yaw_free", False))
        d6 = 0.0 if yaw_free else psi - psi_real
        qs = [np.array(q, float) for q in (q_above, *down)]
        for q in qs:
            q[5] += d6
        # yaw_free：J6 直接等于抓取时的值；否则整段加减 360°（姿态不变），让 J6 离抓取时最近
        if yaw_free:
            shift = q6_grasp - qs[-1][5]
        else:
            shift = round((q6_grasp - qs[-1][5]) / (2 * np.pi)) * 2 * np.pi
        lo, hi = kin.JOINT_LIMITS[5]
        for q in qs:
            q[5] += shift
        if not all(lo <= q[5] <= hi for q in qs):
            raise PlanError("放置时 J6 超出限位，换一个抓取点")
        return qs[0], qs[1:]

    # ================================================================== 关节空间路径
    def _connect(self, qa, qb, rng, plan: Plan, name: str) -> list[np.ndarray]:
        """qa → qb 的关节空间路径（不含 qa）。直连不碰撞就直连，否则 RRT-Connect。"""
        qa, qb = np.asarray(qa, float), np.asarray(qb, float)
        if self.chk.path_free(qa, qb):
            path = [qa, qb]
        else:
            t0 = time.perf_counter()
            path = self._rrt_connect(qa, qb, rng)
            if path is None:
                raise PlanError(f"“{name}”这段找不到不碰撞的路径（RRT-Connect 试了 {self.rrt_iter} 次）")
            n_raw = len(path)
            path = self._shortcut(path, rng)
            plan.info.append(f"“{name}”直连会碰撞，用 RRT-Connect 绕障：{n_raw} 个节点 → 简化后 "
                             f"{len(path)} 个，用时 {time.perf_counter() - t0:.2f} s")
        return self._densify(path)[1:]

    def _edge_free(self, qa, qb) -> bool:
        return self.chk.path_free(qa, qb, step_deg=2.0)

    def _rrt_connect(self, qa, qb, rng):
        """RRT-Connect：两棵树轮流向随机点长一步，另一棵树再尽量往新节点连，接上就得到路径。"""
        lo = np.maximum(kin.JOINT_LIMITS[:, 0], np.minimum(qa, qb) - np.pi)
        hi = np.minimum(kin.JOINT_LIMITS[:, 1], np.maximum(qa, qb) + np.pi)
        trees = [([qa], [-1]), ([qb], [-1])]        # (节点, 父节点序号)

        def extend(tree, target):
            nodes, parents = tree
            arr = np.array(nodes)
            k = int(np.argmin(np.linalg.norm(arr - target, axis=1)))
            d = target - nodes[k]
            m = np.max(np.abs(d))
            q = target if m <= self.rrt_step else nodes[k] + d * (self.rrt_step / m)
            if not self._edge_free(nodes[k], q):
                return None, False
            nodes.append(q)
            parents.append(k)
            return len(nodes) - 1, m <= self.rrt_step

        def branch(tree, k):
            nodes, parents = tree
            out = []
            while k != -1:
                out.append(nodes[k])
                k = parents[k]
            return out          # 从 k 到根

        for it in range(self.rrt_iter):
            a, b = trees[it % 2], trees[(it + 1) % 2]
            ka, _ = extend(a, rng.uniform(lo, hi))
            if ka is None:
                continue
            target = a[0][ka]
            while True:         # 另一棵树一直往新节点连，直到连上或被挡住
                kb, reached = extend(b, target)
                if kb is None:
                    break
                if reached:
                    pa, pb = branch(a, ka)[::-1], branch(b, kb)
                    path = pa + pb[1:]
                    return path if it % 2 == 0 else path[::-1]
        return None

    def _shortcut(self, path, rng, iters: int = 150):
        """捷径简化：随机挑两个点，中间能直连就删掉中间的点。"""
        path = list(path)
        for _ in range(iters):
            if len(path) <= 2:
                break
            i, j = sorted(rng.choice(len(path), 2, replace=False))
            if j - i > 1 and self._edge_free(path[i], path[j]):
                path = path[:i + 1] + path[j:]
        return path

    def _densify(self, path):
        """相邻路点相差超过 point_max 就在中间插点（界面上看得清，逐点运动步子不会太大）。"""
        out = [path[0]]
        for a, b in zip(path[:-1], path[1:]):
            n = max(1, int(np.ceil(np.max(np.abs(b - a)) / self.point_max)))
            out += [a + (b - a) * k / n for k in range(1, n + 1)]
        return out

    @staticmethod
    def _add(plan: Plan, seg: str, qs, linear: bool = False, action: str = "") -> None:
        for i, q in enumerate(qs):
            last = i == len(qs) - 1
            plan.points.append(Waypoint(np.asarray(q, float), seg, linear, action if last else ""))


# ====================================================================== 执行
def magnet_line(on: bool, rcfg: dict) -> str:
    func = "set_tool_digital" if rcfg.get("magnet_on_tool", True) else "set_standard_digital_out"
    return f"{func}({rcfg.get('magnet_do', 0)}, {on})"


def to_program(plan: Plan, rcfg: dict, speed: float, acc: float, line_speed: float, blend: float) -> list[str]:
    """连续模式的脚本：关节路点用 movej（带交融半径，路过不停），直线段用一条 movel 到段终点，吸合 / 释放时停下。"""
    from robot.elite.script import fmt_list
    pts, lines = plan.points, []
    i = 0
    while i < len(pts):
        w = pts[i]
        if w.linear:
            j = i
            while j + 1 < len(pts) and pts[j + 1].linear and pts[j + 1].seg == w.seg and not pts[j].action:
                j += 1
            end = pts[j]
            lines.append(f"movel({fmt_list(kin.matrix_to_pose6(kin.fk(end.q)))}, a={acc / 2:.3f}, v={line_speed:.3f})")
            w, i = end, j + 1
        else:
            nxt = pts[i + 1] if i + 1 < len(pts) else None
            r = blend if (nxt is not None and not nxt.linear and not w.action) else 0.0
            lines.append(f"movej({fmt_list(w.q)}, a={acc:.3f}, v={speed:.3f}, r={r:.3f})")
            i += 1
        if w.action:
            lines += [magnet_line(w.action == "吸合", rcfg), "sleep(0.3)"]
    return lines


_planner: Planner | None = None


def planner() -> Planner:
    """全局规划器（按当前配置创建一次）。"""
    global _planner
    if _planner is None:
        from app.config import cfg
        from robot import collision
        _planner = Planner(collision.checker(), cfg.get("scene"), cfg.get("planning"))
    return _planner
