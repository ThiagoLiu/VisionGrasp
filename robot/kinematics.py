"""CS620 运动学：正解、逆解、位姿格式转换。

坐标约定（全项目统一）：
- 长度单位：米；角度单位：弧度
- 位姿在程序内部一律用 4x4 齐次矩阵（numpy 数组）表示
- 和机械臂交换数据时用 6 元素列表 [x, y, z, rx, ry, rz]，转换函数见本文件末尾

DH 参数来自《CS620 用户手册 Ver2.16.1》表 2-1，采用改进 DH（Craig）写法：
每一行的 a、alpha 属于上一个关节，即 T_i = RotX(alpha_{i-1}) · TransX(a_{i-1}) · RotZ(theta_i) · TransZ(d_i)
"""
from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# DH 参数表：每行 (a[m], d[m], alpha[rad])，theta 偏置都是 0
# ---------------------------------------------------------------------------
CS620_MDH = np.array([
    # a        d        alpha
    [0.0,     0.235,   0.0],
    [0.0,     0.0,     np.pi / 2],
    [-0.900,  0.0,     0.0],
    [-0.772,  0.1725,  0.0],
    [0.0,     0.128,   np.pi / 2],
    [0.0,     0.125,  -np.pi / 2],
])

# 关节限位（弧度），来自艾利特官方 ROS2 描述包 config/cs620/joint_limits.yaml：
# J3（肘关节）±180°，其余 ±360°。（同一文件里的最大速度：J1、J2 120°/s，J3 150°/s，J4~J6 210°/s）
JOINT_LIMITS = np.radians([[-360, 360], [-360, 360], [-180, 180], [-360, 360], [-360, 360], [-360, 360]])


def within_limits(q) -> bool:
    """关节角（弧度）是否都在限位内。"""
    q = np.asarray(q, dtype=float)
    return bool(np.all(q >= JOINT_LIMITS[:, 0] - 1e-9) and np.all(q <= JOINT_LIMITS[:, 1] + 1e-9))


def _link_transform(a: float, d: float, alpha: float, theta: float) -> np.ndarray:
    """单个关节的改进 DH 变换矩阵。"""
    ca, sa = np.cos(alpha), np.sin(alpha)
    ct, st = np.cos(theta), np.sin(theta)
    return np.array([
        [ct,      -st,      0.0,  a],
        [st * ca,  ct * ca, -sa, -d * sa],
        [st * sa,  ct * sa,  ca,  d * ca],
        [0.0,      0.0,      0.0, 1.0],
    ])


def fk_all(q, dh: np.ndarray = CS620_MDH) -> list[np.ndarray]:
    """正解，返回基座到每个关节坐标系的变换（共 6 个，最后一个就是法兰）。

    3D 显示用：第 i 个矩阵就是第 i 个连杆网格应该摆放的位置。
    """
    frames = []
    t = np.eye(4)
    for i in range(6):
        a, d, alpha = dh[i]
        t = t @ _link_transform(a, d, alpha, q[i])
        frames.append(t)
    return frames


def fk(q, tool: np.ndarray | None = None, dh: np.ndarray = CS620_MDH) -> np.ndarray:
    """正解：关节角 q（6 个，弧度）→ 法兰位姿；传入 tool（法兰到 TCP 的变换）则返回 TCP 位姿。"""
    t = fk_all(q, dh)[-1]
    return t @ tool if tool is not None else t


def _jacobian(q, tool, dh) -> np.ndarray:
    """几何雅可比（基座坐标系下，前 3 行是线速度、后 3 行是角速度）。"""
    frames = fk_all(q, dh)
    end = frames[-1] @ tool if tool is not None else frames[-1]
    p_end = end[:3, 3]
    j = np.zeros((6, 6))
    for i, f in enumerate(frames):
        z, p = f[:3, 2], f[:3, 3]  # 改进 DH 中，关节 i 绕自身坐标系的 z 轴转动
        j[:3, i] = np.cross(z, p_end - p)
        j[3:, i] = z
    return j


def _pose_error(target: np.ndarray, current: np.ndarray) -> np.ndarray:
    """位姿误差（6 维）：位置差 + 姿态差（旋转向量形式）。"""
    dp = target[:3, 3] - current[:3, 3]
    dr = matrix_to_rotvec(target[:3, :3] @ current[:3, :3].T)
    return np.concatenate([dp, dr])


def ik(target: np.ndarray, q_seed, tool: np.ndarray | None = None, dh: np.ndarray = CS620_MDH,
       max_iter: int = 100, tol_pos: float = 1e-5, tol_rot: float = 1e-4):
    """逆解（数值法，阻尼最小二乘）：目标位姿 → 关节角。

    参数:
        target: 目标位姿（4x4）。传了 tool 就是 TCP 位姿，否则是法兰位姿
        q_seed: 初始关节角，一般用机械臂当前关节角，这样解出来的姿态和当前最接近、不会"翻手"
    返回:
        求解成功返回 6 个关节角（numpy 数组），失败（不可达）返回 None
    """
    q = np.array(q_seed, dtype=float)
    damping = 1e-3
    for _ in range(max_iter):
        err = _pose_error(target, fk(q, tool, dh))
        if np.linalg.norm(err[:3]) < tol_pos and np.linalg.norm(err[3:]) < tol_rot:
            if within_limits(q):
                return q
            return None
        j = _jacobian(q, tool, dh)
        # 阻尼最小二乘：dq = J^T (J J^T + λ²I)^-1 e，接近奇异点时也不会发散
        dq = j.T @ np.linalg.solve(j @ j.T + damping ** 2 * np.eye(6), err)
        q += dq
    return None


def manipulability(q, dh: np.ndarray = CS620_MDH) -> float:
    """可操作度（越接近 0 越靠近奇异点），选件时用来排除奇异姿态。"""
    j = _jacobian(q, None, dh)
    return float(np.sqrt(max(np.linalg.det(j @ j.T), 0.0)))


# ---------------------------------------------------------------------------
# 位姿格式转换
# ---------------------------------------------------------------------------
def rotvec_to_matrix(rv) -> np.ndarray:
    """旋转向量 → 3x3 旋转矩阵（罗德里格斯公式）。"""
    rv = np.asarray(rv, dtype=float)
    angle = np.linalg.norm(rv)
    if angle < 1e-12:
        return np.eye(3)
    k = rv / angle
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * kx + (1 - np.cos(angle)) * kx @ kx


def matrix_to_rotvec(r: np.ndarray) -> np.ndarray:
    """3x3 旋转矩阵 → 旋转向量。"""
    cos_a = np.clip((np.trace(r) - 1) / 2, -1.0, 1.0)
    angle = np.arccos(cos_a)
    if angle < 1e-9:
        return np.zeros(3)
    if np.pi - angle < 1e-6:
        # 转角接近 180°，用对角线元素求转轴
        axis = np.sqrt(np.maximum((np.diag(r) + 1) / 2, 0))
        i = int(np.argmax(axis))
        axis[(i + 1) % 3] = np.copysign(axis[(i + 1) % 3], r[i, (i + 1) % 3])
        axis[(i + 2) % 3] = np.copysign(axis[(i + 2) % 3], r[i, (i + 2) % 3])
        return axis / np.linalg.norm(axis) * angle
    axis = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]]) / (2 * np.sin(angle))
    return axis * angle


def rpy_to_matrix(rpy) -> np.ndarray:
    """RPY 角 [rx, ry, rz] → 旋转矩阵，按 R = Rz(rz)·Ry(ry)·Rx(rx)（绕固定轴 X、Y、Z 依次旋转）。"""
    rx, ry, rz = rpy
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
    return np.array([
        [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
        [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
        [-sy,     cy * sx,                cy * cx],
    ])


def matrix_to_rpy(r: np.ndarray) -> np.ndarray:
    """旋转矩阵 → RPY 角 [rx, ry, rz]，和 rpy_to_matrix 互逆。"""
    sy = -r[2, 0]
    if abs(sy) > 1 - 1e-9:  # 万向锁：ry = ±90°
        ry = np.copysign(np.pi / 2, sy)
        rx = 0.0
        rz = np.arctan2(-r[0, 1], r[1, 1])
    else:
        ry = np.arcsin(sy)
        rx = np.arctan2(r[2, 1], r[2, 2])
        rz = np.arctan2(r[1, 0], r[0, 0])
    return np.array([rx, ry, rz])


# 机械臂位姿 6 元素列表中姿态部分的格式。艾利特脚本手册写的是 [x, y, z, Rx, Ry, Rz]，
# 示教器显示为 RPY；联调时用 tools/test_robot.py 读一次位姿核对，如果不对改成 "rotvec"
ROBOT_ROT_FORMAT = "rpy"


def pose6_to_matrix(p, fmt: str = ROBOT_ROT_FORMAT) -> np.ndarray:
    """机械臂的 6 元素位姿 [x, y, z, rx, ry, rz] → 4x4 矩阵。"""
    t = np.eye(4)
    t[:3, 3] = p[:3]
    t[:3, :3] = rpy_to_matrix(p[3:6]) if fmt == "rpy" else rotvec_to_matrix(p[3:6])
    return t


def matrix_to_pose6(t: np.ndarray, fmt: str = ROBOT_ROT_FORMAT) -> list[float]:
    """4x4 矩阵 → 机械臂的 6 元素位姿 [x, y, z, rx, ry, rz]。"""
    rot = matrix_to_rpy(t[:3, :3]) if fmt == "rpy" else matrix_to_rotvec(t[:3, :3])
    return [float(v) for v in (*t[:3, 3], *rot)]


def model_error(q, tcp6) -> tuple[float, float]:
    """核对运动学模型：我们按关节角算出的法兰位姿，和控制器报的 TCP 位姿差多少。

    返回 (位置差 mm, 姿态差 °)。示教器上工具坐标（TCP）设为 0 时，两者应几乎相同（< 1 mm、< 0.1°）；
    差得多说明 DH 参数、零位或位姿格式不对，3D 显示和抓取计算都会偏。
    """
    a = fk(q)
    b = pose6_to_matrix(tcp6)
    pos = float(np.linalg.norm(a[:3, 3] - b[:3, 3])) * 1000
    c = (np.trace(a[:3, :3].T @ b[:3, :3]) - 1) / 2
    return pos, float(np.degrees(np.arccos(np.clip(c, -1, 1))))
