"""离线工具：用艾利特官方碰撞网格校准碰撞检测用的胶囊体（robot/collision.py 的 LINK_CAPSULES）。

只在开发时运行一次，把打印出来的 LINK_CAPSULES 粘贴到 robot/collision.py：

    python tools/fit_capsules.py ref/elite/Elite_Robots_CS_ROS2_Description-humble

官方描述包 meshes/cs620/collision/*.stl 是给碰撞检测用的简化网格，坐标系和外观网格相同（就在各关节坐标系下）。
做法：
- 每节连杆按区域分成 1~3 块（大臂、小臂分成：关节外壳 / 臂管 / 另一端关节外壳），每块拟合一个胶囊体；
  再迭代调整分块（每个点归到离它最近的胶囊体），取总体积最小的结果
- 胶囊轴线方向在连杆坐标系 X / Y / Z 里选体积最小的那个
- 半径 = 点到轴线的最大距离（截面最小包围圆），端点取刚好能包住所有点的位置，再加 1 mm 余量
- 最后核对：网格所有顶点都在胶囊体内
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pyvista as pv

NAMES = ["base", "shoulder", "upperarm", "forearm", "wrist1", "wrist2", "wrist3"]
PAD = 0.001     # 半径额外余量 1 mm

# 每节连杆怎么初始分块：按坐标给每个顶点一个块号（0、1、2…），每块拟合一个胶囊体，之后再迭代调整分块
PARTS = {
    0: lambda p: np.zeros(len(p), int),                         # 底座
    1: lambda p: (p[:, 1] < -0.06).astype(int),                 # 转座：J1 外壳 / J2 电机侧
    2: lambda p: np.digitize(p[:, 0], [-0.82, -0.095]),         # 大臂：肘部外壳 / 臂管 / 肩部外壳
    3: lambda p: np.digitize(p[:, 0], [-0.70, -0.06]),          # 小臂：腕部外壳 / 臂管 / 肘部外壳
    4: lambda p: (p[:, 1] < 0).astype(int),                     # 腕部 1
    5: lambda p: (p[:, 1] > 0).astype(int),                     # 腕部 2
    6: lambda p: np.zeros(len(p), int),                         # 法兰
}
ITERS = 30


def enclosing_circle(xy: np.ndarray, iters: int = 2000) -> tuple[np.ndarray, float]:
    """二维点的最小包围圆（Badoiu-Clarkson 迭代，误差很小，够用）。"""
    c = (xy.min(0) + xy.max(0)) / 2
    for k in range(1, iters + 1):
        far = xy[np.argmax(np.linalg.norm(xy - c, axis=1))]
        c = c + (far - c) / (k + 1)
    return c, float(np.linalg.norm(xy - c, axis=1).max())


def fit_capsule(p: np.ndarray):
    """给一组点拟合胶囊体，轴线在 X / Y / Z 里选体积最小的。返回 (起点, 终点, 半径)。"""
    best = None
    for ax in range(3):
        perp = [i for i in range(3) if i != ax]
        c, r = enclosing_circle(p[:, perp])
        r += PAD
        rho = np.linalg.norm(p[:, perp] - c, axis=1)
        half = np.sqrt(np.maximum(r * r - rho * rho, 0))
        s0 = float((p[:, ax] + half).min())     # 起点不能超过这里，否则这一端有点漏出
        s1 = float((p[:, ax] - half).max())
        if s0 > s1:                             # 很短：退化成球
            s0 = s1 = (s0 + s1) / 2
        vol = np.pi * r * r * (s1 - s0) + 4 / 3 * np.pi * r ** 3
        if best is None or vol < best[0]:
            a, b = np.zeros(3), np.zeros(3)
            a[perp], b[perp] = c, c
            a[ax], b[ax] = s0, s1
            best = (vol, a, b, r)
    return best[1], best[2], best[3]


def seg_dist(p, a, b):
    d = b - a
    t = np.clip(((p - a) @ d) / max(d @ d, 1e-12), 0, 1)
    return np.linalg.norm(p - (a + t[:, None] * d), axis=1)


def capsule_volume(caps) -> float:
    return sum(np.pi * r * r * np.linalg.norm(b - a) + 4 / 3 * np.pi * r ** 3 for a, b, r in caps)


def fit_link(p: np.ndarray, labels: np.ndarray):
    """一节连杆拟合几个胶囊体：每块拟合一个，再把每个点分给"离表面最近"的胶囊体，重复几十次，取总体积最小的。"""
    k = int(labels.max()) + 1
    best = None
    for _ in range(ITERS):
        caps = [fit_capsule(p[labels == j]) for j in range(k) if (labels == j).sum() > 3]
        vol = capsule_volume(caps)
        if best is None or vol < best[0]:
            best = (vol, caps)
        labels = np.argmin([seg_dist(p, a, b) - r for a, b, r in caps], axis=0)
    return best[1]


def main() -> None:
    pkg = Path(sys.argv[1] if len(sys.argv) > 1 else "ref/elite/Elite_Robots_CS_ROS2_Description-humble")
    folder = pkg / "meshes" / "cs620" / "collision"
    lines = []
    for i, name in enumerate(NAMES):
        p = np.asarray(pv.read(str(folder / f"{name}.stl")).points, dtype=float)
        caps = fit_link(p, PARTS[i](p))
        for a, b, r in caps:
            lines.append(f"    ({i}, ({a[0]:.4f}, {a[1]:.4f}, {a[2]:.4f}), ({b[0]:.4f}, {b[1]:.4f}, {b[2]:.4f}), {r:.4f}),")
        gap = np.min([seg_dist(p, a, b) - r for a, b, r in caps], axis=0)
        print(f"link{i} {name:9s} 顶点 {len(p):5d}  胶囊 {len(caps)} 个  半径 "
              f"{', '.join(f'{r * 1000:.0f}' for *_, r in caps)} mm  最大漏出 {max(gap.max(), 0) * 1000:.2f} mm")
    print("\nLINK_CAPSULES = [")
    print("\n".join(lines))
    print("]")


if __name__ == "__main__":
    main()
