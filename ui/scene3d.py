"""3D 场景：机械臂实时姿态 + 点云 + 料箱等（基于 PyVista / VTK，嵌入 Qt 界面）。

性能要点（方案第 8、10 节）：
- 网格只在创建时加载一次；刷新机械臂姿态时只改每个连杆 actor 的位姿矩阵（user_matrix），不重建网格
- 这个模块导入较慢（VTK 约 1~2 秒），主窗口显示出来之后再导入，见 ui/pages/monitor.py

连杆网格文件 resources/robot/link0.stl ~ link6.stl 由 tools/step_to_links.py 从官方 STEP 生成，
每个网格已经转换到对应关节坐标系下（单位米）。文件不存在时用圆柱体简化模型代替。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor

from app.config import RESOURCE_DIR
from robot import kinematics as kin

ROBOT_DIR = RESOURCE_DIR / "robot"
LINK_COLORS = ["#5a6270", "#d9dde3", "#d9dde3", "#d9dde3", "#d9dde3", "#d9dde3", "#3a3f47"]
ALARM_COLOR = "#e5484d"
MAGNET_ON_COLOR = "#f5a524"


def _fallback_link(i: int) -> pv.PolyData:
    """简化连杆：一段从本关节原点指向下一关节原点的圆柱 + 关节处的短圆柱（本关节坐标系下）。"""
    parts = [pv.Cylinder(center=(0, 0, 0), direction=(0, 0, 1), radius=0.06, height=0.12)]
    if i < 6:
        if i == 0:
            nxt = np.array([0, 0, kin.CS620_MDH[0][1]])  # 基座：向上到关节 1
            start = np.zeros(3)
        else:
            a, d, alpha = kin.CS620_MDH[i] if i < 6 else (0, 0, 0)
            nxt = (kin._link_transform(a, d, alpha, 0.0) @ np.array([0, 0, 0, 1.0]))[:3]
            start = np.zeros(3)
        length = np.linalg.norm(nxt - start)
        if length > 1e-3:
            parts.append(pv.Cylinder(center=(start + nxt) / 2, direction=nxt - start, radius=0.045, height=length))
    else:
        parts.append(pv.Cylinder(center=(0, 0, 0.02), direction=(0, 0, 1), radius=0.04, height=0.04))
    return pv.merge(parts)


def load_link_meshes() -> tuple[list[pv.PolyData], bool]:
    """读取 7 个连杆网格（0 = 基座，1~6 = 关节 1~6 带动的部分）。返回 (网格列表, 是否官方模型)。"""
    files = [ROBOT_DIR / f"link{i}.stl" for i in range(7)]
    if all(f.exists() for f in files):
        return [pv.read(str(f)) for f in files], True
    return [_fallback_link(i) for i in range(7)], False


class Scene3D(QtInteractor):
    """可以直接放进 Qt 布局的 3D 视图控件。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.set_background("#1e2228", top="#2c323b")
        self.add_axes(line_width=2)
        # 地面网格（1 米格子）
        self.add_mesh(pv.Plane(center=(0, 0, -0.001), i_size=4, j_size=4, i_resolution=8, j_resolution=8),
                      color="#3a404a", style="wireframe", opacity=0.4)

        meshes, self.official_model = load_link_meshes()
        self.link_actors = [self.add_mesh(m, color=c, smooth_shading=True, specular=0.3)
                            for m, c in zip(meshes, LINK_COLORS)]
        self._cloud_actor = None
        self._q = None
        self.set_joints([0, -np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, 0])
        self.reset_view()

    def reset_view(self) -> None:
        """默认视角：从机械臂斜前方看过去（相机位置, 观察中心, 向上方向）。"""
        self.camera_position = [(3.2, -3.8, 2.6), (0.2, 0.0, 0.6), (0, 0, 1)]

    # ------------------------------------------------------------------ 机械臂
    def set_joints(self, q, alarm: bool = False, magnet_on: bool = False) -> None:
        """按关节角（弧度）更新机械臂姿态；alarm=True 时整台变红，magnet_on=True 时末端变色。"""
        q = list(q)
        if q != self._q:
            frames = kin.fk_all(q)
            for actor, f in zip(self.link_actors[1:], frames):
                actor.user_matrix = f
            self._q = q
        for i, actor in enumerate(self.link_actors):
            color = ALARM_COLOR if alarm else (MAGNET_ON_COLOR if (magnet_on and i == 6) else LINK_COLORS[i])
            actor.prop.color = color
        self.render()

    # ------------------------------------------------------------------ 点云
    def set_point_cloud(self, points: np.ndarray, camera_to_base: np.ndarray | None = None,
                        max_points: int = 200_000) -> None:
        """显示点云 (N,3)（单位米）。传入手眼标定结果 camera_to_base 时转换到机械臂基座坐标系。"""
        pts = points[np.isfinite(points).all(axis=1)]
        if len(pts) > max_points:  # 抽稀，保证界面流畅
            pts = pts[:: len(pts) // max_points + 1]
        if camera_to_base is not None:
            pts = pts @ camera_to_base[:3, :3].T + camera_to_base[:3, 3]
        cloud = pv.PolyData(pts.astype(np.float32))
        cloud["z"] = pts[:, 2]
        if self._cloud_actor is not None:
            self.remove_actor(self._cloud_actor)
        self._cloud_actor = self.add_mesh(cloud, scalars="z", cmap="viridis", point_size=2,
                                          render_points_as_spheres=False, show_scalar_bar=False)
        self.render()

    def add_box(self, center, size, color="#4a90d9", opacity=0.25):
        """画一个长方体（料箱、中转台等），返回 actor。"""
        cx, cy, cz = center
        sx, sy, sz = size
        box = pv.Box(bounds=(cx - sx / 2, cx + sx / 2, cy - sy / 2, cy + sy / 2, cz - sz / 2, cz + sz / 2))
        return self.add_mesh(box, color=color, opacity=opacity, show_edges=True)
