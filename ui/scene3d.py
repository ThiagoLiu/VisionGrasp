"""3D 场景：机械臂实时姿态 + 点云 + 料箱等（基于 PyVista / VTK，嵌入 Qt 界面）。

性能要点（方案第 8、10 节）：
- 网格只在创建时加载一次；刷新机械臂姿态时只改每个连杆 actor 的位姿矩阵（user_matrix），不重建网格
- 这个模块导入较慢（VTK 约 1~2 秒），主窗口显示出来之后再导入，见 ui/pages/monitor.py

连杆网格文件 resources/robot/link0.stl ~ link6.stl 由 tools/urdf_to_links.py 从艾利特官方 ROS2 描述包
（Elite_Robots_CS_ROS2_Description）的外观网格生成，每个网格就在对应关节坐标系下（单位米）。文件不存在时用圆柱体简化模型代替。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor

from app.config import RESOURCE_DIR, cfg
from robot import kinematics as kin

ROBOT_DIR = RESOURCE_DIR / "robot"
LINK_COLORS = ["#5a6270", "#d9dde3", "#d9dde3", "#d9dde3", "#d9dde3", "#d9dde3", "#3a3f47"]
ALARM_COLOR = "#e5484d"
MAGNET_ON_COLOR = "#f5a524"
TOOL_COLOR = "#8f99a6"
GHOST_COLOR = "#7fb3ff"


def _tool_mesh() -> pv.PolyData:
    """电磁铁简化模型：法兰坐标系下沿 +Z 的圆柱，尺寸和碰撞检测用的相同（config 的 collision）。"""
    c = cfg.get("collision") or {}
    length, r = c.get("tool_length_m", 0.15), c.get("tool_radius_m", 0.05)
    return pv.Cylinder(center=(0, 0, length / 2), direction=(0, 0, 1), radius=r, height=length)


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


def add_matches(plotter, clouds, colors, texts=()) -> list:
    """画识别出的工件：每个工件的模型点一种颜色（正绿、反红），中心标序号。返回 actor 列表。"""
    actors = []
    for pts, c in zip(clouds, colors):
        actors.append(plotter.add_mesh(pv.PolyData(np.asarray(pts, np.float32)), color=c, point_size=3,
                                       pickable=False))
    if texts and len(clouds):
        centers = np.array([np.asarray(p).mean(axis=0) for p in clouds])
        actors.append(plotter.add_point_labels(centers, list(texts), font_size=14, text_color="white",
                                               shape_opacity=0.4, always_visible=True, show_points=False))
    plotter.render()
    return actors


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
        self._add_table()

        meshes, self.official_model = load_link_meshes()
        self.link_actors = [self.add_mesh(m, color=c, smooth_shading=True, specular=0.3)
                            for m, c in zip(meshes, LINK_COLORS)]
        self.link_actors.append(self.add_mesh(_tool_mesh(), color=TOOL_COLOR, smooth_shading=True))
        self._meshes = meshes
        self._ghost = []        # 半透明"预览机械臂"，运动前显示目标 / 碰撞姿态
        self._add_second_robot(meshes)
        for ob in (cfg.get("collision") or {}).get("obstacles") or []:   # 碰撞检测里额外加的障碍物
            self.add_mesh(pv.Box(bounds=ob["bounds"]), color="#d9a441", opacity=0.3, show_edges=True)
        self._add_bin_and_place()
        self._path_actors = []
        self._cloud_actors = []
        self._q = None
        self.set_joints([0, -np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, 0])
        self.reset_view()

    def _add_table(self) -> None:
        """试验台（柜子：台面 + 四周薄板围成，里面是空的，长边两侧是柜门）和地面。

        机械臂装在台面上，基座原点就在台面上。尺寸见 config 的 scene。只用于显示，柜门画成关着的。
        """
        from robot.collision import table_to_base
        sc = cfg.get("scene") or {}
        lx, ly, h = sc.get("table_size", [2.3, 1.4, 0.7])
        doors = int(sc.get("doors_per_side", 3))
        tb = table_to_base(sc)                 # 先在台面坐标系里画，再整体转到基座坐标系
        cx, cy = 0.0, 0.0
        x0, x1, y0, y1 = cx - lx / 2, cx + lx / 2, cy - ly / 2, cy + ly / 2
        top_t, wall, base_h = 0.04, 0.02, 0.06  # 台面厚、柜板厚、底部踢脚高
        z_top, z_floor = -top_t, -h

        def box(b):
            return pv.Box(bounds=b)

        def add(mesh, **kw):
            self.add_mesh(mesh.transform(tb, inplace=False), **kw)

        # 台面（四周比柜体多出 2 cm）
        add(box((x0, x1, y0, y1, z_top, -0.001)), color="#8a929c", specular=0.2)
        # 柜体：左右侧板 + 前后框 + 底板，中间空心
        e = 0.02
        body = [box((x0 + e, x0 + e + wall, y0 + e, y1 - e, z_floor, z_top)),           # 左侧板
                box((x1 - e - wall, x1 - e, y0 + e, y1 - e, z_floor, z_top)),           # 右侧板
                box((x0 + e, x1 - e, y0 + e, y1 - e, z_floor, z_floor + base_h)),       # 底座（踢脚）
                box((x0 + e, x1 - e, y0 + e, y1 - e, z_top - 0.05, z_top - 0.03))]      # 顶部横梁
        add(pv.merge(body), color="#3a4049")
        # 柜门：长边两侧各 doors 扇，门缝 6 mm，每扇门一个把手
        gap, door_t = 0.006, 0.018
        dz0, dz1 = z_floor + base_h + gap, z_top - gap
        w = (lx - 2 * e - 2 * wall) / doors
        panels, handles = [], []
        for side, yo in ((-1, y0 + e), (1, y1 - e)):
            yi = yo - side * door_t                    # 门板内表面
            for k in range(doors):
                a = x0 + e + wall + k * w + gap / 2
                b = a + w - gap
                ya, yb = sorted((yi, yo))
                panels.append(box((a, b, ya, yb, dz0, dz1)))
                hx = b - 0.06 if k % 2 == 0 else a + 0.06   # 把手靠门缝一侧
                hy = sorted((yo, yo + side * 0.025))
                handles.append(box((hx - 0.012, hx + 0.012, hy[0], hy[1], dz1 - 0.25, dz1 - 0.07)))
        add(pv.merge(panels), color="#7a8390", specular=0.15)
        add(pv.merge(handles), color="#c9ced6", specular=0.6)
        # 地面：实心灰色地板 + 0.5 米网格线
        add(pv.Plane(center=(cx, cy, z_floor - 0.002), i_size=8, j_size=8), color="#2f343c")
        add(pv.Plane(center=(cx, cy, z_floor), i_size=8, j_size=8, i_resolution=16, j_resolution=16),
            color="#4a515c", style="wireframe", opacity=0.6)

    def _add_second_robot(self, meshes) -> None:
        """台面右侧的另一台同型号机械臂：只按配置摆一个固定姿态，不连接、不跟随。"""
        from robot.collision import second_robot_base
        c = (cfg.get("scene") or {}).get("second_robot") or {}
        if not c.get("show", False):
            return
        base = second_robot_base(cfg.get("scene") or {})      # 它的基座在我们基座坐标系里的位姿
        q = np.radians(c.get("joints_deg", [0, -90, 0, -90, 0, 0]))   # 默认竖直
        for m, color, f in zip(meshes, LINK_COLORS, [np.eye(4), *kin.fk_all(q)]):
            self.add_mesh(m, color=color, smooth_shading=True, specular=0.3).user_matrix = base @ f

    def _add_bin_and_place(self) -> None:
        """料框（框壁、框底、支架）和放置台：和碰撞检测用同一份长方体（robot/collision.py 的 scene_boxes）。"""
        from robot.collision import scene_boxes
        colors = {"料框": "#2f7dd1", "料框底": "#2f7dd1", "料框支架": "#4a515c", "放置台": "#b07d3a"}
        for name, b in scene_boxes(cfg.get("scene") or {}):
            if name in colors:
                self.add_mesh(pv.Box(bounds=b), color=colors[name], specular=0.2,
                              opacity=0.85 if name.startswith("料框") and name != "料框支架" else 1.0)

    # ------------------------------------------------------------------ 轨迹
    SEG_COLORS = {"去料框上方": "#4a90d9", "去放置位": "#4a90d9", "进料框": "#3ddc97", "出料框": "#3ddc97",
                  "下降抓取": "#e5484d", "提起": "#e5484d", "下降放置": "#f5a524", "离开": "#f5a524"}

    def clear_path(self) -> None:
        for a in self._path_actors:
            self.remove_actor(a)
        self._path_actors = []
        self.render()

    def show_path(self, start, tips, segs, frames=()) -> None:
        """显示轨迹：电磁铁末端经过的折线 + 每个路点一个小球和编号，不同的段不同颜色。

        start：起点末端位置；tips (N,3)：各路点末端位置；segs：各路点所属段名；
        frames：要画坐标轴的 6D 位姿（抓取位姿、放置位姿），X 红、Y 绿、Z 蓝。
        """
        self.clear_path()
        pts = np.vstack([start, tips])
        for seg in dict.fromkeys(segs):
            idx = [i for i, sg in enumerate(segs) if sg == seg]
            color = self.SEG_COLORS.get(seg, "#ffffff")
            lines = [pv.Line(pts[i], pts[i + 1]) for i in idx]       # 路点 i 的线段：从上一个点到它
            self._path_actors.append(self.add_mesh(pv.merge(lines), color=color, line_width=3))
            balls = pv.PolyData(tips[idx]).glyph(geom=pv.Sphere(radius=0.012), scale=False, orient=False)
            self._path_actors.append(self.add_mesh(balls, color=color))
        self._path_actors.append(self.add_point_labels(tips, [str(i + 1) for i in range(len(tips))], font_size=11,
                                                       text_color="white", shape_opacity=0.25, show_points=False,
                                                       always_visible=True))
        for t in frames:
            for k, c in enumerate(("#e5484d", "#3ddc97", "#4a90d9")):
                self._path_actors.append(self.add_mesh(pv.Arrow(start=t[:3, 3], direction=t[:3, k], scale=0.08,
                                                                tip_length=0.3, tip_radius=0.1, shaft_radius=0.04),
                                                       color=c))
        self._cursor = self.add_mesh(pv.Sphere(radius=0.022, center=(0, 0, 0)), color="#ffffff", opacity=0.9)
        self._cursor.visibility = False
        self._path_actors.append(self._cursor)
        self.render()

    def mark_path_point(self, p) -> None:
        """在轨迹上用白色大球标出当前选中 / 正在执行的路点（p 为 None 时隐藏）。"""
        if not self._path_actors:
            return
        if p is None:
            self._cursor.visibility = False
        else:
            m = np.eye(4)
            m[:3, 3] = p
            self._cursor.user_matrix = m
            self._cursor.visibility = True
        self.render()

    def reset_view(self) -> None:
        """默认视角：从试验台前上方看过去，两台机械臂、料框都在画面里（相机位置, 观察中心, 向上方向）。"""
        from robot.collision import table_to_base
        tb = table_to_base(cfg.get("scene") or {})          # 下面的点在台面坐标系里给（-Y 是台子前面）

        def at(p):
            return tuple((tb @ [*p, 1.0])[:3])
        # 观察中心往左偏一点（料框在柜子左侧），从前上方偏右看，料框里面也看得到
        self.camera_position = [at((1.6, -5.6, 3.6)), at((-0.35, 0.0, 0.3)), (0, 0, 1)]

    # ------------------------------------------------------------------ 机械臂
    def set_joints(self, q, alarm: bool = False, magnet_on: bool = False, hit_links=()) -> None:
        """按关节角（弧度）更新机械臂姿态。

        alarm=True 时整台变红；hit_links 里的连杆（0~7，7 = 电磁铁）是碰撞检测查出的，标红；
        magnet_on=True 时电磁铁变成橙色。
        """
        q = list(q)
        if q != self._q:
            frames = kin.fk_all(q)
            for actor, f in zip(self.link_actors[1:], [*frames, frames[-1]]):
                actor.user_matrix = f
            self._q = q
        for i, actor in enumerate(self.link_actors):
            if alarm or i in hit_links:
                color = ALARM_COLOR
            elif i == 7:
                color = MAGNET_ON_COLOR if magnet_on else TOOL_COLOR
            else:
                color = LINK_COLORS[i]
            actor.prop.color = color
        self.render()

    def show_ghost(self, q, hit_links=()) -> None:
        """显示半透明的预览机械臂（目标姿态或路径上第一个碰撞的姿态），碰撞的连杆标红。"""
        if not self._ghost:
            for m in [*self._meshes, _tool_mesh()]:
                a = self.add_mesh(m, color=GHOST_COLOR, opacity=0.35, smooth_shading=True)
                self._ghost.append(a)
        frames = kin.fk_all(list(q))
        for i, (a, f) in enumerate(zip(self._ghost, [np.eye(4), *frames, frames[-1]])):
            a.user_matrix = f
            a.prop.color = ALARM_COLOR if i in hit_links else GHOST_COLOR
            a.prop.opacity = 0.7 if i in hit_links else 0.35
            a.visibility = True
        self.render()

    def hide_ghost(self) -> None:
        if any(a.visibility for a in self._ghost):
            for a in self._ghost:
                a.visibility = False
            self.render()

    # ------------------------------------------------------------------ 点云
    def set_point_cloud(self, points: np.ndarray, camera_to_base: np.ndarray | None = None,
                        max_points: int = 200_000, roi=None) -> None:
        """显示点云 (N,3)（单位米，相机坐标系）。camera_to_base 给出时转换到机械臂基座坐标系。

        roi（vision.roi.Roi，相机坐标系）给出时：框内的点按高度着色，框外的点画成暗灰色，再画出 ROI 线框。
        """
        for a in self._cloud_actors:
            self.remove_actor(a)
        self._cloud_actors = []
        pts = points[np.isfinite(points).all(axis=1)]
        if len(pts) > max_points:  # 抽稀，保证界面流畅
            pts = pts[:: len(pts) // max_points + 1]
        inside = roi.mask(pts) if roi is not None else np.ones(len(pts), bool)
        T = camera_to_base if camera_to_base is not None else np.eye(4)
        pts = pts @ T[:3, :3].T + T[:3, 3]
        if (~inside).any():
            self._cloud_actors.append(self.add_mesh(pv.PolyData(pts[~inside].astype(np.float32)), color="#59606b",
                                                    point_size=1, opacity=0.5))
        if inside.any():
            cloud = pv.PolyData(pts[inside].astype(np.float32))
            cloud["z"] = pts[inside, 2]
            self._cloud_actors.append(self.add_mesh(cloud, scalars="z", cmap="viridis", point_size=2,
                                                    render_points_as_spheres=False, show_scalar_bar=False))
        if roi is not None:
            box = pv.Box(bounds=roi.bounds()).transform(T, inplace=False)
            self._cloud_actors.append(self.add_mesh(box, color="#f5a524", style="wireframe", line_width=2))
        self.render()

    def show_matches(self, clouds, colors, texts=(), camera_to_base: np.ndarray | None = None) -> None:
        """在点云上叠加识别出的工件（模型点，相机坐标系，按 camera_to_base 换算）。下次拍照时一起清掉。"""
        T = camera_to_base if camera_to_base is not None else np.eye(4)
        clouds = [np.asarray(p) @ T[:3, :3].T + T[:3, 3] for p in clouds]
        self._cloud_actors += add_matches(self, clouds, colors, texts)

    def show_grasp_poses(self, groups, texts=(), radius: float = 0.012) -> None:
        """在点云上叠加抓取点（基座坐标系 4x4，Z = 吸合面法向）：每个工件一组，首选的红色、其余绿色，
        首选点旁边标工件序号。下次拍照时一起清掉。"""
        tips, labels = [], []
        for k, poses in enumerate(groups):
            for i, t in enumerate(poses):
                o, n = t[:3, 3], t[:3, 2]
                c = "#e5484d" if i == 0 else "#3ddc97"
                self._cloud_actors.append(self.add_mesh(
                    pv.Disc(center=o + n * 0.0005, inner=0, outer=radius, normal=n, c_res=24), color=c, opacity=0.7,
                    pickable=False))
                self._cloud_actors.append(self.add_mesh(
                    pv.Arrow(start=o, direction=n, scale=radius * 2.5, tip_length=0.25, tip_radius=0.08,
                             shaft_radius=0.03), color=c, pickable=False))
            if len(poses) and k < len(texts):
                tips.append(poses[0][:3, 3] + poses[0][:3, 2] * radius * 3)
                labels.append(texts[k])
        if tips:
            self._cloud_actors.append(self.add_point_labels(np.array(tips), labels, font_size=14, text_color="white",
                                                            shape_opacity=0.4, always_visible=True,
                                                            show_points=False))
        self.render()

    def add_box(self, center, size, color="#4a90d9", opacity=0.25):
        """画一个长方体（料箱、中转台等），返回 actor。"""
        cx, cy, cz = center
        sx, sy, sz = size
        box = pv.Box(bounds=(cx - sx / 2, cx + sx / 2, cy - sy / 2, cy + sy / 2, cz - sz / 2, cz + sz / 2))
        return self.add_mesh(box, color=color, opacity=opacity, show_edges=True)


class CloudView(QtInteractor):
    """只看点云的 3D 视图（模拟页看现场数据、工件页看工件模型），不带机械臂。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.set_background("#1e2228", top="#2c323b")
        self.add_axes(line_width=2)
        self._actor = None
        self._overlays = []     # ROI 框、抓取点等叠加显示

    def clear_overlays(self) -> None:
        for a in self._overlays:
            self.remove_actor(a)
        self._overlays = []
        self.render()

    def show_box(self, bounds, color: str = "#f5a524") -> None:
        """画 ROI 线框，bounds = (xmin, xmax, ymin, ymax, zmin, zmax)。"""
        self._overlays.append(self.add_mesh(pv.Box(bounds=bounds), color=color, style="wireframe", line_width=2))
        self.render()

    def edit_box(self, bounds, callback) -> None:
        """可拖动的长方体（调整 ROI 用，和 Mech-Vision 的 3D ROI 一样）：拖面上的小球改大小，拖中间移动。

        每次松开鼠标调用 callback(bounds)，bounds = (xmin, xmax, ymin, ymax, zmin, zmax)。框不能旋转。
        """
        self.clear_box_widgets()
        self.add_box_widget(lambda box: callback(tuple(box.bounds)), bounds=bounds, factor=1.0,
                            rotation_enabled=False, color="#f5a524", interaction_event="end")
        self.render()

    def stop_edit_box(self) -> None:
        self.clear_box_widgets()
        self.render()

    def show_grasps(self, grasps, radius: float = 0.015, best_color: str = "#e5484d",
                    color: str = "#3ddc97", selected: int = -1, numbers: bool = False) -> None:
        """显示抓取点：圆盘（电磁铁吸合面大小）+ 法向箭头。

        第一个（首选）红色，其余绿色，selected 那个黄色；numbers=True 时标序号。
        """
        for i, g in enumerate(grasps):
            c = best_color if i == 0 else color
            if i == selected:
                c = "#f5a524"
            disk = pv.Disc(center=g.position + g.normal * 0.0005, inner=0, outer=radius, normal=g.normal, c_res=24)
            arrow = pv.Arrow(start=g.position, direction=g.normal, scale=radius * 2.5,
                             tip_length=0.25, tip_radius=0.08, shaft_radius=0.03)
            self._overlays.append(self.add_mesh(disk, color=c, opacity=0.7, pickable=False))
            self._overlays.append(self.add_mesh(arrow, color=c, pickable=False))
        if numbers and len(grasps):
            tips = np.array([g.position + g.normal * radius * 2.7 for g in grasps])
            self._overlays.append(self.add_point_labels(tips, [str(i + 1) for i in range(len(grasps))],
                                                        font_size=14, text_color="white", shape_opacity=0.4,
                                                        show_points=False, pickable=False))
        self.render()

    def start_pick(self, callback) -> None:
        """进入点选模式：在点云上单击左键，callback(点坐标 np.ndarray) 被调用。拖动仍然是旋转视角。"""
        self.disable_picking()
        self.enable_point_picking(callback=lambda p, *_: callback(np.asarray(p, dtype=float)), left_clicking=True,
                                  use_picker=True, show_message=False, show_point=False, tolerance=0.01)

    def stop_pick(self) -> None:
        self.disable_picking()

    def show_matches(self, clouds, colors, texts=()) -> None:
        """叠加识别出的工件（模型点）。"""
        self._overlays += add_matches(self, clouds, colors, texts)

    def show_poses(self, poses, texts=(), size: float = 0.06, colors=()) -> None:
        """显示识别出的工件位姿：每个位姿画三根坐标轴（X 红、Y 绿、Z 蓝）、一个小球和文字标签。"""
        for i, t in enumerate(poses):
            o = t[:3, 3]
            for k, c in enumerate(("#e5484d", "#3ddc97", "#4a90d9")):
                self._overlays.append(self.add_mesh(
                    pv.Arrow(start=o, direction=t[:3, k], scale=size, tip_length=0.25, tip_radius=0.08,
                             shaft_radius=0.03), color=c))
            ball = colors[i] if i < len(colors) else "#f5a524"
            self._overlays.append(self.add_mesh(pv.Sphere(radius=size * 0.15, center=o), color=ball))
        if texts:
            self._overlays.append(self.add_point_labels(np.array([t[:3, 3] for t in poses]), list(texts),
                                                        font_size=14, text_color="white", shape_opacity=0.4,
                                                        always_visible=True, show_points=False))
        self.render()

    def show_points(self, points: np.ndarray, colors_bgr: np.ndarray | None = None,
                    max_points: int = 300_000, camera_view: bool = False) -> None:
        """显示点云 (N,3)。colors_bgr (N,3) uint8 给出时按真实颜色显示，否则按高度着色。

        camera_view=True：从相机位置看过去（相机坐标系 Z 轴朝前），和 2D 图的视角一致。
        """
        ok = np.isfinite(points).all(axis=1)
        pts = points[ok]
        cols = colors_bgr[ok] if colors_bgr is not None else None
        if len(pts) > max_points:
            step = len(pts) // max_points + 1
            pts = pts[::step]
            cols = cols[::step] if cols is not None else None
        if self._actor is not None:
            self.remove_actor(self._actor)
            self._actor = None
        if len(pts) == 0:
            self.render()
            return
        cloud = pv.PolyData(pts.astype(np.float32))
        if cols is not None:
            cloud["rgb"] = cols[:, ::-1]
            self._actor = self.add_mesh(cloud, scalars="rgb", rgb=True, point_size=2, show_scalar_bar=False)
        else:
            cloud["z"] = pts[:, 2]
            self._actor = self.add_mesh(cloud, scalars="z", cmap="viridis", point_size=3, show_scalar_bar=False)
        if camera_view:
            c = pts.mean(axis=0)
            self.camera_position = [(0, 0, 0), tuple(c), (0, -1, 0)]   # 相机坐标系：Y 轴朝下
            self.reset_camera()
        else:
            self.reset_camera()
            self.view_isometric()
        self.render()
