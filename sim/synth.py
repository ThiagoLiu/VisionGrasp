"""合成相机数据：把料框、工件网格放进虚拟场景，用光线投射生成和真相机一样的有序点云。

用途：没有现场数据时测试 ROI、拍照建模、抓取点；M6 用它生成带真值的料框场景测试匹配。

世界坐标系：料框底中心为原点，Z 朝上；相机在正上方 height 米处镜头朝下。
输出的 Frame 在相机坐标系（X 右、Y 下、Z 深度），和真相机一致。

主要接口：
    bin_meshes(inner, depth, wall)         料框（底 + 4 面墙）
    plate_part(size, boss)                 测试用工件：平板，可带一个凸台（模拟焊上的螺母）
    render(meshes, height, w, h, fx)       生成 Frame
"""
from __future__ import annotations

import numpy as np
import open3d as o3d

from vision.camera.base import Frame


def box(x0, x1, y0, y1, z0, z1) -> o3d.geometry.TriangleMesh:
    m = o3d.geometry.TriangleMesh.create_box(x1 - x0, y1 - y0, z1 - z0)
    return m.translate((x0, y0, z0))


def bin_meshes(inner=(0.50, 0.40), depth=0.25, wall=0.02) -> list:
    """料框：底板 + 4 面墙（米）。"""
    a, b = inner[0] / 2, inner[1] / 2
    return [box(-a - wall, a + wall, -b - wall, b + wall, -0.01, 0.0),
            box(-a - wall, -a, -b - wall, b + wall, 0, depth), box(a, a + wall, -b - wall, b + wall, 0, depth),
            box(-a, a, -b - wall, -b, 0, depth), box(-a, a, b, b + wall, 0, depth)]


def plate_part(size=(0.08, 0.05, 0.006), boss: float = 0.0) -> o3d.geometry.TriangleMesh:
    """平板工件，中心在原点、底面 z=0。boss > 0 时在 (+x/4, 0) 处加一个直径 16 mm、高 boss 的圆柱凸台。"""
    sx, sy, sz = size
    m = box(-sx / 2, sx / 2, -sy / 2, sy / 2, 0, sz)
    if boss > 0:
        cyl = o3d.geometry.TriangleMesh.create_cylinder(0.008, boss, resolution=40)
        m += cyl.translate((sx / 4, 0, sz + boss / 2))
    m.compute_triangle_normals()
    return m


def render(meshes: list, height: float = 1.2, w: int = 1280, h: int = 1024, fx: float = 1100.0,
           noise: float = 0.0003, seed: int = 0) -> Frame:
    """相机在世界坐标 (0, 0, height) 处朝下拍照，返回有序点云 Frame（相机坐标系，米）。

    默认分辨率和焦距使 1.2 m 处点间距约 1 mm，和 Mech-Eye PRO M 接近。
    """
    scene = o3d.t.geometry.RaycastingScene()
    to_cam = np.diag([1.0, -1.0, -1.0, 1.0])     # 世界 → 相机：绕 X 轴转 180°，再平移
    to_cam[2, 3] = height
    for m in meshes:
        mc = o3d.geometry.TriangleMesh(m).transform(to_cam)
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mc))
    u, v = np.meshgrid(np.arange(w) - w / 2 + 0.5, np.arange(h) - h / 2 + 0.5)
    dirs = np.stack([u / fx, v / fx, np.ones_like(u)], axis=2)
    dirs /= np.linalg.norm(dirs, axis=2, keepdims=True)
    rays = np.concatenate([np.zeros_like(dirs), dirs], axis=2).astype(np.float32)
    t = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
    t = t + np.random.default_rng(seed).normal(0, noise, t.shape)
    pts = (dirs * t[..., None]).astype(np.float32)
    pts[~np.isfinite(t)] = np.nan
    z = np.nan_to_num(pts[..., 2], nan=height + 0.1)
    gray = np.clip(255 - (z - (height - 0.3)) / 0.4 * 200, 0, 255).astype(np.uint8)
    return Frame(color=np.repeat(gray[..., None], 3, axis=2), points=pts)
