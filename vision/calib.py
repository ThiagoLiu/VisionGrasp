"""相机坐标系 → 机械臂基座坐标系的变换（手眼标定结果，眼在手外）。

M4 手眼标定做好之前用“示意摆放” camera.mount：相机在基座坐标系里的位置 xyz（米）和姿态 rpy_deg
（度，R = Rz·Ry·Rx，和示教器一样；[180, 0, 0] = 镜头朝下）。主界面“点云位置…”里调，
可以“自动对到料框”（把拍到的箱底对到 3D 里料框的底），确定后存进 local.yaml。
标定做好后 camera.hand_eye（4x4）优先，示意摆放不再用。

主要接口：
    camera_to_base() -> 4x4
    mount() -> (xyz, rpy_deg)        set_mount(xyz, rpy_deg, save=True)
    fit_to_bin(points, roi) -> xyz   位置对到料框（姿态不变）
    on_change(func)                  变换改了之后调用 func()（主界面重画点云）
"""
from __future__ import annotations

import numpy as np

from app.config import cfg, save_local
from robot.kinematics import rpy_to_matrix

DEFAULT_MOUNT = {"xyz": [-0.40, -0.55, 1.25], "rpy_deg": [180.0, 0.0, 0.0]}
_listeners = []


def on_change(func) -> None:
    _listeners.append(func)


def _notify() -> None:
    for f in _listeners:
        f()


def is_calibrated() -> bool:
    return cfg["camera"].get("hand_eye") is not None


def mount() -> tuple[list, list]:
    m = cfg["camera"].get("mount") or DEFAULT_MOUNT
    return list(m.get("xyz", DEFAULT_MOUNT["xyz"])), list(m.get("rpy_deg", DEFAULT_MOUNT["rpy_deg"]))


def set_mount(xyz, rpy_deg, save: bool = True) -> None:
    """改示意摆放。save=False 只改内存（对话框里边调边看），确定时再保存。"""
    m = {"xyz": [round(float(v), 4) for v in xyz], "rpy_deg": [round(float(v), 2) for v in rpy_deg]}
    cfg["camera"]["mount"] = m
    if save:
        save_local({"camera": {"mount": m}})
    _notify()


def camera_to_base() -> np.ndarray:
    he = cfg["camera"].get("hand_eye")
    if he is not None:
        return np.asarray(he, float)
    xyz, rpy = mount()
    t = np.eye(4)
    t[:3, :3] = rpy_to_matrix(np.radians(rpy))
    t[:3, 3] = xyz
    return t


def bin_floor_center() -> np.ndarray:
    """3D 场景里料框底面中心（基座坐标系，米）。"""
    b = cfg["scene"]["bin"]
    bx, by = b["center_xy"]
    return np.array([bx, by, b.get("top_z", 0.0) - b["size"][2] + b.get("wall", 0.01)])


def fit_to_bin(points: np.ndarray, roi=None) -> list:
    """位置对到料框：找拍到的箱底（ROI 里最大的平面），让它的中心落在 3D 料框底面中心。姿态不变，返回新的 xyz。"""
    import open3d as o3d
    pts = np.asarray(points, float).reshape(-1, 3)
    pts = pts[np.isfinite(pts).all(axis=1)]
    if roi is not None:
        pts = pts[roi.mask(pts)]
    if len(pts) < 1000:
        raise ValueError("ROI 里的点太少，先拍照并调好 ROI")
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts)).voxel_down_sample(0.005)
    _, idx = pcd.segment_plane(0.005, 3, 300)
    floor = np.asarray(pcd.points)[idx]
    c = (floor.min(axis=0) + floor.max(axis=0)) / 2          # 箱底外接框中心，比平均值少受工件遮挡影响
    R = camera_to_base()[:3, :3]
    return list(bin_floor_center() - R @ c)
