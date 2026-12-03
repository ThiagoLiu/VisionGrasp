"""工件库：导入工件模型（STL 网格或 3D 点云），转成匹配用的模型点云，支持重命名、删除。

每个工件一个文件夹 data/parts/<编号>/：
    part.yaml   名称、来源文件、单位、点数、导入时间
    model.ply   模型点云（米，带法向量），3D 匹配用
    source.*    导入的原始文件（STL / PLY / PCD）备份（拍照建模的工件没有）
    grasps.yaml 抓取点（工件坐标系，自动生成后可以删改）

文件夹用固定编号（p001、p002……），重命名只改 part.yaml 里的名称，
所以以后配方、抓取点引用工件编号，改名不会影响它们。

主要接口：
    list_parts() -> list[Part]
    import_part(path, name="", unit="auto", n_points=20000) -> Part
    rename_part(part_id, new_name) / delete_part(part_id)
    load_model(part_id) -> (points Nx3, normals Nx3)
    add_part_from_points(name, points, normals)     拍照建模得到的模型存成工件
    save_grasps(part_id, grasps) / load_grasps(part_id)
"""
from __future__ import annotations

import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import yaml

from app.config import DATA_DIR
from vision.scenes import SceneError, ascii_path, check_name

PARTS_DIR = DATA_DIR / "parts"
MESH_EXT = {".stl", ".obj"}
CLOUD_EXT = {".ply", ".pcd", ".xyz"}
UNIT_SCALE = {"mm": 0.001, "m": 1.0}


class PartError(SceneError):
    """工件库错误，信息直接显示给用户。"""


@dataclass
class Part:
    id: str                 # 文件夹编号，不变
    name: str               # 显示名称，可以改
    source: str = ""        # 导入的原始文件名
    unit: str = "mm"        # 原始文件单位
    n_points: int = 0       # 模型点数
    size_mm: tuple = ()     # 外形尺寸（长 宽 高，毫米）
    created: str = ""

    @property
    def folder(self) -> Path:
        return PARTS_DIR / self.id

    def save(self) -> None:
        d = asdict(self)
        d["size_mm"] = [round(float(v), 1) for v in self.size_mm]
        with open(self.folder / "part.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(d, f, allow_unicode=True, sort_keys=False)


def list_parts() -> list[Part]:
    if not PARTS_DIR.exists():
        return []
    parts = []
    for f in sorted(PARTS_DIR.glob("*/part.yaml")):
        with open(f, encoding="utf-8") as fp:
            d = yaml.safe_load(fp) or {}
        d["size_mm"] = tuple(d.get("size_mm") or ())
        parts.append(Part(**d))
    return parts


def get_part(part_id: str) -> Part:
    for p in list_parts():
        if p.id == part_id:
            return p
    raise PartError(f"工件 {part_id} 不存在")


def _check_unique(name: str, except_id: str = "") -> str:
    name = check_name(name)
    if any(p.name == name and p.id != except_id for p in list_parts()):
        raise PartError(f"工件名称“{name}”已存在")
    return name


def _next_id() -> str:
    used = {p.name for p in PARTS_DIR.iterdir()} if PARTS_DIR.exists() else set()
    i = 1
    while f"p{i:03d}" in used:
        i += 1
    return f"p{i:03d}"


def guess_unit(extent: float) -> str:
    """单位自动判断：工件最大尺寸超过 2 说明是毫米（工件不可能大于 2 米）。"""
    return "mm" if extent > 2.0 else "m"


def read_model(path: str | Path, unit: str = "auto", n_points: int = 20000):
    """读取 STL / 点云文件，返回 (points Nx3 米, normals Nx3, 实际单位)。

    STL：在网格表面均匀采样 n_points 个点，法向量取所在三角面的法向量。
    点云：直接使用（点太多时按体素抽稀到约 n_points），法向量按邻域估计。
    """
    import open3d as o3d
    path = Path(path)
    ext = path.suffix.lower()
    if ext in MESH_EXT:
        with ascii_path(path) as p:
            mesh = o3d.io.read_triangle_mesh(p)
        if len(mesh.triangles) == 0:
            raise PartError(f"{path.name}：没有读到三角面")
        extent = float(np.max(mesh.get_max_bound() - mesh.get_min_bound()))
        unit = guess_unit(extent) if unit == "auto" else unit
        mesh.scale(UNIT_SCALE[unit], center=(0, 0, 0))
        mesh.compute_triangle_normals()
        pc = mesh.sample_points_uniformly(number_of_points=n_points, use_triangle_normal=True)
    elif ext in CLOUD_EXT:
        with ascii_path(path) as p:
            pc = o3d.io.read_point_cloud(p)
        if len(pc.points) == 0:
            raise PartError(f"{path.name}：没有读到点")
        extent = float(np.max(pc.get_max_bound() - pc.get_min_bound()))
        unit = guess_unit(extent) if unit == "auto" else unit
        pc.scale(UNIT_SCALE[unit], center=(0, 0, 0))
        if len(pc.points) > n_points * 1.5:
            size = float(np.max(pc.get_max_bound() - pc.get_min_bound()))
            voxel = size / np.sqrt(n_points) / 2   # 按点数估算体素大小
            pc = pc.voxel_down_sample(voxel)
        if not pc.has_normals():
            r = float(np.max(pc.get_max_bound() - pc.get_min_bound())) / 30
            pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=r, max_nn=30))
    else:
        raise PartError(f"不支持的文件类型 {ext}，请选择 STL / OBJ / PLY / PCD")
    return np.asarray(pc.points), np.asarray(pc.normals), unit


def import_part(path: str | Path, name: str = "", unit: str = "auto", n_points: int = 20000) -> Part:
    """导入一个工件。name 为空时用文件名。"""
    path = Path(path)
    name = _check_unique(name or path.stem)
    pts, normals, unit = read_model(path, unit, n_points)
    part = _create(name, pts, normals, source=path.name, unit=unit)
    shutil.copyfile(path, part.folder / f"source{path.suffix.lower()}")
    return part


def add_part_from_points(name: str, points: np.ndarray, normals: np.ndarray, source: str = "拍照建模") -> Part:
    """用已经算好的模型点云（米）新建工件，拍照建模用。"""
    return _create(_check_unique(name), points, normals, source=source, unit="m")


def _create(name: str, pts: np.ndarray, normals: np.ndarray, source: str, unit: str) -> Part:
    import open3d as o3d
    size = (pts.max(0) - pts.min(0)) * 1000
    if size.max() > 1000:
        raise PartError(f"工件尺寸 {size.max():.0f} mm 过大，请检查单位")
    PARTS_DIR.mkdir(parents=True, exist_ok=True)
    part = Part(id=_next_id(), name=name, source=source, unit=unit, n_points=len(pts),
                size_mm=tuple(size), created=time.strftime("%Y-%m-%d %H:%M:%S"))
    part.folder.mkdir()
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.asarray(pts, dtype=np.float64)))
    pc.normals = o3d.utility.Vector3dVector(np.asarray(normals, dtype=np.float64))
    o3d.io.write_point_cloud(str(part.folder / "model.ply"), pc)
    part.save()
    return part


def save_grasps(part_id: str, grasps: list) -> None:
    """保存工件的抓取点（工件坐标系）到 grasps.yaml。grasps 是 vision.grasp.Grasp 列表。"""
    with open(PARTS_DIR / part_id / "grasps.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump([g.to_dict() for g in grasps], f, allow_unicode=True, sort_keys=False)


def load_grasps(part_id: str) -> list:
    from vision.grasp import Grasp
    p = PARTS_DIR / part_id / "grasps.yaml"
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as f:
        return [Grasp.from_dict(d) for d in (yaml.safe_load(f) or [])]


def rename_part(part_id: str, new_name: str) -> Part:
    part = get_part(part_id)
    part.name = _check_unique(new_name, except_id=part_id)
    part.save()
    return part


def delete_part(part_id: str) -> None:
    shutil.rmtree(PARTS_DIR / part_id, ignore_errors=True)


def load_model(part_id: str) -> tuple[np.ndarray, np.ndarray]:
    """读取工件模型点云（米）和法向量。"""
    import open3d as o3d
    pc = o3d.io.read_point_cloud(str(PARTS_DIR / part_id / "model.ply"))
    return np.asarray(pc.points), np.asarray(pc.normals)
