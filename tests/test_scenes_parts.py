"""现场数据导入、工件库测试（含中文路径）。"""
import shutil
import tempfile
from pathlib import Path

import numpy as np
import open3d as o3d
import pytest

from vision import parts, scenes
from vision.camera.base import Frame
from vision.camera.replay import ReplayCamera, synthetic_frame


@pytest.fixture(autouse=True)
def tmp_dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(scenes, "SCENES_DIR", tmp_path / "scenes")
    monkeypatch.setattr(parts, "PARTS_DIR", tmp_path / "parts")


def save_ascii(path, write):
    """open3d 写不了中文路径：先写到英文临时文件，再移动过去。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp()) / f"t{path.suffix}"
    assert write(str(tmp))
    shutil.move(tmp, path)


def write_ply(path, pts, colors=None):
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts.astype(np.float64)))
    if colors is not None:
        pc.colors = o3d.utility.Vector3dVector(colors)
    save_ascii(path, lambda q: o3d.io.write_point_cloud(q, pc))


def write_png(path, img):
    import cv2
    ok, buf = cv2.imencode(".png", img)
    buf.tofile(str(path))


# ---------------------------------------------------------------- 场景
def test_scene_create_rename_delete():
    scenes.create_scene("满箱")
    with pytest.raises(scenes.SceneError):
        scenes.create_scene("满箱")
    with pytest.raises(scenes.SceneError):
        scenes.create_scene("a/b")
    scenes.rename_scene("满箱", "满箱_1")
    assert scenes.list_scenes() == ["满箱_1"]
    scenes.delete_scene("满箱_1")
    assert scenes.list_scenes() == []


def test_import_organized_ply_with_png_mm(tmp_path):
    """有序点云（毫米）+ 同名 2D 图 → 有序 Frame（米）。路径含中文。"""
    f = synthetic_frame(w=40, h=30)
    src = tmp_path / "现场"
    write_ply(src / "拍照1.ply", f.points.reshape(-1, 3) * 1000)
    write_png(src / "拍照1.png", np.full((30, 40, 3), 77, np.uint8))
    out = scenes.import_files("料框", [src / "拍照1.ply", src / "拍照1.png"])
    g = Frame.load(out[0])
    assert g.points.shape == (30, 40, 3) and g.color.shape == (30, 40, 3)
    assert np.allclose(np.nanmedian(g.points[..., 2]), 1.5, atol=0.01)


def test_import_unorganized_ply_and_replay(tmp_path):
    pts = np.random.default_rng(1).uniform([-0.3, -0.3, 1.2], [0.3, 0.3, 1.4], (500, 3))
    write_ply(tmp_path / "cloud.ply", pts)
    scenes.import_files("空箱", [tmp_path / "cloud.ply"])
    cam = ReplayCamera(scenes.scene_dir("空箱"))
    cam.connect()
    fr = cam.capture()
    assert fr.color is None and fr.points.shape == (1, 500, 3)
    assert len(fr.valid_points()) == 500


def test_import_npz_and_reject_unknown(tmp_path):
    p = synthetic_frame().save(tmp_path / "a.npz")
    assert len(scenes.import_files("s", [p])) == 1
    (tmp_path / "x.txt").write_text("x")
    with pytest.raises(scenes.SceneError):
        scenes.import_files("s", [tmp_path / "x.txt"])


# ---------------------------------------------------------------- 工件库
def make_stl(path, size_mm=(60, 40, 10)):
    box = o3d.geometry.TriangleMesh.create_box(*size_mm)
    box.compute_triangle_normals()
    save_ascii(path, lambda q: o3d.io.write_triangle_mesh(q, box))


def test_import_stl_auto_mm(tmp_path):
    make_stl(tmp_path / "螺母板" / "工件A.stl")
    p = parts.import_part(tmp_path / "螺母板" / "工件A.stl", n_points=3000)
    assert p.id == "p001" and p.name == "工件A" and p.unit == "mm"
    assert np.allclose(p.size_mm, (60, 40, 10), atol=1)
    pts, normals = parts.load_model(p.id)
    assert len(pts) == 3000 and normals.shape == pts.shape
    assert pts.max() < 0.07                      # 已换算成米


def test_import_point_cloud_part(tmp_path):
    pts = np.random.default_rng(2).uniform(0, 0.05, (2000, 3))   # 米
    write_ply(tmp_path / "b.ply", pts)
    p = parts.import_part(tmp_path / "b.ply", name="工件B")
    assert p.unit == "m" and p.n_points == 2000
    assert len(parts.load_model(p.id)[1]) == 2000


def test_part_rename_unique_and_delete(tmp_path):
    make_stl(tmp_path / "a.stl")
    a = parts.import_part(tmp_path / "a.stl", name="A", n_points=500)
    b = parts.import_part(tmp_path / "a.stl", name="B", n_points=500)
    with pytest.raises(parts.PartError):
        parts.import_part(tmp_path / "a.stl", name="A")
    with pytest.raises(parts.PartError):
        parts.rename_part(b.id, "A")
    parts.rename_part(a.id, "正面螺母")
    assert {p.name for p in parts.list_parts()} == {"正面螺母", "B"}
    assert parts.get_part(a.id).folder.name == "p001"          # 改名不改编号
    parts.delete_part(a.id)
    assert [p.id for p in parts.list_parts()] == ["p002"]
