"""ROI、拍照建模、抓取点自动生成的测试（用合成料框场景，不需要相机）。"""
import numpy as np
import pytest

from sim import synth
from vision.grasp import GraspParams, generate_grasps, scene_grasps
from vision.modeling import ModelingError, extract_part
from vision.roi import Roi


@pytest.fixture(autouse=True)
def _fixed_seed():
    """RANSAC 平面拟合和 DBSCAN 有随机性，固定随机种子，测试结果可重复。"""
    import open3d as o3d
    o3d.utility.random.seed(0)


def sample(mesh, n=20000):
    pc = mesh.sample_points_uniformly(n, use_triangle_normal=True)
    return np.asarray(pc.points), np.asarray(pc.normals)


@pytest.fixture(scope="module")
def bin_frame():
    """料框里平放一个带凸台的平板（凸台 12 mm 高），相机在 1.2 m 高处。"""
    part = synth.plate_part(boss=0.012).translate((0.05, 0.03, 0))
    return synth.render(synth.bin_meshes() + [part])


def bin_roi(frame, fx=1100.0):
    """框选料框内部：箱底内侧 ±0.23 x ±0.18 m、深 1.2 m 处投影到图像上的矩形（模拟在 2D 图上框选）。"""
    h, w = frame.points.shape[:2]
    u, v = 0.23 * fx / 1.2, 0.18 * fx / 1.2
    return Roi.from_pixels(frame.points, (w / 2 - u, h / 2 - v, w / 2 + u, h / 2 + v))


def test_roi_from_pixels_and_crop(bin_frame):
    roi = bin_roi(bin_frame)
    assert roi.zmax == pytest.approx(1.21, abs=0.01)        # 箱底深度 1.2 m + 1 cm
    inside = roi.crop(bin_frame.points)
    assert len(inside) > 10000
    assert np.all(roi.mask(inside))
    assert not roi.mask(np.array([np.nan, 0, 1.0]))


def test_extract_part_from_photo(bin_frame):
    r = extract_part(bin_frame.points, bin_roi(bin_frame))
    size = (r.points.max(0) - r.points.min(0)) * 1000
    assert size[:2].max() == pytest.approx(80, abs=4) and size[:2].min() == pytest.approx(50, abs=4)
    assert r.points[:, 2].max() * 1000 == pytest.approx(18, abs=1.5)   # 板厚 6 + 凸台 12
    assert np.median(r.normals[:, 2]) > 0.9                             # 法向朝上


def test_extract_rotated_part_size():
    """工件在箱底转了一个角度：模型 X 轴应对齐工件长轴，尺寸还是 80 x 50。"""
    import open3d as o3d
    part = synth.plate_part().rotate(o3d.geometry.get_rotation_matrix_from_xyz((0, 0, 0.6)), center=(0, 0, 0))
    f = synth.render(synth.bin_meshes() + [part.translate((0.03, -0.02, 0))])
    r = extract_part(f.points, bin_roi(f))
    size = (r.points.max(0) - r.points.min(0)) * 1000
    assert size[0] == pytest.approx(80, abs=4) and size[1] == pytest.approx(50, abs=4)


def test_extract_part_empty_bin_fails():
    f = synth.render(synth.bin_meshes())
    with pytest.raises(ModelingError):
        extract_part(f.points, bin_roi(f))


def test_grasps_on_plain_plate():
    pts, nrm = sample(synth.plate_part())
    gs = generate_grasps(pts, nrm, GraspParams(diameter=0.03, max_count=6))
    assert gs, "平板上应该能找到抓取点"
    for g in gs:
        assert abs(abs(g.normal[2]) - 1) < 0.01                  # 只在上下两个大面上
        assert abs(g.position[0]) <= 0.04 - 0.015 + 0.002          # 圆盘不超出板边
        assert abs(g.position[1]) <= 0.025 - 0.015 + 0.002
    assert gs[0].score >= gs[-1].score


def test_grasps_avoid_boss():
    """凸台（直径 16 mm，位于 x=+20 mm）附近，上表面的抓取点电磁铁会撞上凸台，必须避开。"""
    pts, nrm = sample(synth.plate_part(boss=0.012), 30000)
    gs = generate_grasps(pts, nrm, GraspParams(diameter=0.03, max_count=10))
    top = [g for g in gs if g.normal[2] > 0.9 and g.position[2] < 0.01]
    for g in top:
        assert np.linalg.norm(g.position[:2] - [0.02, 0]) > 0.015 + 0.008 - 0.002


def test_grasps_too_small_for_magnet():
    pts, nrm = sample(synth.plate_part(size=(0.02, 0.02, 0.005)))
    assert generate_grasps(pts, nrm, GraspParams(diameter=0.03)) == []


def test_scene_grasps_on_part_not_floor(bin_frame):
    gs, _ = scene_grasps(bin_frame.points, bin_roi(bin_frame), GraspParams(diameter=0.03))
    assert gs
    # 箱底深度 1.2 m，板上表面深度 1.194 m：抓取点应在板上，不在箱底
    assert all(g.position[2] < 1.197 for g in gs)
    assert all(g.normal[2] < -0.9 for g in gs)                     # 朝相机


def test_snap_manual_grasp():
    """手动放的抓取点：吸到模型表面上，法向取局部表面；不检查平面度（靠近凸台、边缘也照样保留）。"""
    from vision.grasp import Grasp, snap_grasp
    pts, nrm = sample(synth.plate_part(boss=0.012), 30000)     # 80×50×6 板，凸台在 x=+20 mm
    top = 0.006                                                 # 板上表面高度
    g = snap_grasp(pts, nrm, [-0.02, 0.0, top + 0.004], GraspParams(diameter=0.03))
    assert g.manual
    assert g.position[2] == pytest.approx(top, abs=0.0005)      # 离表面 4 mm 也会吸到表面上
    assert g.position[0] == pytest.approx(-0.02, abs=0.001)     # 水平位置不变
    assert g.normal[2] > 0.99
    edge = snap_grasp(pts, nrm, [-0.035, 0.0, top], GraspParams(diameter=0.03))
    assert edge.position[0] == pytest.approx(-0.035, abs=0.001) and edge.normal[2] > 0.99
    assert Grasp.from_dict(edge.to_dict()).manual                # 保存再读回，手动标记还在
