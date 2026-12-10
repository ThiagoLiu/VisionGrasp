"""点云示意摆放（vision/calib.py）、识别结果 → 抓取位姿（vision/pick.py）、识别结果同步。"""
import numpy as np
import pytest

from app import config
from app.config import cfg
from robot.kinematics import rpy_to_matrix
from vision import calib, parts, pick
from vision.grasp import Grasp
from vision.matching import base
from vision.matching.base import Match


@pytest.fixture
def no_save(monkeypatch):
    """不写 local.yaml，测完恢复内存里的配置。"""
    monkeypatch.setattr(calib, "save_local", lambda changes: config._merge(cfg, changes))
    old = cfg["camera"].get("mount")
    yield
    cfg["camera"]["mount"] = old


def test_mount_and_camera_to_base(no_save):
    calls = []
    calib.on_change(lambda: calls.append(1))
    calib.set_mount([0.1, 0.2, 1.5], [180, 0, 90])
    T = calib.camera_to_base()
    assert np.allclose(T[:3, 3], [0.1, 0.2, 1.5])
    assert np.allclose(T[:3, :3], rpy_to_matrix(np.radians([180, 0, 90])))
    assert T[2, 2] == pytest.approx(-1.0)              # 镜头朝下：相机 Z 轴朝下
    assert calls


def test_fit_to_bin(no_save):
    """箱底拍在相机前 1.4 m：对到料框后，箱底中心落在 3D 料框底面中心。"""
    calib.set_mount([0, 0, 1.0], [180, 0, 0], save=False)
    x, y = np.meshgrid(np.arange(-0.2, 0.2, 0.004), np.arange(-0.15, 0.15, 0.004))
    floor = np.c_[x.ravel() + 0.05, y.ravel() - 0.03, np.full(x.size, 1.4)]
    xyz = calib.fit_to_bin(floor)
    calib.set_mount(xyz, [180, 0, 0], save=False)
    T = calib.camera_to_base()
    c = T[:3, :3] @ np.array([0.05, -0.03, 1.4]) + T[:3, 3]
    assert np.allclose(c, calib.bin_floor_center(), atol=0.005)


def test_targets_from_grasps(tmp_path, monkeypatch):
    monkeypatch.setattr(parts, "PARTS_DIR", tmp_path)
    (tmp_path / "p001").mkdir()
    # 工件坐标系里两个抓取点：一个朝上（法向 +Z），一个侧面（法向 +X，倾角 90°，不能抓）
    parts.save_grasps("p001", [Grasp(np.array([0.01, 0.02, 0.0]), np.array([0, 0, 1.0]), 0.9),
                               Grasp(np.array([0.05, 0.0, 0.0]), np.array([1.0, 0, 0]), 1.0)])
    pose = np.eye(4)
    pose[:3, 3] = [0.3, 0.1, 0.05]
    pose[:3, :3] = rpy_to_matrix([0, 0, np.radians(30)])
    axes = np.eye(3)
    m = Match(pose=pose, side="正", score=0.9, frame="camera", extra={"name": "A", "part_id": "p001", "axes": axes})
    lone = Match(pose=pose, side="反", score=0.8, frame="camera", extra={"name": "B"})
    ts = pick.targets([m, lone], np.eye(4), max_tilt_deg=40)
    assert ts[0].pose is not None and ts[0].label == "A正"
    assert np.allclose(ts[0].pose[:3, 3], pose[:3, :3] @ [0.01, 0.02, 0] + pose[:3, 3])
    assert np.allclose(ts[0].pose[:3, 2], [0, 0, 1])                 # Z = 法向
    assert np.allclose(ts[0].pose[:3, 0], pose[:3, 0])               # X = 工件长轴
    assert ts[1].pose is None and "工件库编号" in ts[1].reason


def test_publish_result():
    got = []
    base.on_result(lambda f, r: got.append((f, r)))
    base.publish("frame", [1, 2])
    assert got[-1] == ("frame", [1, 2]) and base.last_result() == ("frame", [1, 2])


def test_count_limits_targets(monkeypatch):
    """抓取数（matcher.count）限制输出几个抓取目标。"""
    monkeypatch.setitem(cfg.setdefault("matcher", {}), "count", 2)
    ms = [Match(pose=np.eye(4), side="正", score=0.9, frame="camera", extra={"name": "A"}) for _ in range(5)]
    assert [t.index for t in pick.targets(ms, np.eye(4))] == [1, 2]


def test_difficulty_prefers_open_flat_uncovered():
    easy, _ = pick.difficulty(0.08, 5, 1.0, 0.95, 2.0)
    near_wall, _ = pick.difficulty(0.005, 5, 1.0, 0.95, 2.0)
    tilted, _ = pick.difficulty(0.08, 35, 1.0, 0.95, 2.0)
    covered, note = pick.difficulty(0.08, 5, 0.4, 0.95, 2.0)
    assert easy < min(near_wall, tilted, covered)
    assert near_wall > tilted            # 靠框壁最要紧（权重 40）
    assert 0 <= easy <= 100 and "露出 40%" in note
