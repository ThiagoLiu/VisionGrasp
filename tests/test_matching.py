"""识别接口和 Mech-Vision 标准接口客户端的测试（用假的 Mech-Vision 服务端，不需要 Mech-Vision）。"""
import numpy as np
import pytest

from robot.kinematics import rpy_to_matrix
from sim.fake_mechvision import FakeMechVision
from vision.matching import base
from vision.matching.base import MatchError
from vision.matching.mechvision import MechVisionMatcher, flip_x, pose_from_mm_deg


@pytest.fixture
def fake():
    s = FakeMechVision()
    yield s
    s.close()


def client(fake, **kw):
    return MechVisionMatcher(port=fake.port, timeout=3, **kw)


def test_pose_conversion():
    t = pose_from_mm_deg([500, 100, 50, 180, 0, 30])
    assert np.allclose(t[:3, 3], [0.5, 0.1, 0.05])
    assert np.allclose(t[:3, :3], rpy_to_matrix(np.radians([180, 0, 30])))
    # 转 180° 两次回到原样；Mech-Vision 发的是 Z 轴朝下的抓取位姿，转回来工件 Z 轴朝上
    assert np.allclose(flip_x(flip_x(t)), t)
    assert flip_x(t)[2, 2] == pytest.approx(1.0)


def test_match_returns_all_poses(fake):
    m = client(fake)
    res = m.match()
    assert [r.side for r in res] == ["正", "反", "正"]
    assert [r.label for r in res] == [1, 2, 1]
    assert np.allclose(res[0].pose[:3, 3], [0.5, 0.1, 0.05])
    assert res[0].frame == "base"
    assert fake.received[:2] == ["101,1,0,0", "102,1"]
    m.close()


def test_match_many_poses_in_several_packets(fake):
    fake.poses = [(i, 0, 0, 180, 0, 0, 1) for i in range(45)]
    fake.max_per_send = 20
    res = client(fake).match()
    assert len(res) == 45
    assert fake.received.count("102,1") == 3            # 20 + 20 + 5


def test_empty_bin_is_not_an_error(fake):
    fake.poses = []
    assert client(fake).match() == []


def test_error_codes_are_explained(fake):
    fake.error_on_run = 1023
    with pytest.raises(MatchError, match="连接相机失败"):
        client(fake).match()
    fake.error_on_run = 0
    with pytest.raises(MatchError, match="工程编号不存在"):
        client(fake, project=2).match()


def test_switch_recipe(fake):
    client(fake).set_recipe(3)
    assert fake.recipe == 3


def test_cannot_connect():
    with pytest.raises(MatchError, match="连不上"):
        MechVisionMatcher(port=1, timeout=1).match()


def test_create_backends():
    assert base.create("mechvision").needs_frame is False
    own = base.create("own")
    with pytest.raises(MatchError, match="要先拍照"):
        own.match()
    with pytest.raises(MatchError):
        base.create("xxx")


# ---------------------------------------------------------------- 自研识别（合成场景，不需要真实数据）
def _plate(mirror: bool = False) -> np.ndarray:
    """一块 L 形钣金（单位米，1 mm 一个点）：长 160、宽 60，一端多出一个 40×30 的耳朵，开两个孔。
    mirror=True 是它的反面（左右镜像），耳朵和孔换到另一边，整体轮廓几乎一样。"""
    x, y = np.meshgrid(np.arange(0, 0.160, 0.001), np.arange(0, 0.090, 0.001))
    p = np.c_[x.ravel(), y.ravel()]
    body = p[:, 1] < 0.060
    ear = (p[:, 1] >= 0.060) & (p[:, 0] < 0.040)
    hole1 = np.linalg.norm(p - [0.120, 0.030], axis=1) < 0.008
    hole2 = np.linalg.norm(p - [0.020, 0.075], axis=1) < 0.006
    p = p[(body | ear) & ~hole1 & ~hole2]
    if mirror:
        p[:, 0] = 0.160 - p[:, 0]
    # 中间压一道 8 mm 高的圆弧筋，让工件有 3D 形状
    z = 0.008 * np.exp(-((p[:, 1] - 0.030) / 0.008) ** 2)
    return np.c_[p, z]


def _scene(parts_poses) -> np.ndarray:
    """相机在原点朝 +Z 看，箱底在 Z = 1.4 m；工件放在箱底上（工件 Z 朝相机 = 相机 -Z）。"""
    fx, fy = np.meshgrid(np.arange(-0.30, 0.30, 0.0015), np.arange(-0.25, 0.25, 0.0015))
    floor = np.c_[fx.ravel(), fy.ravel(), np.full(fx.size, 1.4)]
    pts = [floor]
    for pts_model, (x, y, yaw) in parts_poses:
        c, s = np.cos(yaw), np.sin(yaw)
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.diag([1.0, -1.0, -1.0])   # 翻过来，面朝相机
        q = pts_model @ R.T + [x, y, 1.4 - 0.005]      # 板厚 5 mm
        keep = ~((floor[:, 0] > q[:, 0].min()) & (floor[:, 0] < q[:, 0].max())
                 & (floor[:, 1] > q[:, 1].min()) & (floor[:, 1] < q[:, 1].max()))
        pts[0] = pts[0][keep]          # 工件下面的箱底拍不到
        floor = pts[0]
        pts.append(q)
    return np.vstack(pts)


def test_own_matching_finds_parts_and_sides():
    from vision.matching import geometric as geo
    from vision.matching.own import split_name
    assert split_name("A正") == ("A", "正") and split_name("支架") == ("支架", "")
    front, back = _plate(), _plate(mirror=True)
    models = [geo.Model.from_points("L", "正", front), geo.Model.from_points("L", "反", back)]
    scene = _scene([(front, (-0.15, -0.10, 0.3)), (back, (0.08, -0.08, 1.2)), (front, (-0.05, 0.10, 2.5))])
    dets = geo.match_scene(scene, models, max_height=0.06)
    assert len(dets) == 3
    found = sorted((round(float(d.center[0]), 1), d.model.side) for d in dets)
    assert [s for _, s in found] == ["正", "正", "反"] or [s for _, s in found] == ["正", "反", "正"]
    for d in dets:
        assert d.score > 0.8
        other = [v for k, v in d.tried.items() if not k.endswith(d.model.side)]
        assert d.score - max(other) > 0.1          # 正反面分得开
    # 去重：同一个结果放两遍只留一个
    assert len(geo.dedupe(dets + dets)) == 3


def test_facets_split_stacked_plates():
    """叠在一起的两块板（上面那块斜搭着、高 4 mm）按表面连续性分成两块面片；距离聚类会连成一团。"""
    from vision.matching import geometric as geo
    x, y = np.meshgrid(np.arange(0, 0.12, 0.001), np.arange(0, 0.05, 0.001))
    low = np.c_[x.ravel(), y.ravel(), np.full(x.size, 1.40)]
    top = np.c_[x.ravel() + 0.06, y.ravel() + 0.02, 1.396 - 0.05 * x.ravel()]     # 压在上面，斜 3°
    keep = ~((low[:, 0] > 0.06) & (low[:, 1] > 0.02))                              # 被压住的部分拍不到
    pcd = geo._cloud(np.vstack([low[keep], top])).voxel_down_sample(geo.VOXEL)
    pcd.estimate_normals()
    pcd.orient_normals_towards_camera_location(np.zeros(3))
    big = [f for f in geo.surface_facets(pcd) if len(f) > 100]
    assert len(big) == 2


def test_match_scene_stops_at_max_results():
    from vision.matching import geometric as geo
    front, back = _plate(), _plate(mirror=True)
    models = [geo.Model.from_points("L", "正", front), geo.Model.from_points("L", "反", back)]
    scene = _scene([(front, (-0.15, -0.10, 0.3)), (back, (0.08, -0.08, 1.2)), (front, (-0.05, 0.10, 2.5))])
    dets = geo.match_scene(scene, models, max_height=0.06, max_results=1)
    assert 1 <= len(dets) < 3


def test_batch_icp_pulls_offset_poses_back():
    """查表的批量 ICP：几个偏了几毫米、转了几度的初始位姿，都能配回原位。"""
    from vision.matching import geometric as geo
    rng = np.random.default_rng(1)
    # 板中间凸起一个方块（四面竖墙），各方向都有约束
    xy = rng.uniform(-0.05, 0.05, (6000, 2))
    top = (np.abs(xy) < 0.02).all(1)
    pts = np.c_[xy, np.where(top, 1.49, 1.5)]
    nrm = np.tile([0, 0, -1.0], (len(pts), 1))
    for axis in (0, 1):
        for sgn in (-1, 1):
            w = np.zeros((400, 3))
            w[:, axis] = 0.02 * sgn
            w[:, 1 - axis] = rng.uniform(-0.02, 0.02, 400)
            w[:, 2] = rng.uniform(1.49, 1.5, 400)
            n = np.zeros((400, 3))
            n[:, axis] = sgn
            pts, nrm = np.r_[pts, w], np.r_[nrm, n]
    grid = geo._Grid(pts, nrm)
    src = pts[::5]
    c = np.array([0, 0, 1.5])
    Ts = []
    for dx, dy, deg in [(0.004, 0, 0), (0, -0.003, 3), (-0.003, 0.003, -4)]:
        T = np.eye(4)
        T[:3, :3] = rpy_to_matrix(np.radians([0, 0, deg]))
        T[:3, 3] = c - T[:3, :3] @ c + [dx, dy, 0]       # 绕方块中心转
        Ts.append(T)
    for T in geo._icp_batch(src, np.array(Ts), grid, c, iters=30, src_n=nrm[::5]):
        assert np.allclose(T[:3, :3], np.eye(3), atol=0.005)
        assert np.allclose(T[:3, 3], 0, atol=0.001)
