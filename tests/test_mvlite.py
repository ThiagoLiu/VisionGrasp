"""MVlite（gRPC）客户端的测试：用假的 MVlite 服务端（sim/fake_mvlite.py），不需要 MVlite。"""
import numpy as np
import pytest

from robot.kinematics import rpy_to_matrix
from sim.fake_mvlite import CHUNK, FakeMVlite, part_msg
from vision.camera.base import Frame
from vision.matching.base import MatchError
from vision.matching.mvlite import MVliteMatcher


def _pose(xyz, rpy_deg=(0, 0, 0)):
    t = np.eye(4)
    t[:3, :3] = rpy_to_matrix(np.radians(rpy_deg))
    t[:3, 3] = xyz
    return t


def _frame(h=300, w=400):
    """有序点云（点数大于一条消息的上限，要分块发），带 2D 图和一些无效点。"""
    yy, xx = np.mgrid[0:h, 0:w]
    pts = np.dstack([(xx - w / 2) * 0.001, (yy - h / 2) * 0.001, np.full((h, w), 1.2)]).astype(np.float32)
    pts[:10, :10] = np.nan
    color = np.zeros((h, w, 3), np.uint8)
    color[:, :, 1] = 200
    return Frame(color=color, points=pts)


@pytest.fixture
def server():
    f = _frame()
    g1, g2 = _pose([0.01, 0, 1.19], (180, 0, 0)), _pose([0.03, 0, 1.19], (180, 0, 0))
    parts = [part_msg("A", "正", 0.9, _pose([0.02, 0, 1.19]), [g1, g2], points=np.zeros((5, 3)), visible=0.8),
             part_msg("B", "反", 0.7, _pose([-0.05, 0, 1.19]), [])]
    s = FakeMVlite(f, parts)
    yield s
    s.close()


def test_detect_returns_cloud_and_grasps(server):
    m = MVliteMatcher(port=server.port)
    try:
        assert m.ping().startswith("FakeMVlite")
        res = m.match()
    finally:
        m.close()
    f = m.frame
    assert f.points.shape == (300, 400, 3)                 # 分块发的点云拼回来、按宽高还原成有序点云
    assert 300 * 400 > CHUNK
    assert np.isnan(f.points[0, 0]).all() and np.allclose(f.points[150, 200], [0, 0, 1.2])
    assert f.color is not None and f.color.shape == (300, 400, 3)
    assert [r.extra["name"] + r.side for r in res] == ["A正", "B反"]
    a = res[0]
    assert a.frame == "camera" and a.score == pytest.approx(0.9)
    assert np.allclose(a.pose[:3, 3], [0.02, 0, 1.19])
    assert len(a.extra["grasps"]) == 2 and np.allclose(a.extra["grasps"][1][:3, 3], [0.03, 0, 1.19])
    assert a.extra["points"].shape == (5, 3) and a.extra["visible"] == pytest.approx(0.8)
    assert server.requests[-1].max_parts == 5               # 主界面“抓取数”（默认 5）传给 MVlite


def test_grasps_become_targets(server):
    """MVlite 给的抓取点直接成为轨迹规划的抓取位姿（换算到基座坐标系），没给抓取点的工件不抓。"""
    from vision import pick
    m = MVliteMatcher(port=server.port)
    try:
        res = m.match()
    finally:
        m.close()
    cam = _pose([0.5, 0, 1.5], (180, 0, 0))                # 相机朝下装在 1.5 m 高处
    tgs = pick.targets(res, cam)
    assert tgs[0].pose is not None and len(tgs[0].poses) == 2
    assert np.allclose(tgs[0].pose, cam @ res[0].extra["grasps"][0])
    assert tgs[0].tilt_deg < 1                               # 抓取点 Z 朝相机 → 换到基座是竖直向上
    assert tgs[1].pose is None and "没有给" in tgs[1].reason


def test_error_reply_and_unreachable(server):
    server.error = (3, "相机没连上")
    m = MVliteMatcher(port=server.port)
    with pytest.raises(MatchError, match="相机没连上"):
        m.match()
    m.close()
    bad = MVliteMatcher(port=1, timeout_s=2)
    with pytest.raises(MatchError, match="连不上 MVlite"):
        bad.match()
    bad.close()


def test_unorganized_cloud_and_base_frame():
    """无序点云（宽高给 0）→ (1, N, 3)；位姿在基座坐标系时 Match.frame = "base"，抓取点原样当基座位姿用。"""
    from vision import pick
    pts = np.random.default_rng(0).uniform(-0.1, 0.1, (1000, 3)).astype(np.float32)
    g = _pose([0.4, 0.1, 0.05], (0, 0, 30))                 # 基座坐标系：Z 朝上
    s = FakeMVlite(Frame(points=pts.reshape(1, -1, 3)), [part_msg("A", "", 0.8, np.eye(4), [g])], frame_name="base")
    m = MVliteMatcher(port=s.port)
    try:
        res = m.match()
    finally:
        m.close()
        s.close()
    assert m.frame.points.shape == (1, 1000, 3) and m.frame.color is None
    assert res[0].frame == "base"
    tg = pick.targets(res, _pose([9, 9, 9]))[0]             # 相机位置不影响基座坐标系的抓取点
    assert np.allclose(tg.pose, g)
