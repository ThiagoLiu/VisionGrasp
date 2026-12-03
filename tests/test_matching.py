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
    with pytest.raises(MatchError, match="开发中"):
        own.match()
    with pytest.raises(MatchError):
        base.create("xxx")
