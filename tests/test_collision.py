"""碰撞检测：常用姿态安全，伸进柜子、折叠撞自己、撞另一台机械臂都能查出来。"""
import numpy as np

from robot.collision import CollisionChecker, _seg_seg_dist

SCENE = {"table_size": [2.3, 1.4, 0.7], "robot_on_table_xy": [-0.6, 0.0],
         "second_robot": {"show": True, "xy_on_table": [0.6, 0.0], "joints_deg": [0, -90, 0, -90, 0, 0]}}


def deg(*q):
    return np.radians(q)


def test_seg_seg_dist():
    p0, p1 = np.array([[0, 0, 0.0]]), np.array([[1, 0, 0.0]])
    assert np.isclose(_seg_seg_dist(p0, p1, np.array([[0.5, 1, 0.0]]), np.array([[0.5, 2, 0.0]]))[0], 1.0)
    assert np.isclose(_seg_seg_dist(p0, p1, np.array([[2, 0, 1.0]]), np.array([[3, 0, 1.0]]))[0], np.sqrt(2))
    # 平行线段
    assert np.isclose(_seg_seg_dist(p0, p1, np.array([[0, 0.3, 0.0]]), np.array([[1, 0.3, 0.0]]))[0], 0.3)


def test_safe_poses():
    c = CollisionChecker(SCENE, {})
    for q in ([0, -90, 90, -90, -90, 0], [0, -90, 0, -90, 0, 0], [0, 0, 0, 0, 0, 0], [90, -90, 0, -90, 0, 0]):
        assert c.check(deg(*q)) == [], q


def test_hits():
    c = CollisionChecker(SCENE, {})
    assert any(h.other == "柜子台面" for h in c.check(deg(0, 30, 0, -90, 0, 0)))      # 大臂往下压进柜子
    assert any(h.other == "另一台机械臂" for h in c.check(deg(180, 0, 0, -90, 0, 0)))  # 水平伸向右侧那台
    hits = c.check(deg(0, -90, 170, 0, 0, 0))                                          # 小臂折回来撞大臂
    assert any(h.link == 2 for h in hits)


def test_path_and_disable():
    c = CollisionChecker(SCENE, {})
    assert c.check_path(deg(0, -90, 90, -90, -90, 0), deg(90, -90, 90, -90, -90, 0)) is None
    q_hit, hits = c.check_path(deg(0, -90, 0, -90, 0, 0), deg(0, 30, 0, -90, 0, 0))
    assert hits and -90 < np.degrees(q_hit[1]) < 30          # 半路就撞上
    assert CollisionChecker(SCENE, {"enabled": False}).check(deg(0, 30, 0, -90, 0, 0)) == []


def test_obstacle():
    c = CollisionChecker(SCENE, {"obstacles": [{"name": "料框", "bounds": [-1.2, -0.8, -0.6, 0.2, 0.0, 0.5]}]})
    assert any(h.other == "料框" for h in c.check(deg(0, 0, 0, 0, 0, 0)))


def test_capsules_cover_link_meshes():
    """胶囊体要包住显示用的连杆网格（和官方碰撞网格同一外形），允许 3 mm 误差。"""
    import pyvista as pv
    from app.config import RESOURCE_DIR
    from robot.collision import LINK_CAPSULES
    for i in range(7):
        p = np.asarray(pv.read(str(RESOURCE_DIR / "robot" / f"link{i}.stl")).points, dtype=float)
        caps = [c for c in LINK_CAPSULES if c[0] == i]
        n = len(p)
        a = np.array([c[1] for c in caps], float)
        b = np.array([c[2] for c in caps], float)
        r = np.array([c[3] for c in caps])
        gap = np.min([_seg_seg_dist(p, p, np.repeat(a[k:k + 1], n, 0), np.repeat(b[k:k + 1], n, 0)) - r[k]
                      for k in range(len(caps))], axis=0)
        assert gap.max() < 0.003, (i, gap.max())


def test_joint_limits():
    from robot import kinematics as kin
    assert kin.within_limits(deg(300, -300, 179, 0, 0, 0))
    assert not kin.within_limits(deg(0, 0, 181, 0, 0, 0))       # 官方限位：J3 ±180°
    assert not kin.within_limits(deg(361, 0, 0, 0, 0, 0))
