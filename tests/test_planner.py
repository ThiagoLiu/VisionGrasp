"""轨迹规划：能规划出完整的抓放轨迹，路点和路点之间都不碰撞，直线段是直的，会撞时用 RRT-Connect 绕过去。"""
import numpy as np
import pytest

from robot import kinematics as kin
from robot import planner as P
from robot.collision import CollisionChecker

SCENE = {"table_size": [2.3, 1.4, 0.7], "robot_on_table_xy": [-0.6, 0.0],
         "second_robot": {"show": True, "xy_on_table": [0.6, 0.0], "joints_deg": [0, -90, 0, -90, 0, 0]},
         "bin": {"show": True, "center_xy": [-0.8, 0.0], "top_z": 0.0, "size": [0.4, 0.6, 0.28], "wall": 0.01},
         "place": {"show": True, "xyz": [0.3, -0.45, 0.10], "rpy_deg": [0, 0, 0], "stand_size": [0.2, 0.2]}}
COL = {"tool_length_m": 0.25, "tool_radius_m": 0.05}
HOME = np.radians(P.HOME_DEG)


def make(obstacles=(), scene=SCENE):
    chk = CollisionChecker(scene, {**COL, "obstacles": list(obstacles)})
    return P.Planner(chk, scene, {}), chk


def pose(x, y, z, rx=0, ry=0, rz=0):
    """6D 抓取位姿：位置（米）+ RPY（度）。"""
    return kin.pose6_to_matrix([x, y, z, *np.radians([rx, ry, rz])], "rpy")


def tip(q, chk):
    return kin.fk(q) @ P._tool(chk.tool_len)


def released_frame(plan, grasp, chk):
    """工件刚性跟着电磁铁走：松开时抓取坐标系到了哪里。"""
    q_g = [w.q for w in plan.points if w.action == "吸合"][0]
    q_p = [w.q for w in plan.points if w.action == "释放"][0]
    return tip(q_p, chk) @ np.linalg.inv(tip(q_g, chk)) @ grasp


def check_plan(plan, pl, chk):
    seq = [plan.q_start] + [w.q for w in plan.points]
    for a, w in zip(seq[:-1], plan.points):
        assert kin.within_limits(w.q)
        if w.linear:
            assert chk.is_free(w.q, pl.tip_free)
        else:
            assert chk.path_free(a, w.q), w.seg
    # 每段直线运动的末端轨迹是直线
    tips = plan.tip_positions(chk.tool_len)
    for seg in ("下降抓取", "下降放置"):
        idx = [i for i, w in enumerate(plan.points) if w.seg == seg]
        pts = tips[[idx[0] - 1] + idx]
        d = pts[-1] - pts[0]
        off = np.linalg.norm(np.cross(pts - pts[0], d / np.linalg.norm(d)), axis=1)
        assert off.max() < 0.002, seg


def test_plan_pick():
    pl, chk = make()
    g = pose(-0.85, 0.12, -0.24, 6, -4, 35)
    p = g[:3, 3]
    plan = pl.plan_pick(HOME, g)
    check_plan(plan, pl, chk)
    segs = [w.seg for w in plan.points]
    assert segs[0] == "去料框上方" and segs[-1] == "离开"
    grasp = [w for w in plan.points if w.action == "吸合"][0]
    tip = (kin.fk(grasp.q) @ P._tool(chk.tool_len))[:3, 3]
    assert np.linalg.norm(tip - p) < 0.002                     # 正好到抓取点
    assert [w.action for w in plan.points if w.action] == ["吸合", "释放"]
    # 同样的输入，同样的结果
    plan2 = make()[0].plan_pick(HOME, g)
    assert all(np.allclose(a.q, b.q) for a, b in zip(plan.points, plan2.points))


def test_rrt_detour():
    """机械臂转去放置位的路上立一根柱子：直连会撞，要用 RRT-Connect 绕过去。"""
    pillar = {"name": "立柱", "bounds": [-0.50, -0.40, -0.62, -0.52, 0.0, 0.9]}
    pl, chk = make([pillar])
    plan = pl.plan_pick(HOME, pose(-0.8, 0.05, -0.24))
    assert any("RRT-Connect" in s for s in plan.info)
    check_plan(plan, pl, chk)


def test_unreachable():
    pl, _ = make()
    with pytest.raises(P.PlanError):
        pl.plan_pick(HOME, pose(-0.62, 0.0, -0.24, 0, 70, 0))   # 贴着框壁、朝框壁倾斜很大


def test_program():
    pl, chk = make()
    plan = pl.plan_pick(HOME, pose(-0.8, 0.0, -0.24))
    lines = P.to_program(plan, {"magnet_do": 0, "magnet_on_tool": True}, 1.0, 2.0, 0.25, 0.05)
    assert sum(ln.startswith("movel") for ln in lines) == 4      # 下降抓取、提起、下降放置、离开各一条
    assert "set_tool_digital(0, True)" in lines and "set_tool_digital(0, False)" in lines
    assert lines[-1].startswith("movel")


@pytest.mark.parametrize("g", [pose(-0.85, 0.12, -0.24, 6, -4, 35), pose(-0.75, -0.15, -0.20, -10, 8, -120),
                               pose(-0.80, 0.00, -0.25, 0, 0, 170)])
def test_place_aligned(g):
    """6D：不管抓的时候工件朝哪个方向，放下时抓取坐标系都正好落在放置位姿上（位置和绕 Z 的转角都对）。"""
    pl, chk = make()
    plan = pl.plan_pick(HOME, g)
    got, want = released_frame(plan, g, chk), pl.place_pose()
    assert np.linalg.norm(got[:3, 3] - want[:3, 3]) < 0.002
    c = (np.trace(got[:3, :3].T @ want[:3, :3]) - 1) / 2
    assert np.degrees(np.arccos(np.clip(c, -1, 1))) < 0.5


def test_place_yaw_free():
    """yaw_free：只要求放置位置和法向，J6 和抓取时一样（不额外转）。"""
    scene = {**SCENE, "place": {**SCENE["place"], "yaw_free": True}}
    pl, chk = make(scene=scene)
    g = pose(-0.85, 0.12, -0.24, 0, 0, 120)
    plan = pl.plan_pick(HOME, g)
    q_g = [w.q for w in plan.points if w.action == "吸合"][0]
    q_p = [w.q for w in plan.points if w.action == "释放"][0]
    assert abs(q_g[5] - q_p[5]) < 1e-6
    got, want = released_frame(plan, g, chk), pl.place_pose()
    assert np.linalg.norm(got[:3, 3] - want[:3, 3]) < 0.002
    assert got[:3, 2] @ want[:3, 2] > 0.9999            # 法向对上
