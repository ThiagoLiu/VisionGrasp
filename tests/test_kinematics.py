"""运动学单元测试：正逆解互相验证、位姿格式转换互逆。"""
import numpy as np
import pytest

from robot import kinematics as kin

RNG = np.random.default_rng(0)


def test_zero_pose_reach():
    """零位时手臂水平伸出，法兰离基座轴线的水平距离应接近 a2 + a3 = 1.672 m。"""
    t = kin.fk(np.zeros(6))
    horizontal = np.hypot(t[0, 3], t[1, 3])
    assert 1.5 < horizontal < 1.9


@pytest.mark.parametrize("seed", range(20))
def test_ik_roundtrip(seed):
    """随机关节角 → 正解 → 逆解（种子加扰动）→ 正解，位姿应一致。"""
    rng = np.random.default_rng(seed)
    q = rng.uniform(-2.5, 2.5, 6)
    q[2] = rng.uniform(0.3, 2.5)  # 避开肘部伸直的奇异位置
    target = kin.fk(q)
    q_sol = kin.ik(target, q + rng.normal(0, 0.1, 6))
    assert q_sol is not None
    np.testing.assert_allclose(kin.fk(q_sol), target, atol=1e-4)


def test_ik_unreachable():
    """3 米外的点超出臂展，逆解应返回 None。"""
    target = np.eye(4)
    target[:3, 3] = [3.0, 0, 0.5]
    assert kin.ik(target, np.zeros(6)) is None


def test_tool_offset():
    """带工具偏移的正解 = 法兰正解 × 工具变换。"""
    tool = np.eye(4)
    tool[2, 3] = 0.15
    q = RNG.uniform(-1, 1, 6)
    np.testing.assert_allclose(kin.fk(q, tool), kin.fk(q) @ tool)


@pytest.mark.parametrize("fmt", ["rpy", "rotvec"])
def test_pose6_roundtrip(fmt):
    for _ in range(50):
        p = list(RNG.uniform(-1, 1, 3)) + list(RNG.uniform(-3, 3, 3))
        t = kin.pose6_to_matrix(p, fmt)
        t2 = kin.pose6_to_matrix(kin.matrix_to_pose6(t, fmt), fmt)
        np.testing.assert_allclose(t, t2, atol=1e-9)


def test_rotvec_180deg():
    r = kin.rotvec_to_matrix([np.pi, 0, 0])
    np.testing.assert_allclose(kin.rotvec_to_matrix(kin.matrix_to_rotvec(r)), r, atol=1e-9)


def test_model_error():
    q = [0.3, -1.2, 1.4, -0.8, -1.5, 0.6]
    tcp = kin.matrix_to_pose6(kin.fk(q))
    dp, dr = kin.model_error(q, tcp)
    assert dp < 1e-6 and dr < 1e-4
    tcp[0] += 0.002                                   # 控制器报的位置差 2 mm
    assert abs(kin.model_error(q, tcp)[0] - 2.0) < 1e-6
