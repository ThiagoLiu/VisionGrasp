"""机械臂通讯测试：用本机假控制器（sim/fake_elite.py）验证三个通道的收发。

注意：假控制器是按我们对协议的理解写的，这里通过只能说明代码自洽；真机上的验证用 tools/test_robot.py。
"""
import math
import time

import pytest

from robot.elite.dashboard import DashboardClient
from robot.elite.robot import EliteRobot
from robot.elite.rtsi import Recipe, RtsiError
from sim.fake_elite import FakeElite

PORTS = (39999, 31001, 31004)  # 避开真实端口，防止和其他程序冲突


@pytest.fixture(scope="module")
def fake():
    f = FakeElite(ports=PORTS).start()
    time.sleep(0.2)
    yield f
    f.stop()


@pytest.fixture
def robot(fake):
    r = EliteRobot("127.0.0.1")
    r.dashboard.port, r.script.port, r.rtsi.port = PORTS
    r.connect()
    time.sleep(0.2)
    yield r
    r.disconnect()


def test_recipe_pack_unpack():
    rec = Recipe(["a", "b", "c"], 3, ["DOUBLE", "VECTOR6D", "UINT8"])
    data = rec.pack({"a": 1.5, "b": [1, 2, 3, 4, 5, 6], "c": 7})
    assert data[0] == 3
    assert rec.unpack(data[1:]) == {"a": 1.5, "b": [1, 2, 3, 4, 5, 6], "c": 7}


def test_recipe_not_found():
    with pytest.raises(RtsiError):
        Recipe(["xx"], 1, ["NOT_FOUND"])


def test_dashboard(fake):
    d = DashboardClient("127.0.0.1", PORTS[0])
    d.connect()
    assert d.echo()
    assert d.is_remote()
    d.power_on(timeout=5)
    assert d.robot_mode() == "RUNNING"
    d.close()


def test_state_stream(robot):
    s = robot.state()
    assert s.connected
    assert len(s.q) == 6 and len(s.tcp) == 6


def test_move_and_wait(robot):
    q = list(robot.state().q)
    q[5] += math.radians(10)
    robot.move_joint(q, speed=1.0)
    assert robot.wait_done(10)
    assert abs(robot.state().q[5] - q[5]) < 1e-3


def test_set_do(robot):
    robot.set_do(3, True)
    time.sleep(0.2)
    assert robot.state().do(3)
    robot.set_do(3, False)
    time.sleep(0.2)
    assert not robot.state().do(3)


def test_auto_reconnect(monkeypatch):
    """断线（假控制器关掉）→ 报警、状态“断开”；控制器恢复 → 自动重连，能继续运动。"""
    import app.devices as dev
    from core.alarms import alarms
    ports = (39998, 31002, 31005)

    def make():
        r = EliteRobot("127.0.0.1")
        r.dashboard.port, r.script.port, r.rtsi.port = ports
        return r

    def wait(cond, timeout):
        end = time.time() + timeout
        while time.time() < end and not cond():
            time.sleep(0.1)
        return cond()

    monkeypatch.setattr(dev, "make_robot", make)
    monkeypatch.setattr(dev, "RECONNECT_S", 0.5)
    alarms.reset()
    d = dev.Devices()
    f = FakeElite(ports=ports).start()
    d.connect("robot")
    assert wait(lambda: d.status["robot"] == "已连接", 5)
    f.stop()
    assert wait(lambda: d.status["robot"].startswith("断开"), 8)
    assert "E301" in alarms.active
    f = FakeElite(ports=ports).start()
    try:
        assert wait(lambda: d.status["robot"] == "已连接", 10)
        r = d.robot
        r.power_on()
        q = list(r.state().q)
        q[5] += 0.05
        r.move_joint(q, speed=1.0)
        assert r.wait_done(5)
    finally:
        d.status["robot"] = "未连接"        # 让后台断线检测不再管它
        d.robot.disconnect()
        f.stop()
        alarms.reset()


def test_stop_does_not_hang(robot):
    """点“停止”或急停后脚本被停掉，完成标志永远不来：wait_done 不能一直等（以前会等到超时，界面卡在执行中）。"""
    import threading
    q = list(robot.state().q)
    q[0] += 1.5                                     # 慢速大动作，保证还没走完
    robot.move_joint(q, speed=0.1)
    time.sleep(0.3)
    cancel = threading.Event()
    cancel.set()
    t = time.time()
    assert not robot.wait_done(60, cancel=cancel)   # 点了停止：马上返回
    assert time.time() - t < 0.5
    robot.stop()                                    # stopj：机械臂停下，完成标志不会来
    t = time.time()
    assert not robot.wait_done(60)                  # 停住不动超过 3 秒就返回
    assert time.time() - t < 5
