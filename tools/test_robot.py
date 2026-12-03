"""机械臂通讯单独测试工具（不用启动主程序）。

用法（在项目根目录、激活 .venv 后运行）:
    python tools/test_robot.py --host 192.168.1.200 info          只读：控制器版本、模式、是否远程
    python tools/test_robot.py --host 192.168.1.200 watch -t 10   只读：连续打印关节角、TCP、IO 10 秒
    python tools/test_robot.py --host 192.168.1.200 fk -t 10      只读：核对运动学模型（示教器工具坐标设为 0，边点动边看）
    python tools/test_robot.py --host 192.168.1.200 power         上电并松抱闸
    python tools/test_robot.py --host 192.168.1.200 do 0 1        控制柜 DO0 置 1（--tool 表示末端 DO）
    python tools/test_robot.py --host 192.168.1.200 jog 6 5       第 6 关节转 +5 度（会真的动！需确认）

加 --fake 表示在本机启动假控制器并连它（不需要真机，用来检查程序本身）。
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from robot import kinematics as kin  # noqa: E402
from robot.base import ROBOT_MODES, SAFETY_MODES  # noqa: E402
from robot.elite.dashboard import DashboardClient  # noqa: E402
from robot.elite.robot import EliteRobot  # noqa: E402


def fmt_deg(q) -> str:
    return " ".join(f"{math.degrees(v):8.2f}" for v in q)


def cmd_info(host: str) -> None:
    d = DashboardClient(host)
    d.connect()
    print("连通测试:", "正常" if d.echo() else "异常")
    print("控制器版本:", d.version())
    print("机器人模式:", d.robot_mode())
    print("安全状态:", d.safety_mode())
    print("远程控制模式:", "是" if d.is_remote() else "否（运动指令需要远程模式）")
    d.close()


def cmd_watch(robot: EliteRobot, seconds: float) -> None:
    print("关节角(度) J1~J6                                       | TCP(mm, 度)                    | 模式 / 安全 / DO")
    end = time.time() + seconds
    while time.time() < end:
        s = robot.state()
        tcp = [v * 1000 for v in s.tcp[:3]] + [math.degrees(v) for v in s.tcp[3:]]
        print(f"{fmt_deg(s.q)} | {' '.join(f'{v:7.1f}' for v in tcp)} | "
              f"{ROBOT_MODES.get(s.robot_mode, s.robot_mode)} / {SAFETY_MODES.get(s.safety_mode, s.safety_mode)}"
              f" / {s.digital_out:#06x}")
        time.sleep(0.2)


def cmd_fk(robot: EliteRobot, seconds: float) -> None:
    """核对运动学模型：我们算的法兰位姿 vs 控制器报的 TCP 位姿。"""
    print("示教器上工具坐标（TCP）要设为 0。可以在示教器上点动机械臂，换几个姿态看误差。")
    print("关节角(度) J1~J6                                       | 控制器 TCP(mm)          | 我们算的(mm)            | 位置差 mm / 姿态差 °")
    worst = (0.0, 0.0)
    end = time.time() + seconds
    while time.time() < end:
        s = robot.state()
        ours = kin.fk(s.q)[:3, 3] * 1000
        dp, dr = kin.model_error(s.q, s.tcp)
        worst = (max(worst[0], dp), max(worst[1], dr))
        print(f"{fmt_deg(s.q)} | {' '.join(f'{v * 1000:7.1f}' for v in s.tcp[:3])} | "
              f"{' '.join(f'{v:7.1f}' for v in ours)} | {dp:6.2f} / {dr:5.2f}")
        time.sleep(0.5)
    ok = worst[0] < 1 and worst[1] < 0.1
    print(f"最大误差：位置 {worst[0]:.2f} mm，姿态 {worst[1]:.3f}°  →  "
          + ("模型正确" if ok else "偏差偏大：先确认示教器工具坐标为 0；仍然偏大请把这段输出发给开发"))


def confirm(msg: str, yes: bool) -> bool:
    if yes:
        return True
    return input(f"{msg} 输入 y 确认: ").strip().lower() == "y"


def main() -> None:
    ap = argparse.ArgumentParser(description="艾利特机械臂通讯测试")
    ap.add_argument("--host", default="127.0.0.1", help="机械臂 IP")
    ap.add_argument("--fake", action="store_true", help="启动本机假控制器（无真机时自检用）")
    ap.add_argument("-y", "--yes", action="store_true", help="运动类命令不再询问确认")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("info", help="查询控制器信息（只读）")
    w = sub.add_parser("watch", help="连续打印实时状态（只读）")
    w.add_argument("-t", type=float, default=10, help="持续秒数")
    f = sub.add_parser("fk", help="核对运动学模型（只读）")
    f.add_argument("-t", type=float, default=10, help="持续秒数")
    sub.add_parser("power", help="上电并松抱闸")
    p = sub.add_parser("do", help="设置数字输出")
    p.add_argument("index", type=int)
    p.add_argument("value", type=int, choices=[0, 1])
    p.add_argument("--tool", action="store_true", help="末端 DO")
    j = sub.add_parser("jog", help="单个关节小角度运动")
    j.add_argument("joint", type=int, choices=range(1, 7), help="关节号 1~6")
    j.add_argument("deg", type=float, help="转动角度（度），限制在 ±10 度内")
    args = ap.parse_args()

    fake = None
    if args.fake:
        from sim.fake_elite import FakeElite
        fake = FakeElite().start()
        args.host = "127.0.0.1"
        time.sleep(0.2)

    if args.cmd == "info":
        cmd_info(args.host)
        return

    robot = EliteRobot(args.host)
    robot.connect()   # 内部会等到第一包 RTSI 数据
    try:
        if args.cmd == "watch":
            cmd_watch(robot, args.t)
        elif args.cmd == "fk":
            cmd_fk(robot, args.t)
        elif args.cmd == "power":
            robot.power_on()
            print("已上电并松开抱闸")
        elif args.cmd == "do":
            if confirm(f"将设置{'末端' if args.tool else '控制柜'} DO{args.index} = {args.value}。", args.yes):
                robot.set_do(args.index, bool(args.value), tool=args.tool)
                time.sleep(0.3)
                print(f"当前 DO 位: {robot.state().digital_out:#06x}")
        elif args.cmd == "jog":
            if abs(args.deg) > 10:
                sys.exit("为安全起见，单次只允许 ±10 度")
            q = list(robot.state().q)
            print("当前关节角:", fmt_deg(q))
            q[args.joint - 1] += math.radians(args.deg)
            if confirm(f"机械臂第 {args.joint} 关节将转动 {args.deg} 度（慢速），请确认周围安全。", args.yes):
                robot.move_joint(q, speed=0.2, acc=0.5)
                ok = robot.wait_done(30)
                print("运动完成" if ok else "运动未完成（超时或保护停止）")
                print("当前关节角:", fmt_deg(robot.state().q))
    finally:
        robot.disconnect()
        if fake:
            fake.stop()


if __name__ == "__main__":
    main()
