"""相机单独测试工具（不用启动主程序）。

用法（在项目根目录、激活 .venv 后运行）:
    python tools/test_camera.py list                         搜索局域网内的 Mech-Eye 相机
    python tools/test_camera.py --ip 192.168.1.100 info      相机型号、序列号、固件、内参、参数组
    python tools/test_camera.py --ip 192.168.1.100 capture   拍一张，保存 2D 图、点云（.ply）和 .npz
    python tools/test_camera.py --ip 192.168.1.100 capture -n 5 --group 工件A   切换参数组后连拍 5 张
    python tools/test_camera.py --ip 192.168.1.100 capture -n 3 --scene 满箱    存进场景“满箱”（模拟页可直接使用）
    python tools/test_camera.py --replay data/frames capture 用回放数据代替相机（检查程序本身）

拍照结果保存在 data/camera_test/（或 --scene 指定的 data/scenes/<场景>/）下，.ply 可以用 Mech-Eye Viewer、CloudCompare 等软件打开查看。
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from vision.camera.base import CameraError  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "data" / "camera_test"


def save_ply(path: Path, pts: np.ndarray) -> None:
    """把 (N,3) 点云写成 ASCII PLY 文件（单位毫米，方便和梅卡软件对照）。"""
    with open(path, "w") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(pts)}\n"
                "property float x\nproperty float y\nproperty float z\nend_header\n")
        np.savetxt(f, pts * 1000.0, fmt="%.2f")


def main() -> None:
    ap = argparse.ArgumentParser(description="Mech-Eye 相机测试")
    ap.add_argument("--ip", help="相机 IP")
    ap.add_argument("--replay", help="回放数据文件夹（不连真相机）")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="搜索相机")
    sub.add_parser("info", help="相机信息、内参、参数组")
    c = sub.add_parser("capture", help="拍照并保存")
    c.add_argument("-n", type=int, default=1, help="连拍张数")
    c.add_argument("--group", help="拍照前切换到这个参数组")
    c.add_argument("--scene", help="保存到这个场景（data/scenes/<场景>/），供模拟环境回放")
    args = ap.parse_args()

    if args.cmd == "list":
        from vision.camera.mecheye import discover
        cams = discover()
        print(f"找到 {len(cams)} 台相机")
        for i in cams:
            print(f"  {i.model}  序列号 {i.serial}  IP {i.ip}  固件 {i.firmware}")
        return

    if args.replay:
        from vision.camera.replay import ReplayCamera
        cam = ReplayCamera(args.replay)
    elif args.ip:
        from vision.camera.mecheye import MechEyeCamera
        cam = MechEyeCamera(args.ip)
    else:
        sys.exit("请指定 --ip 或 --replay")

    try:
        info = cam.connect()
        print(f"已连接: {info.model}  序列号 {info.serial}  固件 {info.firmware}")
        if args.cmd == "info":
            print("2D 内参:\n", cam.intrinsics())
            print("参数组:", cam.param_groups())
        elif args.cmd == "capture":
            if args.group:
                cam.select_param_group(args.group)
                print("已切换参数组:", args.group)
            out = OUT
            if args.scene:
                from vision.scenes import check_name, scene_dir
                out = scene_dir(check_name(args.scene))
            out.mkdir(parents=True, exist_ok=True)
            for k in range(args.n):
                t0 = time.time()
                frame = cam.capture()
                dt = time.time() - t0
                pts = frame.valid_points()
                stamp = time.strftime("%Y%m%d_%H%M%S") + f"_{k}"
                frame.save(out / f"{stamp}.npz")
                save_ply(out / f"{stamp}.ply", pts)
                try:
                    import cv2
                    cv2.imencode(".png", frame.color)[1].tofile(str(out / f"{stamp}.png"))   # 支持中文路径
                except ImportError:
                    pass
                z = pts[:, 2] if len(pts) else np.array([np.nan])
                print(f"[{k + 1}/{args.n}] 用时 {dt:.2f}s  图像 {frame.color.shape[1]}x{frame.color.shape[0]}  "
                      f"有效点 {len(pts)}  深度范围 {np.nanmin(z):.3f}~{np.nanmax(z):.3f} m  → {out / stamp}.*")
    except CameraError as e:
        sys.exit(f"相机错误: {e}")
    finally:
        cam.disconnect()


if __name__ == "__main__":
    main()
