"""梅卡曼德 Mech-Eye 相机实现（Mech-Eye API，pip 包 MechEyeAPI，不需要加密狗）。

只有这个文件引用 mecheye 库。官方 Python 例程在 ref/mecheye_python_samples/。
"""
from __future__ import annotations

import numpy as np

from vision.camera.base import CameraBase, CameraError, CameraInfo, Frame


def _check(status, what: str) -> None:
    """Mech-Eye API 的函数返回 ErrorStatus，失败时转成异常。"""
    if not status.is_ok():
        raise CameraError(f"{what}失败: {status.error_description}（错误码 {status.error_code}）")


def discover() -> list[CameraInfo]:
    """搜索局域网内的 Mech-Eye 相机。"""
    from mecheye.area_scan_3d_camera import Camera
    return [CameraInfo(model=i.model, serial=i.serial_number, ip=i.ip_address, firmware=str(i.firmware_version))
            for i in Camera.discover_cameras()]


class MechEyeCamera(CameraBase):
    def __init__(self, ip: str, timeout_ms: int = 5000):
        # 延迟导入：不用相机时（仿真、回放）不加载这个库，启动更快
        from mecheye.area_scan_3d_camera import Camera
        self.ip = ip
        self.timeout_ms = timeout_ms
        self.cam = Camera()

    def connect(self) -> CameraInfo:
        from mecheye.area_scan_3d_camera import CameraInfo as MInfo
        _check(self.cam.connect(self.ip, self.timeout_ms), f"连接相机 {self.ip} ")
        info = MInfo()
        _check(self.cam.get_camera_info(info), "读取相机信息")
        return CameraInfo(model=info.model, serial=info.serial_number, ip=info.ip_address,
                          firmware=str(info.firmware_version))

    def disconnect(self) -> None:
        self.cam.disconnect()

    def capture(self) -> Frame:
        """同时采集 2D 图和点云。点云从毫米转成米，无效点（坐标为 0 或 NaN）设为 NaN。"""
        from mecheye.area_scan_3d_camera import Frame2DAnd3D
        f = Frame2DAnd3D()
        _check(self.cam.capture_2d_and_3d(f), "拍照")
        color = f.frame_2d().get_color_image().data().copy()
        pts = f.frame_3d().get_untextured_point_cloud().data().astype(np.float32) / 1000.0
        pts[~np.isfinite(pts).all(axis=2) | (pts[..., 2] <= 0)] = np.nan
        return Frame(color=color, points=pts)

    def intrinsics(self) -> np.ndarray:
        from mecheye.area_scan_3d_camera import CameraIntrinsics
        it = CameraIntrinsics()
        _check(self.cam.get_camera_intrinsics(it), "读取内参")
        m = it.texture.camera_matrix
        return np.array([[m.fx, 0, m.cx], [0, m.fy, m.cy], [0, 0, 1]])

    def param_groups(self) -> list[str]:
        status, names = self.cam.user_set_manager().get_all_user_set_names()
        _check(status, "读取参数组")
        return list(names)

    def select_param_group(self, name: str) -> None:
        _check(self.cam.user_set_manager().select_user_set(name), f"切换参数组 {name} ")

    def temperature(self) -> str:
        """相机温度（用于设备页显示）。"""
        from mecheye.area_scan_3d_camera import CameraStatus
        st = CameraStatus()
        _check(self.cam.get_camera_status(st), "读取相机状态")
        return str(st.temperature)
