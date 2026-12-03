"""现场数据（场景）管理：把在现场用 3D 相机拍的照片和点云导入软件，供回放相机做模拟环境。

一个"场景"就是 data/scenes/<场景名>/ 下的一组 .npz 拍照数据（满箱、半箱、空箱、料框……各建一个）。
回放相机（vision/camera/replay.py）指向某个场景文件夹，就能在没有相机的电脑上像真相机一样"拍照"。

支持导入的文件：
- .npz      本软件的拍照数据（tools/test_camera.py 或软件里拍的），原样复制，信息最全
- .ply/.pcd 点云（Mech-Eye Viewer、CloudCompare 等导出）。单位自动判断（毫米 / 米）
- .png/.jpg/.bmp 2D 图，和同名（或唯一的）点云配对
  点云点数 = 图像宽 × 高时认为是有序点云（像素一一对应）；否则按无序点云导入，形状 (1, N, 3)

主要接口：
    list_scenes() / create_scene(name) / rename_scene(old, new) / delete_scene(name)
    list_frames(name)                    场景里的拍照数据文件
    import_files(name, paths) -> list    导入文件，返回生成的 .npz 路径
    read_cloud_file(path) -> Frame       单独读取一个点云文件
"""
from __future__ import annotations

import re
import shutil
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from app.config import DATA_DIR
from vision.camera.base import Frame

SCENES_DIR = DATA_DIR / "scenes"
CLOUD_EXT = {".ply", ".pcd"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp"}


class SceneError(Exception):
    """场景操作错误（名称非法、重名、文件读不出来等），信息直接显示给用户。"""


# ---------------------------------------------------------------- 场景（文件夹）管理
def check_name(name: str) -> str:
    """名称检查：不能为空，不能含文件名非法字符。返回去掉首尾空格后的名称。"""
    name = name.strip()
    if not name:
        raise SceneError("名称不能为空")
    if re.search(r'[\\/:*?"<>|]', name) or name in (".", ".."):
        raise SceneError('名称不能包含 \\ / : * ? " < > |')
    return name


def scene_dir(name: str) -> Path:
    return SCENES_DIR / name


def list_scenes() -> list[str]:
    if not SCENES_DIR.exists():
        return []
    return sorted(p.name for p in SCENES_DIR.iterdir() if p.is_dir())


def create_scene(name: str) -> Path:
    name = check_name(name)
    d = scene_dir(name)
    if d.exists():
        raise SceneError(f"场景“{name}”已存在")
    d.mkdir(parents=True)
    return d


def rename_scene(old: str, new: str) -> str:
    """重命名场景，返回新名称。"""
    new = check_name(new)
    if new == old:
        return new
    if scene_dir(new).exists():
        raise SceneError(f"场景“{new}”已存在")
    scene_dir(old).rename(scene_dir(new))
    return new


def delete_scene(name: str) -> None:
    shutil.rmtree(scene_dir(name), ignore_errors=True)


def list_frames(name: str) -> list[Path]:
    d = scene_dir(name)
    return sorted(d.glob("*.npz")) if d.exists() else []


# ---------------------------------------------------------------- 文件导入
def to_meters(pts: np.ndarray) -> np.ndarray:
    """单位自动判断：相机工作距离 0.5 m 以上，深度中位数大于 20 说明是毫米，换算成米。"""
    z = np.abs(pts[..., 2])
    z = z[np.isfinite(z) & (z > 0)]
    if len(z) and np.median(z) > 20:
        return pts / 1000.0
    return pts


@contextmanager
def ascii_path(path: str | Path):
    """open3d 在 Windows 上读不了含中文的路径：先复制到临时英文路径再读。用法 with ascii_path(p) as q: ..."""
    path = Path(path)
    if str(path).isascii():
        yield str(path)
        return
    with tempfile.TemporaryDirectory() as tmp:
        q = Path(tmp) / f"file{path.suffix.lower()}"
        shutil.copyfile(path, q)
        yield str(q)


def read_cloud_file(path: str | Path, image: np.ndarray | None = None) -> Frame:
    """读取 .ply / .pcd 点云，转成 Frame（米）。image 是配对的 2D 图（BGR），可以不给。"""
    import open3d as o3d
    with ascii_path(path) as p:
        pc = o3d.io.read_point_cloud(p, remove_nan_points=False, remove_infinite_points=False)
    pts = np.asarray(pc.points, dtype=np.float32)
    if len(pts) == 0:
        raise SceneError(f"{Path(path).name}：没有读到点")
    pts = to_meters(pts)
    pts[pts[:, 2] <= 0] = np.nan          # 深度 ≤ 0 的点是无效点（梅卡导出时无效点常写成 0）
    colors = np.asarray(pc.colors) if pc.has_colors() else None

    if image is not None and image.shape[0] * image.shape[1] == len(pts):
        h, w = image.shape[:2]            # 有序点云：和 2D 图像素一一对应
        return Frame(color=image, points=pts.reshape(h, w, 3))
    if image is None and colors is not None:
        # 没有 2D 图但点云带颜色：如果点数正好是常见分辨率，就还原出有序点云和 2D 图
        for w, h in ((1920, 1200), (2048, 1536), (1280, 1024), (1440, 1080), (2000, 1500)):
            if w * h == len(pts):
                bgr = (colors[:, ::-1] * 255).astype(np.uint8).reshape(h, w, 3)
                return Frame(color=bgr, points=pts.reshape(h, w, 3))
    return Frame(color=image, points=pts.reshape(1, -1, 3))


def _read_image(path: Path) -> np.ndarray:
    import cv2
    # cv2.imread 不支持中文路径，先读字节再解码
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise SceneError(f"{path.name}：图像读不出来")
    return img


def import_files(name: str, paths: list[str | Path]) -> list[Path]:
    """把文件导入场景 name（场景不存在时自动创建）。返回生成的 .npz 文件列表。

    配对规则：点云和图像主文件名相同就配对；只选了一个点云和一个图像时也配对；
    其余图像单独忽略（没有点云的 2D 图对模拟没用）。
    """
    d = scene_dir(check_name(name))
    d.mkdir(parents=True, exist_ok=True)
    paths = [Path(p) for p in paths]
    clouds = [p for p in paths if p.suffix.lower() in CLOUD_EXT]
    images = [p for p in paths if p.suffix.lower() in IMAGE_EXT]
    others = [p for p in paths if p.suffix.lower() not in CLOUD_EXT | IMAGE_EXT | {".npz"}]
    if others:
        raise SceneError("不支持的文件：" + "、".join(p.name for p in others))

    out = []
    for p in paths:
        if p.suffix.lower() == ".npz":
            Frame.load(p)                                  # 先读一次，确认格式正确
            out.append(_unique(d, p.stem))
            shutil.copyfile(p, out[-1])
    by_stem = {p.stem.lower(): p for p in images}
    for c in clouds:
        img_path = by_stem.get(c.stem.lower())
        if img_path is None and len(clouds) == 1 and len(images) == 1:
            img_path = images[0]
        frame = read_cloud_file(c, _read_image(img_path) if img_path else None)
        out.append(frame.save(_unique(d, c.stem)))
    if not out:
        raise SceneError("没有可导入的点云文件（.npz / .ply / .pcd）")
    return out


def _unique(folder: Path, stem: str) -> Path:
    """在文件夹里取一个不重名的 .npz 文件名。"""
    p = folder / f"{stem}.npz"
    if p.exists():
        p = folder / f"{stem}_{time.strftime('%H%M%S')}.npz"
    return p
