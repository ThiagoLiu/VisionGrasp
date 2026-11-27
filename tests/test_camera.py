"""相机测试（不需要真相机）：回放相机、拍照数据的保存和读取。"""
import numpy as np

from vision.camera.base import Frame
from vision.camera.replay import ReplayCamera, synthetic_frame


def test_frame_save_load(tmp_path):
    f = synthetic_frame()
    f.points[0, 0] = np.nan
    path = f.save(tmp_path / "a.npz")
    g = Frame.load(path)
    assert g.color.shape == f.color.shape
    assert len(g.valid_points()) == f.points.shape[0] * f.points.shape[1] - 1


def test_replay_cycles_files(tmp_path):
    for i in range(2):
        fr = synthetic_frame(depth=1.0 + i)
        fr.save(tmp_path / f"{i}.npz")
    cam = ReplayCamera(tmp_path)
    cam.connect()
    z = [np.nanmean(cam.capture().points[..., 2]) for _ in range(3)]
    assert np.allclose(z, [1.0, 2.0, 1.0], atol=0.01)


def test_replay_empty_folder_gives_synthetic(tmp_path):
    cam = ReplayCamera(tmp_path / "none")
    cam.connect()
    assert cam.capture().points.shape[2] == 3
