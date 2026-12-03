"""拍照建模：从一次拍照里把工件单独“抠”出来，作为工件模型。

做法：把一个工件平放在空料框底（或平台）上拍照，然后
1. ROI 裁剪（只留料框内部），体素降采样
2. RANSAC 拟合最大的平面（料框底 / 平台），删掉平面上和平面以下的点
3. 剩下的点聚类（DBSCAN），取最大的一块 = 工件
4. 换到工件坐标系：原点在工件中心，Z 轴 = 平面法向（朝相机），这样模型“正面朝上”

主要接口：
    extract_part(points, roi=None, ...) -> ModelResult
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from vision.roi import Roi


class ModelingError(Exception):
    """建模失败，信息直接显示给用户。"""


@dataclass
class ModelResult:
    points: np.ndarray          # 工件模型点云 (N,3)，工件坐标系，米
    normals: np.ndarray         # 法向量 (N,3)，朝外（朝相机一侧）
    camera_to_part: np.ndarray  # 4x4：相机坐标 → 工件坐标（调试用）
    plane_points: int           # 被删掉的平面点数
    clusters: int               # 平面以上一共分出几块


def extract_part(points: np.ndarray, roi: Roi | None = None, voxel: float = 0.001,
                 plane_dist: float = 0.002, cluster_eps: float = 0.004, min_height: float = 0.001) -> ModelResult:
    """从相机点云（任意形状 (...,3)，米，相机坐标系）里提取平面上的一个工件。

    voxel       降采样体素大小（米）
    plane_dist  离平面多近算平面上的点（米），工件很薄时调小
    cluster_eps 聚类距离（米），点云稀疏时调大
    min_height  高出平面多少才算工件（米）
    """
    import open3d as o3d
    p = points.reshape(-1, 3)
    p = roi.crop(p) if roi else p[np.isfinite(p).all(axis=1)]
    if len(p) < 500:
        raise ModelingError("ROI 内有效点太少，请检查 ROI 或重新拍照")
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(p.astype(np.float64)))
    pc = pc.voxel_down_sample(voxel)

    # 1. 最大平面 = 料框底 / 平台
    plane, inliers = pc.segment_plane(distance_threshold=plane_dist, ransac_n=3, num_iterations=1000)
    scale = np.linalg.norm(plane[:3])
    n, d = np.array(plane[:3]) / scale, plane[3] / scale
    if d < 0:                         # 让法向朝相机：相机在原点，n·(0 - x) = d > 0
        n, d = -n, -d
    pts = np.asarray(pc.points)
    height = pts @ n + d              # 每个点高出平面的距离（朝相机为正）
    above = pc.select_by_index(np.where(height > max(min_height, plane_dist))[0])
    if len(above.points) < 50:
        raise ModelingError("平面上没有找到工件：确认工件在 ROI 里，或把“平面距离”调小")

    # 2. 聚类，取最大一块。聚类距离至少是点间距的 3 倍（相机离得远时点稀）
    dist = np.asarray(above.compute_nearest_neighbor_distance())
    cluster_eps = max(cluster_eps, 3 * float(np.median(dist)))
    labels = np.array(above.cluster_dbscan(eps=cluster_eps, min_points=10))
    if labels.max() < 0:
        raise ModelingError("没有聚出工件，请把“聚类距离”调大")
    sizes = np.bincount(labels[labels >= 0])
    main = int(np.argmax(sizes))
    # 从正上方看，落在最大块轮廓范围内的其他块也属于这个工件（例如焊在板上的螺母：
    # 螺母侧面几乎拍不到，顶面会被聚成单独一块）
    ap = np.asarray(above.points)
    flat2d = ap - np.outer(ap @ n + d, n)                       # 投影到平面上
    tree = cKDTree(flat2d[labels == main])
    keep = labels == main
    for k in range(labels.max() + 1):
        if k != main and np.median(tree.query(flat2d[labels == k])[0]) < 2 * cluster_eps:
            keep |= labels == k
    part = above.select_by_index(np.where(keep)[0])
    if len(part.points) < 100:
        raise ModelingError("提取出的工件点太少，请靠近一点拍或调整相机参数")

    # 3. 法向：按邻域估计，统一朝向相机
    part.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=cluster_eps * 2, max_nn=30))
    part.orient_normals_towards_camera_location(np.zeros(3))

    # 4. 工件坐标系：Z = 平面法向，原点 = 工件点的中心（投影到平面上，所以 z 坐标就是离箱底的高度）
    q = np.asarray(part.points)
    c = q.mean(axis=0)
    c = c - (c @ n + d) * n
    z = n
    # X 轴 = 工件在平面内的长轴方向（主成分），这样模型尺寸就是工件的长 × 宽
    rel = q - c
    rel -= np.outer(rel @ z, z)
    x = np.linalg.svd(rel, full_matrices=False)[2][0]
    x -= (x @ z) * z
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])           # 行向量 = 工件坐标轴在相机坐标系里的方向
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = -R @ c
    return ModelResult(points=(q - c) @ R.T, normals=np.asarray(part.normals) @ R.T, camera_to_part=T,
                       plane_points=len(inliers), clusters=int(labels.max()) + 1)
