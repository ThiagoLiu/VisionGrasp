"""离线工具：把艾利特官方 CS620 STEP 模型转换成 3D 显示用的 7 个连杆网格。

只在开发时运行一次，生成 resources/robot/link0.stl ~ link6.stl（每个网格在对应关节坐标系下，单位米）。
软件运行时只读这些 STL，不需要本工具的依赖（cadquery-ocp）。

    pip install cadquery-ocp          # 仅开发时需要（会改动 vtk 版本，转换完可卸载并重装 requirements.txt）
    python tools/step_to_links.py ref/elite/CS_CS620_V1.2.step

步骤：
1. OpenCASCADE 读 STEP 装配体，按零件名称分配到连杆（官方模型按连杆拆分了零件，见 PART_TO_LINK）
2. 每个零件三角化（OpenCASCADE 自带的网格化，速度快）
3. STEP 坐标（毫米，Y 轴朝上）→ 机械臂基座坐标（米，Z 轴朝上）
4. STEP 里机械臂是"竖直向上"的姿态：自动搜索这个姿态对应的关节角
5. 用正解把每个连杆的网格变换到该关节坐标系下，减面后保存
"""
from __future__ import annotations

import itertools
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from robot import kinematics as kin  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "resources" / "robot"
TARGET_FACES = 4000      # 每个连杆减面后的三角面数目标

# 官方 STEP 的零件名 → 连杆编号（0 = 基座，1~6 = 由关节 1~6 带动）
PART_TO_LINK = {
    "CS620-Base": 0, "CS620-J1": 1, "CS620-J2_Link1_J3": 2, "CS620-Link2A_Link2B_J4": 3,
    "CS620-J5": 4, "CS620-J6": 5, "CS620-Flange": 6,
}


def read_step(path: str) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """读 STEP 装配体并三角化，返回 {连杆编号: (顶点 Nx3 毫米, 三角形 Mx3)}。"""
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.collections import Sequence_TDF_Label
    from OCP.STEPCAFControl import STEPCAFControl_Reader
    from OCP.TCollection import TCollection_ExtendedString
    from OCP.TDataStd import TDataStd_Name
    from OCP.TDF import TDF_Label
    from OCP.TDocStd import TDocStd_Document
    from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS
    from OCP.XCAFDoc import XCAFDoc_DocumentTool

    doc = TDocStd_Document(TCollection_ExtendedString("doc"))
    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    reader.ReadFile(path)
    reader.Transfer(doc)
    tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())

    def name_of(label) -> str:
        attr = TDataStd_Name()
        return attr.Get().ToExtString() if label.FindAttribute(TDataStd_Name.GetID_s(), attr) else ""

    def tessellate(shape) -> tuple[np.ndarray, np.ndarray]:
        BRepMesh_IncrementalMesh(shape, 0.5, False, 0.3, True)   # 弦高误差 0.5 mm、角度误差 0.3 rad
        pts, tris, base = [], [], 0
        exp = TopExp_Explorer(shape, TopAbs_FACE)
        while exp.More():
            face = TopoDS.Face(exp.Current())
            loc = TopLoc_Location()
            tri = BRep_Tool.Triangulation_s(face, loc)
            if tri is not None:
                trsf = loc.Transformation()
                for i in range(1, tri.NbNodes() + 1):
                    p = tri.Node(i).Transformed(trsf)
                    pts.append((p.X(), p.Y(), p.Z()))
                flip = face.Orientation() == TopAbs_REVERSED
                for i in range(1, tri.NbTriangles() + 1):
                    a, b, c = tri.Triangle(i).Get()
                    tris.append((base + a - 1, base + c - 1, base + b - 1) if flip else
                                (base + a - 1, base + b - 1, base + c - 1))
                base += tri.NbNodes()
            exp.Next()
        return np.array(pts), np.array(tris, dtype=np.int64)

    roots = Sequence_TDF_Label()
    tool.GetFreeShapes(roots)
    comps = Sequence_TDF_Label()
    tool.GetComponents_s(roots.Value(1), comps)
    links = {}
    for i in range(1, comps.Length() + 1):
        comp = comps.Value(i)
        ref = TDF_Label()
        part = name_of(ref) if tool.GetReferredShape_s(comp, ref) else name_of(comp)
        if part not in PART_TO_LINK:
            print(f"跳过未识别的零件: {part}")
            continue
        pts, tris = tessellate(tool.GetShape_s(comp))   # 组件形状已带装配位置
        links[PART_TO_LINK[part]] = (pts, tris)
        print(f"{part:28s} → 连杆 {PART_TO_LINK[part]}  三角面 {len(tris)}")
    return links


def step_to_base(p_mm: np.ndarray, axes: tuple) -> np.ndarray:
    """STEP 坐标（毫米，Y 朝上）→ 基座坐标（米，Z 朝上）。axes = (X 取哪一列及符号, Y 取哪一列及符号)。"""
    (ix, sx), (iy, sy) = axes
    return np.stack([sx * p_mm[:, ix], sy * p_mm[:, iy], p_mm[:, 1]], axis=1) / 1000.0


def fit_pose(links) -> tuple:
    """搜索 STEP 姿态的关节角和坐标轴对应关系：使每个连杆的网格中心到"该连杆关节原点"的距离之和最小。

    关节 k 的坐标原点一定落在连杆 k（及其前一个连杆）的实体附近，用网格包围盒中心近似判断。
    """
    centers = {k: (p.min(0) + p.max(0)) / 2 for k, (p, _) in links.items()}
    axis_options = [((0, s1), (2, s2)) for s1 in (1, -1) for s2 in (1, -1)] + \
                   [((2, s1), (0, s2)) for s1 in (1, -1) for s2 in (1, -1)]
    angles = [-np.pi / 2, 0.0, np.pi / 2, np.pi]
    best = None
    for axes in axis_options:
        c = {k: step_to_base(v[None], axes)[0] for k, v in centers.items()}
        for q1, q2, q3, q4, q5 in itertools.product(angles, (-np.pi / 2, np.pi / 2), (0.0,), angles, angles):
            q = [q1, q2, q3, q4, q5, 0.0]
            frames = [np.eye(4)] + kin.fk_all(q)
            # 连杆 k 的网格中心，应当靠近关节 k 与关节 k+1 原点连线的中点
            cost = 0.0
            for k in range(1, 7):
                a = frames[k][:3, 3]
                b = frames[k + 1][:3, 3] if k < 6 else a + frames[6][:3, 2] * 0.02
                cost += np.linalg.norm(c[k] - (a + b) / 2)
            if best is None or cost < best[0]:
                best = (cost, axes, q)
    return best


def main() -> None:
    import pyvista as pv
    step = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "ref" / "elite" / "CS_CS620_V1.2.step")
    links = read_step(step)
    if len(links) != 7:
        sys.exit(f"只识别到 {len(links)} 个连杆，请检查 PART_TO_LINK")
    cost, axes, q = fit_pose(links)
    print(f"STEP 姿态关节角(度) = {np.round(np.degrees(q), 1)}，坐标对应 = {axes}，平均偏差 {cost / 6 * 1000:.0f} mm")

    frames = [np.eye(4)] + kin.fk_all(q)
    OUT.mkdir(parents=True, exist_ok=True)
    for k, (pts_mm, tris) in sorted(links.items()):
        p = step_to_base(pts_mm, axes)
        inv = np.linalg.inv(frames[k])
        p_local = p @ inv[:3, :3].T + inv[:3, 3]     # 变换到连杆 k 的关节坐标系
        faces = np.hstack([np.full((len(tris), 1), 3), tris]).ravel()
        m = pv.PolyData(p_local, faces).clean()
        m = pv.PolyData(m.points, faces=m.faces).triangulate()   # 去掉合并顶点后退化出的线段，只留三角面
        if m.n_cells > TARGET_FACES:
            m = m.decimate(1 - TARGET_FACES / m.n_cells)   # 二次误差减面，外形保持较好
        m.save(str(OUT / f"link{k}.stl"))
        print(f"link{k}.stl  三角面 {m.n_cells}")


if __name__ == "__main__":
    main()
