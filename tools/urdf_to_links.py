"""离线工具：把艾利特官方 ROS2 描述包里的 CS620 网格转换成 3D 显示用的 7 个连杆网格。

只在开发时运行一次，生成 resources/robot/link0.stl ~ link6.stl。软件运行时只读这些 STL。

    python tools/urdf_to_links.py ref/elite/Elite_Robots_CS_ROS2_Description-humble

官方描述包（github.com/Elite-Robots/Elite_Robots_CS_ROS2_Description，humble 分支）里：
- meshes/cs620/visual/*.dae 是每个连杆的外观网格（COLLADA 格式，米，Z 轴朝上）
- config/cs620/default_kinematics.yaml 是关节坐标系，和我们的改进 DH（robot/kinematics.py）完全一致，
  所以网格不用再变换，直接就在对应关节坐标系下（本工具会核对一遍）

COLLADA 是 XML，这里用标准库直接解析三角形，不需要额外安装任何包。
"""
from __future__ import annotations

import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from robot import kinematics as kin  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "resources" / "robot"
LINKS = ["base", "shoulder", "upperarm", "forearm", "wrist1", "wrist2", "wrist3"]   # link0 ~ link6
MAX_FACES = 40000        # 每个连杆面数超过这个才减面（减太多关节端盖会变形）


def read_dae(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """读 COLLADA 文件里所有三角形，按场景节点矩阵摆好。返回 (顶点 Nx3, 三角形 Mx3)。"""
    root = ET.parse(path).getroot()
    ns = {"c": root.tag.split("}")[0][1:]}
    unit = float(root.find("c:asset/c:unit", ns).get("meter", "1"))
    meshes = {}
    for g in root.find("c:library_geometries", ns):
        mesh = g.find("c:mesh", ns)
        src = {s.get("id"): np.array(s.find("c:float_array", ns).text.split(), float).reshape(-1, 3)
               for s in mesh.findall("c:source", ns)}
        pos_id = mesh.find("c:vertices/c:input[@semantic='POSITION']", ns).get("source")[1:]
        verts = src[pos_id]
        faces = []
        for tri in mesh.findall("c:triangles", ns):
            stride = max(int(i.get("offset")) for i in tri.findall("c:input", ns)) + 1
            off = int(tri.find("c:input[@semantic='VERTEX']", ns).get("offset"))
            p = np.array(tri.find("c:p", ns).text.split(), int).reshape(-1, stride)[:, off]
            faces.append(p.reshape(-1, 3))
        if mesh.findall("c:polylist", ns) or mesh.findall("c:polygons", ns):
            raise ValueError(f"{path.name} 含多边形面，本工具只支持三角形")
        meshes[g.get("id")] = (verts, np.vstack(faces))

    all_v, all_f, n = [], [], 0

    def walk(node, parent):
        nonlocal n
        for c in node.findall("c:node", ns):
            m = c.find("c:matrix", ns)
            t = parent @ (np.array(m.text.split(), float).reshape(4, 4) if m is not None else np.eye(4))
            for inst in c.findall("c:instance_geometry", ns):
                v, f = meshes[inst.get("url")[1:]]
                all_v.append(v @ t[:3, :3].T + t[:3, 3])
                all_f.append(f + n)
                n += len(v)
            walk(c, t)

    walk(root.find("c:library_visual_scenes/c:visual_scene", ns), np.eye(4))
    return np.vstack(all_v) * unit, np.vstack(all_f)


def check_kinematics(desc: Path) -> None:
    """核对官方关节坐标系和我们的 DH 参数一致（不一致说明型号或版本不对，网格会摆错）。"""
    k = yaml.safe_load((desc / "config/cs620/default_kinematics.yaml").read_text(encoding="utf-8"))["kinematics"]
    names = ["shoulder", "upperarm", "forearm", "wrist_1", "wrist_2", "wrist_3"]
    for i, name in enumerate(names):
        j = k[name]
        t = np.eye(4)
        t[:3, :3] = kin.rpy_to_matrix([j["roll"], j["pitch"], j["yaw"]])
        t[:3, 3] = [j["x"], j["y"], j["z"]]
        a, d, alpha = kin.CS620_MDH[i]
        if not np.allclose(t, kin._link_transform(a, d, alpha, 0.0), atol=1e-6):
            raise SystemExit(f"关节 {name} 的坐标系和 robot/kinematics.py 的 DH 参数不一致，请检查型号")
    print("关节坐标系和 DH 参数一致")


def main() -> None:
    import pyvista as pv
    desc = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "ref/elite/Elite_Robots_CS_ROS2_Description-humble")
    check_kinematics(desc)
    OUT.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(LINKS):
        v, f = read_dae(desc / "meshes/cs620/visual" / f"{name}.dae")
        mesh = pv.PolyData(v, np.hstack([np.full((len(f), 1), 3), f]).ravel()).clean()
        if mesh.n_cells > MAX_FACES:
            mesh = mesh.decimate(1 - MAX_FACES / mesh.n_cells)
        mesh.save(str(OUT / f"link{i}.stl"))
        print(f"link{i} ({name}): {mesh.n_cells} 面，范围 {np.round(mesh.bounds, 3)}")


if __name__ == "__main__":
    main()
