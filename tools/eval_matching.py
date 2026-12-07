"""自研 3D 匹配（vision/matching/geometric.py）离线验证：用 Mech-Vision 工程里的真实料框扫描测试。

Mech-Vision 工程的 resource/workobject_library/<工件>/models/ 里：
    original_surface.ply   做模型时拍的整幅料框扫描（Mech-Eye 真实数据，约 150 万点）
    surface.ply            从这幅扫描里切出来的模型（和扫描同一坐标系）
所以每幅扫描里至少有一个工件的真实位姿是已知的（= 单位矩阵）、正反面也已知，可以算误差。
其他工件没有标准答案，看输出的叠加图人工核对。

用法：
    .venv\\Scripts\\python.exe tools\\eval_matching.py "docs\\管梁螺母点焊项目Mech-Vision方案" -o data\\match_eval
    加 --all 用全部 12 个模型识别（同时判断种类），默认只用这一种工件的正、反两个模型（实际生产时配方已知）
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import open3d as o3d  # noqa: E402

from vision.matching.geometric import Model, match_scene, rotation_error_deg  # noqa: E402
from vision.scenes import ascii_path  # noqa: E402


def read_ply(path: Path):
    with ascii_path(path) as p:
        pc = o3d.io.read_point_cloud(p)
    return np.asarray(pc.points), (np.asarray(pc.normals) if pc.has_normals() else None)


def read_roi(project: Path, kind: str):
    """Mech-Vision 工程的 3D ROI（相机坐标系）：中心 + 四元数 [w, x, y, z] + 半长。"""
    f = project / kind / "resource" / "3d_roi" / "3d_roi.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text(encoding="utf-8"))["roi3d_in_camera_coord"]
    x, y, z, qw, qx, qy, qz = d["roi_center_pose"]
    R = o3d.geometry.get_rotation_matrix_from_quaternion([qw, qx, qy, qz])
    return np.array([x, y, z]), R, np.array(d["half_lengths"])


def overlay(path: Path, scene: np.ndarray, dets, truth: np.ndarray) -> None:
    """叠加图：场景灰色，识别出的工件（正 = 绿，反 = 橙）画上模型点，已知答案的那个工件用红色描出。"""
    from PIL import Image
    W, H, f = 1280, 800, 1800
    sel = scene[(scene[:, 2] > 0) & np.isfinite(scene).all(axis=1)]
    c = np.median(sel[:, :2] / sel[:, 2:3], axis=0)

    def proj(q):
        u = ((q[:, 0] / q[:, 2] - c[0]) * f + W / 2).astype(int)
        v = ((q[:, 1] / q[:, 2] - c[1]) * f + H / 2).astype(int)
        ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        return u[ok], v[ok]

    img = np.zeros((H, W, 3), np.uint8)
    u, v = proj(sel[::3])
    img[v, u] = (70, 74, 82)
    u, v = proj(truth)
    img[v, u] = (229, 72, 77)
    for d in dets:
        mp = np.asarray(d.model.pcd.points) @ d.pose[:3, :3].T + d.pose[:3, 3]
        u, v = proj(mp)
        img[v, u] = (61, 220, 151) if d.model.side == "正" else (245, 165, 36)
    Image.fromarray(img).save(path)


def main() -> int:
    ap = argparse.ArgumentParser(description="自研 3D 匹配离线验证")
    ap.add_argument("project", help="Mech-Vision 工程文件夹")
    ap.add_argument("-o", "--out", default="data/match_eval", help="叠加图和结果保存位置")
    ap.add_argument("--all", action="store_true", help="用全部模型识别（同时判断工件种类）")
    ap.add_argument("--only", default="", help="只测这几个扫描，例如 A正,C反")
    args = ap.parse_args()
    project = Path(args.project)
    lib = project / "resource" / "workobject_library"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    names = sorted(d.name for d in lib.iterdir() if (d / "models" / "surface.ply").exists() and d.name[-1] in "正反")
    t0 = time.perf_counter()
    models = {}
    for n in names:
        pts, nrm = read_ply(lib / n / "models" / "surface.ply")
        models[n] = Model.from_points(n[:-1], n[-1], pts, nrm)
    print(f"模型 {len(models)} 个，准备用时 {time.perf_counter() - t0:.1f} s")

    rows = []
    for n in names:
        if args.only and n not in args.only.split(","):
            continue
        kind, side = n[:-1], n[-1]
        scene, _ = read_ply(lib / n / "models" / "original_surface.ply")
        roi = read_roi(project, kind)
        use = list(models.values()) if args.all else [m for k, m in models.items() if k[:-1] == kind]
        t = time.perf_counter()
        dets = match_scene(scene, use, roi)
        sec = time.perf_counter() - t
        # 已知答案的那个工件：模型本身，位姿 = 单位矩阵
        truth = np.asarray(models[n].pcd.points)
        tc = truth.mean(axis=0)
        hit = None
        for d in dets:
            if np.linalg.norm(d.pose[:3, :3] @ d.model.centroid + d.pose[:3, 3] - tc) < 0.02:
                hit = d
                break
        row = {"scan": n, "parts_found": len(dets), "seconds": round(sec, 2)}
        if hit is None:
            row["truth"] = "没找到"
        else:
            # 误差：已知工件的模型点按识别位姿变换后，和真实位置的平均距离；姿态角误差
            same = hit.model.name + hit.model.side == n
            pts = truth @ hit.pose[:3, :3].T + hit.pose[:3, 3] if same else None
            row.update({
                "truth": "找到",
                "side_ok": hit.model.side == side and hit.model.name == kind,
                "as": hit.model.name + hit.model.side,
                "pos_err_mm": round(float(np.linalg.norm(pts - truth, axis=1).mean() * 1000), 2) if same else None,
                "rot_err_deg": round(rotation_error_deg(hit.pose[:3, :3]), 2) if same else None,
                "fitness": round(hit.fitness, 3), "rmse_mm": round(hit.rmse * 1000, 2),
                "tried": hit.tried,
            })
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False))
        overlay(out / f"{n}.png", scene, dets, truth)

    ok = [r for r in rows if r.get("truth") == "找到"]
    print(f"\n已知工件找到 {len(ok)}/{len(rows)}，正反面判对 {sum(r['side_ok'] for r in ok)}/{len(rows)}；"
          f"平均每幅 {np.mean([r['seconds'] for r in rows]):.1f} s，"
          f"平均每幅找到 {np.mean([r['parts_found'] for r in rows]):.1f} 个工件")
    (out / "result.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
