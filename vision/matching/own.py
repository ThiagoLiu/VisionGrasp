"""自研识别：用我们自己拍的点云和工件库模型做 3D 匹配，判别正反面（算法在 vision/matching/geometric.py）。

工件库里正反面是两个工件，名称最后一个字是“正”或“反”（例如 A正、A反），这里按名称配成一对：
去掉最后一个字是工件种类，最后一个字是哪一面。名称不以正 / 反结尾的工件只有一面。

match(frame, part_id)：
    part_id 给出时只用这种工件的正、反两个模型（生产时配方已知）；
    不给时看 config 的 matcher.own.kind（主界面“工件”下拉框选的种类，例如 "A"），
    也没有就用工件库里全部模型（同时判断种类）。最多输出 matcher.count 个（主界面“抓取数”，1~10）。

多进程：一个面片一个面片地找工件是主要的计算量，Open3D 和 numpy 的小运算在多线程里互相抢 Python 的全局锁，
多线程只快 2 倍左右；所以分给几个常驻子进程同时算（每个子进程自己准备好工件库模型）。主进程只做分割、
建打分数据、最后挑结果。子进程在启动后由 preload() 在后台开好，第一次识别不用等。子进程出问题时自动退回本进程算。
返回的位姿在相机坐标系（frame="camera"），手眼标定后由上层换算到机械臂基座坐标系。
extra 里有：name 种类、part_id、fitness / coverage / distinct 三项得分、visible 露出比例、conflict 悬空比例、tried 每个模型的得分、
points 识别出的模型点、center 工件中心（相机坐标系，显示用；模型坐标系原点不一定在工件上，所以位姿的平移不是中心）。
"""
from __future__ import annotations

import logging
import os
import pickle
import threading
from multiprocessing import shared_memory
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from app.config import cfg
from vision import parts
from vision.matching import geometric as geo
from vision.matching.base import Match, MatchError, Matcher

log = logging.getLogger(__name__)
WORKERS = max(2, min(4, (os.cpu_count() or 4) // 2))   # 识别子进程个数 = 物理核数（超线程对这种计算没用），最多 4 个
_pool: ProcessPoolExecutor | None = None
_cache: dict = {}       # part_id → (model.ply 修改时间, Model)：准备模型（抽稀、FPFH、区别点）只做一次
_lock = threading.Lock()


def split_name(name: str) -> tuple[str, str]:
    """"A正" → ("A", "正")；不以正 / 反结尾 → (name, "")。"""
    if len(name) > 1 and name[-1] in "正反":
        return name[:-1], name[-1]
    return name, ""


def kinds() -> list[str]:
    """工件库里的工件种类（正反面算一种），按名称排序。"""
    return sorted({split_name(p.name)[0] for p in parts.list_parts()})


def load_models(part_id: str = "", kind: str = "") -> list[geo.Model]:
    """工件库里的模型；part_id 或 kind 给出时只要这一种工件（正、反两面）。"""
    lib = parts.list_parts()
    if part_id:
        kind = split_name(parts.get_part(part_id).name)[0]
    if kind:
        lib = [p for p in lib if split_name(p.name)[0] == kind]
    if not lib:
        raise MatchError(f"工件库里没有工件“{kind}”" if kind else "工件库是空的：先在“工件库”页导入工件模型")
    with _lock:
        return _load(lib)


def _load(lib) -> list[geo.Model]:
    models = []
    for p in lib:
        f = p.folder / "model.ply"
        if not f.exists():
            continue
        mtime = f.stat().st_mtime
        hit = _cache.get(p.id)
        if hit is None or hit[0] != mtime:
            pts, nrm = parts.load_model(p.id)
            name, side = split_name(p.name)
            m = geo.Model.from_points(name, side, pts, nrm)
            m.part_id = p.id
            hit = _cache[p.id] = (mtime, m)
        models.append(hit[1])
    geo.pair_sides(models)
    return models


def _warm() -> None:
    """子进程启动时：先准备好工件库全部模型（之后识别时直接用缓存），再拿假场景完整跑一遍，
    把各个库第一次调用的初始化做掉（不做的话第一次识别慢 2 s 左右）。"""
    try:
        load_models()
        _dry_run()
    except Exception:
        pass


def _dry_run() -> None:
    """用一块假的平板场景把识别流程走一遍（结果不要）。"""
    rng = np.random.default_rng(0)
    floor = np.c_[rng.uniform(-0.15, 0.15, (20000, 2)), np.full(20000, 1.5)]
    plate = np.c_[rng.uniform(-0.05, 0.05, (3000, 2)), np.full(3000, 1.49)]
    models = [geo.Model.from_points("_", "", plate - [0, 0, 1.49])]
    ctx, seeds = geo.prepare(np.r_[floor, plate], models, max_height=0.06)
    if ctx is not None:
        geo.match_facets(ctx, list(enumerate(seeds))[:1], models)


def _pool_get() -> ProcessPoolExecutor:
    global _pool
    with _lock:
        if _pool is None:
            # 子进程里 Open3D / numpy 只用一个线程：几个进程已经占满 CPU，再各开多线程只会互相抢，
            # 而且单线程结果每次一样（多线程求和顺序不定，得分会差一点点）。子进程继承环境变量；
            # 本进程的线程数在第一次用 Open3D 时已经定了，不受影响。
            for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
                os.environ[k] = "1"
            _pool = ProcessPoolExecutor(WORKERS, initializer=_warm)
        return _pool


_ctx_cache: tuple = ("", None)      # 子进程里：(共享内存名, 场景数据)，同一次识别的面片共用


def _work(shm_name: str, size: int, seeds, part_id: str, kind: str, min_fitness: float) -> list:
    """子进程里：用这几个面片找工件。场景数据从共享内存读（每次识别只传一次）。
    Detection 里有 Open3D 对象传不回去，只传模型序号和数值。"""
    global _ctx_cache
    if _ctx_cache[0] != shm_name:
        shm = shared_memory.SharedMemory(shm_name)
        try:
            _ctx_cache = (shm_name, pickle.loads(shm.buf[:size]))
        finally:
            shm.close()
        geo.o3d.utility.random.seed(0)
    ctx = _ctx_cache[1]
    models = load_models(part_id, kind)
    out = []
    for d in geo.match_facets(ctx, seeds, models, min_fitness):
        if d is not None:
            out.append((next(i for i, m in enumerate(models) if m is d.model), d.pose, d.fitness, d.coverage, d.rmse, d.cluster, d.distinct,
                        d.visible, d.conflict, d.seconds, d.tried, d.claim))
    return out


def _ping() -> int:
    return os.getpid()


def preload() -> None:
    """后台提前准备工件库全部模型（启动后调用），并开好识别子进程，第一次识别就不用等。"""
    def work():
        try:
            load_models()
            _dry_run()                              # 本进程（分割、建打分数据）也先热身
            pool = _pool_get()
            for f in [pool.submit(_ping) for _ in range(WORKERS)]:
                f.result()
        except Exception:
            log.exception("准备识别子进程失败（识别时会退回本进程算）")
    threading.Thread(target=work, daemon=True).start()


def match_parallel(points, models: list[geo.Model], part_id: str, kind: str, roi=None, min_fitness: float = 0.6,
                   max_height: float | None = None, max_results: int | None = None) -> list[geo.Detection]:
    """和 geo.match_scene 一样，但面片分给子进程同时算。models 必须是 load_models(part_id, kind) 的结果。"""
    global _pool
    ctx, seeds = geo.prepare(points, models, roi, max_height)
    if ctx is None:
        return []
    shm = None
    try:
        pool = _pool_get()
        data = pickle.dumps(ctx, protocol=pickle.HIGHEST_PROTOCOL)       # 场景数据放共享内存，子进程各读一次
        shm = shared_memory.SharedMemory(create=True, size=len(data))
        shm.buf[:len(data)] = data

        def run(todo):
            # 一个面片一个任务，大的先算：哪个子进程空了就接着算下一个，几个进程差不多同时算完
            todo = sorted(todo, key=lambda a: -len(a[1]))
            futs = [pool.submit(_work, shm.name, len(data), [a], part_id, kind, min_fitness) for a in todo]
            found = []
            for f in futs:
                for mi, pose, *vals, tried, claim in f.result():
                    d = geo.Detection(models[mi], pose, *vals[:7])
                    d.seconds, d.tried, d.claim = vals[7], tried, claim
                    found.append(d)
            return found

        return geo.two_rounds(ctx, seeds, run, max_results)
    except Exception:
        log.exception("识别子进程出错，改在本进程里算")
        with _lock:
            _pool = None
        return geo.two_rounds(ctx, seeds, lambda todo: geo.match_facets(ctx, todo, models, min_fitness), max_results)
    finally:
        if shm is not None:
            shm.close()
            shm.unlink()


class OwnMatcher(Matcher):
    name = "自研"
    needs_frame = True

    def match(self, frame=None, part_id: str = "") -> list[Match]:
        if frame is None:
            raise MatchError("自研识别要先拍照")
        from vision.roi import load_roi
        c = (cfg.get("matcher") or {}).get("own") or {}
        models = load_models(part_id, "" if part_id else c.get("kind", ""))
        count = int((cfg.get("matcher") or {}).get("count", 5))      # 找到这么多个就停（主界面“抓取数”）
        kind = "" if part_id else c.get("kind", "")
        dets = match_parallel(frame.points, models, part_id, kind, load_roi(), min_fitness=c.get("min_fitness", 0.6),
                              max_height=c.get("max_height", 0.06), max_results=count)
        out = []
        for d in dets:
            m = d.model
            out.append(Match(pose=d.pose, side=m.side, score=round(d.score, 3), frame="camera", extra={
                "name": m.name, "part_id": getattr(m, "part_id", ""),
                "fitness": round(d.fitness, 3), "coverage": round(d.coverage, 3), "distinct": round(d.distinct, 3),
                "visible": round(d.visible, 3), "conflict": round(d.conflict, 3),
                "tried": d.tried, "center": d.center, "axes": m.axes,
                "points": np.asarray(m.pcd.points) @ d.pose[:3, :3].T + d.pose[:3, 3]}))
        return out
