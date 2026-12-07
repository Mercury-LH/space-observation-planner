"""SGP4 传播 + 可见窗口提取。

时间离散：采样点 k = 0..n_cells，对应 start + k*cell_s。任务的起止都落在采样点上，
任务 [a, a+m] 合法 <=> 采样点 a..a+m 全部可见，且相邻采样点之间没有越过 85° 的天顶穿越。
- 仰角下限：同一次过境内仰角是单峰的，两端都 >=10° 则中间也 >=10°；
- 仰角上限：近天顶过境在 30 秒内可能先升过 85° 再落回，对这类采样对做 1 秒加密检查；
- 太阳高度角 30 秒内单调，两端都满足则中间也满足。
"""
from __future__ import annotations

import multiprocessing
import os
import sys
import threading
import time
import types
import tempfile
import zipfile
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sgp4.api import Satrec, SatrecArray, jday

from .config import Config
from .data import Dataset

WGS84_A = 6378.137
WGS84_F = 1 / 298.257223563
_MAIN_LOCK = threading.Lock()


def julian(cfg: Config, seconds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s = cfg.start_dt
    jd0, fr0 = jday(s.year, s.month, s.day, s.hour, s.minute, s.second)
    fr = fr0 + seconds / 86400.0
    whole = np.floor(fr)
    return np.full(seconds.shape, jd0) + whole, fr - whole


def gmst82(jd: np.ndarray, fr: np.ndarray) -> np.ndarray:
    """IAU-82 格林尼治平恒星时（弧度），TEME -> PEF 用的就是它。"""
    tut1 = (jd - 2451545.0 + fr) / 36525.0
    g = (-6.2e-6 * tut1**3 + 0.093104 * tut1**2
         + (876600.0 * 3600 + 8640184.812866) * tut1 + 67310.54841)
    return np.radians((g % 86400.0) / 240.0)


def sun_unit_teme(jd: np.ndarray, fr: np.ndarray) -> np.ndarray:
    """低精度太阳方向（约 0.01°），惯性系近似当作 TEME。"""
    n = jd - 2451545.0 + fr
    L = np.radians((280.460 + 0.9856474 * n) % 360.0)
    g = np.radians((357.528 + 0.9856003 * n) % 360.0)
    lam = L + np.radians(1.915) * np.sin(g) + np.radians(0.020) * np.sin(2 * g)
    eps = np.radians(23.439 - 4.0e-7 * n)
    return np.stack([np.cos(lam), np.cos(eps) * np.sin(lam), np.sin(eps) * np.sin(lam)], -1)


def station_ecef(lon_deg, lat_deg, alt_m):
    lon, lat, h = np.radians(lon_deg), np.radians(lat_deg), np.asarray(alt_m) / 1000.0
    e2 = WGS84_F * (2 - WGS84_F)
    N = WGS84_A / np.sqrt(1 - e2 * np.sin(lat) ** 2)
    pos = np.stack([(N + h) * np.cos(lat) * np.cos(lon), (N + h) * np.cos(lat) * np.sin(lon),
                    (N * (1 - e2) + h) * np.sin(lat)], -1)
    up = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)
    return pos, up


def teme_to_ecef(r: np.ndarray, theta: np.ndarray) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.stack([c * r[..., 0] + s * r[..., 1], -s * r[..., 0] + c * r[..., 1], r[..., 2]], -1)


def elevation_deg(r_ecef: np.ndarray, st_pos: np.ndarray, st_up: np.ndarray) -> np.ndarray:
    d = r_ecef - st_pos
    return np.degrees(np.arcsin(np.clip((d @ st_up) / np.linalg.norm(d, axis=-1), -1, 1)))


def sun_elevation(cfg: Config, ds: Dataset, seconds: np.ndarray) -> np.ndarray:
    """(T, S) 各站太阳高度角。"""
    jd, fr = julian(cfg, seconds)
    sun = teme_to_ecef(sun_unit_teme(jd, fr), gmst82(jd, fr))
    _, up = station_ecef(ds.st_lon, ds.st_lat, ds.st_alt_m)
    return np.degrees(np.arcsin(sun @ up.T))


@dataclass
class Windows:
    station: np.ndarray       # (W,) int16
    target: np.ndarray        # (W,) int32
    k0: np.ndarray            # (W,) int32 首个采样点
    k1: np.ndarray            # (W,) int32 末个采样点（含）
    dark: list                # 每站 [(d0, d1), ...] 采样点区间
    n_samples: int
    sgp4_failed: np.ndarray   # (N,) bool，规划期内 SGP4 报错（如已陨落）

    def save(self, path: Path):
        dk = np.array([(s, a, b) for s, runs in enumerate(self.dark) for a, b in runs], dtype=np.int32).reshape(-1, 3)
        _save_atomic(path, station=self.station, target=self.target, k0=self.k0, k1=self.k1,
                     dark=dk, n_samples=self.n_samples, sgp4_failed=self.sgp4_failed)

    @classmethod
    def load(cls, path: Path, n_stations: int) -> "Windows":
        with np.load(path, allow_pickle=False) as z:
            dark = [[] for _ in range(n_stations)]
            for s, a, b in z["dark"]:
                dark[s].append((int(a), int(b)))
            return cls(z["station"], z["target"], z["k0"], z["k1"], dark, int(z["n_samples"]), z["sgp4_failed"])


def _save_atomic(path, **arrays):
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".windows-", suffix=".tmp", delete=False) as file:
            temporary = Path(file.name)
            np.savez_compressed(file, **arrays)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _runs(edge_ok: np.ndarray, min_len: int):
    """edge_ok (n, T-1)：采样点 k 与 k+1 之间连通。返回 (row, k0, k1)，k1-k0 >= min_len。"""
    n = edge_ok.shape[0]
    pad = np.zeros((n, 1), np.int8)
    d = np.diff(np.concatenate([pad, edge_ok.astype(np.int8), pad], 1), axis=1)
    rs, cs = np.nonzero(d == 1)
    re_, ce = np.nonzero(d == -1)
    length = ce - cs
    keep = length >= min_len
    return rs[keep], cs[keep], ce[keep]


MOON_STEP_S = 30.0


def _moon_exact(cfg: Config, seconds: np.ndarray) -> np.ndarray:
    from skyfield.framelib import itrs
    from .ephemeris import load_de421
    ts, eph = load_de421(cfg.cache_dir)
    s = cfg.start_dt
    t = ts.utc(s.year, s.month, s.day, s.hour, s.minute, s.second + np.asarray(seconds, float))
    return eph["earth"].at(t).observe(eph["moon"]).frame_xyz(itrs).km.T


def moon_ecef(cfg: Config, seconds: np.ndarray) -> np.ndarray:
    """(T, 3) 月亮在地固系（ITRS）中的地心位置，km。
    时刻多时每 MOON_STEP_S 秒精确算一次、中间线性插值：Skyfield 一次算几十万个时刻要占几 GB 内存（多进程时会把内存占满），
    而月亮在地固系里 30 秒只转约 0.13°，插值的弦高误差约 0.2 km，从测站看不到 0.0001°，远小于 0.5° 的月光余量。"""
    sec = np.asarray(seconds, float)
    if sec.size <= 4096:
        return _moon_exact(cfg, sec)
    lo = np.floor(sec.min() / MOON_STEP_S) * MOON_STEP_S
    hi = np.ceil(sec.max() / MOON_STEP_S) * MOON_STEP_S
    grid = np.arange(lo, hi + MOON_STEP_S / 2, MOON_STEP_S)
    idx = np.unique(np.clip(np.floor((sec - lo) / MOON_STEP_S).astype(np.int64), 0, len(grid) - 1))
    need = np.unique(np.concatenate([idx, np.minimum(idx + 1, len(grid) - 1)]))   # 只算用得到的格点
    pos = np.full((len(grid), 3), np.nan)
    pos[need] = _moon_exact(cfg, grid[need])
    return np.column_stack([np.interp(sec, grid[need], pos[need, k]) for k in range(3)])


def _chunk_job(args):
    (cfg, lines, idx0, st_pos, st_up, dark, moon) = args
    sats = [Satrec.twoline2rv(a, b) for a, b in lines]
    T = cfg.n_cells + 1
    sec = np.arange(T, dtype=np.float64) * cfg.cell_s
    jd, fr = julian(cfg, sec)
    theta = gmst82(jd, fr)
    e, r, _ = SatrecArray(sats).sgp4(jd, fr)
    # 外推太远时 SGP4 可能不报错却给出离谱位置（实测有卫星被算到上千万公里外），
    # 30 秒采样还会把这种乱跳的位置"混叠"成一条看似正常的过境曲线。
    # 用 TLE 自身的近地点/远地点做合理性检查，不合理的整颗目标判为外推失败。
    a_km = np.array([(398600.4418 / (s.no_kozai / 60.0) ** 2) ** (1 / 3) for s in sats])
    ecc = np.array([s.ecco for s in sats])
    rn = np.linalg.norm(r, axis=-1)
    implausible = (e == 0) & ((rn < 0.9 * a_km[:, None] * (1 - ecc[:, None]))
                              | (rn > 1.1 * a_km[:, None] * (1 + ecc[:, None])))
    failed = (e != 0).any(1) | implausible.any(1)
    ok_t = (e == 0) & ~failed[:, None]
    if cfg.use_sunlit:
        # 与 Skyfield is_sunlit 同一思路：球形地球，日-星连线被地球挡住即为地影
        sun = sun_unit_teme(jd, fr)                           # (T, 3)
        proj = np.einsum("ntk,tk->nt", r, sun)
        perp2 = np.einsum("ntk,ntk->nt", r, r) - proj**2
        ok_t &= (proj > 0) | (perp2 > (WGS84_A + cfg.sunlit_margin_km) ** 2)
    recef = teme_to_ecef(r, theta[None, :])
    lo, hi = cfg.elev_min + cfg.elev_margin, cfg.elev_max - cfg.elev_margin
    edges, checks = [], []   # checks: (row, station, k) 需要 1 秒加密检查的采样对 (k, k+1)
    moon_units = []
    for j in range(len(st_pos)):
        el = elevation_deg(recef, st_pos[j], st_up[j])
        vis = ok_t & (el >= lo) & (el <= hi) & dark[None, :, j]
        if moon is not None:
            mv = moon - st_pos[j]
            mu_ = mv / np.linalg.norm(mv, axis=1, keepdims=True)
            # 月亮"在地平线以上"也留余量：月出/月落前后 moon_margin_deg 内按已升起处理（与 Skyfield 视高度有约 0.002° 差异）
            moon_up = mu_ @ st_up[j] > -np.sin(np.radians(cfg.moon_margin_deg))
            d = recef - st_pos[j]
            dhat = d / np.linalg.norm(d, axis=-1, keepdims=True)
            cos_sep = np.einsum("ntk,tk->nt", dhat, mu_)
            limit_deg = cfg.moon_sep_deg + cfg.moon_margin_deg
            vis &= ~moon_up[None, :] | (cos_sep <= np.cos(np.radians(limit_deg)))
            moon_units.append(mu_)
            sep = np.degrees(np.arccos(np.clip(cos_sep, -1, 1)))
            step = np.degrees(np.arccos(np.clip(np.einsum("ntk,ntk->nt", dhat[:, :-1], dhat[:, 1:]), -1, 1)))
            # 两次采样之间，弧上任一点离端点不超过 step/2：只有端点离禁区不足 step/2 时才可能擦进去
            # 两个采样点之间月亮可能升起，任一端月亮在地平线以上都要检查
            near_moon = (moon_up[:-1] | moon_up[1:])[None, :] & (np.minimum(sep[:, :-1], sep[:, 1:]) - step / 2 < limit_deg)
        else:
            near_moon = None
        edge = vis[:, :-1] & vis[:, 1:]
        if near_moon is not None:                 # 可能擦进月亮禁区的采样对做 1 秒加密检查
            for row, k in zip(*np.nonzero(edge & near_moon)):
                checks.append((row, j, k))
        # 过境峰值：真实最高点一定在采样峰值两侧各 30 秒内，近天顶时可能越过 85°
        peak = np.zeros_like(vis)
        peak[:, 1:-1] = vis[:, 1:-1] & (el[:, 1:-1] >= el[:, :-2]) & (el[:, 1:-1] >= el[:, 2:]) & (el[:, 1:-1] > 30.0)
        for row, k in zip(*np.nonzero(peak)):
            for kk in (k - 1, k):
                if edge[row, kk]:
                    checks.append((row, j, kk))
        edges.append(edge)
    if checks:
        checks = np.unique(np.array(checks), axis=0)
        fine = np.arange(1, cfg.cell_s, dtype=np.float64)
        for row in np.unique(checks[:, 0]):
            cr = checks[checks[:, 0] == row]
            secs = (cr[:, 2:3] * cfg.cell_s + fine[None, :]).ravel()
            fj, ff = julian(cfg, secs)
            ee, rr, _ = sats[row].sgp4_array(fj, ff)
            rec = teme_to_ecef(rr, gmst82(fj, ff)).reshape(len(cr), len(fine), 3)
            ee = ee.reshape(len(cr), len(fine))
            for n, (_, j, k) in enumerate(cr):
                fel = elevation_deg(rec[n], st_pos[j], st_up[j])
                bad = (ee[n] != 0).any() or (fel > hi).any() or (fel < lo).any()
                if not bad and moon is not None:
                    mu_ = moon_units[j][k]
                    if (moon_units[j][k:k + 2] @ st_up[j] > -np.sin(np.radians(cfg.moon_margin_deg))).any():
                        d = rec[n] - st_pos[j]
                        cs = (d @ mu_) / np.linalg.norm(d, axis=1)
                        bad = (cs > np.cos(np.radians(cfg.moon_sep_deg + cfg.moon_margin_deg))).any()
                if bad:
                    edges[j][row, k] = False
    out = []
    for j, edge in enumerate(edges):
        rows, k0, k1 = _runs(edge, cfg.min_cells)
        out.append((np.full(len(rows), j, np.int16), (rows + idx0).astype(np.int32), k0.astype(np.int32), k1.astype(np.int32)))
    st = np.concatenate([o[0] for o in out])
    tg = np.concatenate([o[1] for o in out])
    a = np.concatenate([o[2] for o in out])
    b = np.concatenate([o[3] for o in out])
    return st, tg, a, b, failed


def _physical_memory() -> int | None:
    """物理内存字节数（Linux 容器里取 cgroup 限额）；拿不到时返回 None。"""
    try:
        if sys.platform == "win32":
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                    (k, ctypes.c_ulonglong) for k in ("total", "avail", "page_total", "page_avail",
                                                      "virtual_total", "virtual_avail", "extended_avail")]

            ms = MemoryStatus()
            ms.length = ctypes.sizeof(ms)
            return ms.total if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)) else None
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        return None
    for limit in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            total = min(total, int(Path(limit).read_text()))
        except (OSError, ValueError):              # 没有这个文件，或写的是 max（不限）
            pass
    return total


def _default_workers() -> int:
    """留两个核给系统；每个进程算一块（200 颗目标）峰值约 0.7 GB，合计不超过内存的一半；
    Windows 的进程池最多 61 个进程。进程数只影响快慢，不影响结果。"""
    n = max(1, (os.cpu_count() or 2) - 2)
    mem = _physical_memory()
    if mem:
        n = min(n, max(1, int(mem * 0.5 / 0.7e9)))
    return min(n, 61) if sys.platform == "win32" else n


@contextmanager
def _spawn_without_main():
    """启动子进程期间临时换掉 __main__，子进程就不会重新执行调用方的主脚本。

    spawn 方式（Windows、macOS 的默认方式，这里各平台统一使用）启动的子进程会按文件路径重新执行
    没有 __spec__ 的主模块。Streamlit 把界面脚本装成这样的 __main__，于是每个子进程都会把界面
    再跑一遍，进程池随之崩溃（BrokenProcessPool）。子进程只需要本模块的 _chunk_job。
    加锁是因为界面的多个会话可能同时算窗口。
    """
    with _MAIN_LOCK:
        main, stub = sys.modules["__main__"], types.ModuleType("__main__")
        sys.modules["__main__"] = stub
        try:
            yield
        finally:
            if sys.modules.get("__main__") is stub:
                sys.modules["__main__"] = main


def compute_windows(cfg: Config, ds: Dataset, workers: int | None = None, verbose=True,
                    keep_short: bool = False) -> Windows:
    """keep_short：同一遍计算里顺带保留比最短观测少一格的窗口（按秒精修的"按秒才可见"候选），
    放在返回值的 short 属性里 (station, target, k0, k1)。"""
    t0 = time.time()
    if keep_short:
        from dataclasses import replace
        full_cfg, cfg = cfg, replace(cfg, obs_min_s=cfg.obs_min_s - cfg.cell_s)
    T = cfg.n_cells + 1
    sec = np.arange(T, dtype=np.float64) * cfg.cell_s
    if cfg.use_sun:
        dark = sun_elevation(cfg, ds, sec) <= cfg.sun_max - cfg.sun_margin
    else:
        dark = np.ones((T, ds.n_stations), bool)
    dark_runs = []
    for j in range(ds.n_stations):
        _, a, b = _runs((dark[:-1, j] & dark[1:, j])[None, :], 1)
        dark_runs.append(list(zip(a.tolist(), b.tolist())))
    st_pos, st_up = station_ecef(ds.st_lon, ds.st_lat, ds.st_alt_m)
    moon = moon_ecef(cfg, sec) if cfg.moon_sep_deg > 0 else None
    chunk = max(1, min(200, int(os.environ.get("OBSPLAN_WINDOW_CHUNK", "200"))))
    jobs = [(cfg, list(zip(ds.line1[i:i + chunk], ds.line2[i:i + chunk])), i, st_pos, st_up, dark, moon)
            for i in range(0, ds.n_targets, chunk)]
    workers = workers or int(os.environ.get("OBSPLAN_WINDOW_WORKERS", "0")) or _default_workers()
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        with _spawn_without_main():               # 子进程在提交任务时启动
            res = ex.map(_chunk_job, jobs)
        res = list(res)
    st = np.concatenate([r[0] for r in res])
    tg = np.concatenate([r[1] for r in res])
    k0 = np.concatenate([r[2] for r in res])
    k1 = np.concatenate([r[3] for r in res])
    failed = np.concatenate([r[4] for r in res])
    short = None
    if keep_short:
        is_short = k1 - k0 < full_cfg.min_cells
        short = (st[is_short], tg[is_short], k0[is_short], k1[is_short])
        st, tg, k0, k1 = st[~is_short], tg[~is_short], k0[~is_short], k1[~is_short]
    order = np.lexsort((k0, st))
    w = Windows(st[order], tg[order], k0[order], k1[order], dark_runs, T, failed)
    w.short = short
    if verbose:
        print(f"[windows] {len(w.k0)} 个窗口, {np.unique(w.target).size} 颗目标可观测, "
              f"SGP4 报错 {failed.sum()} 颗, 用时 {time.time() - t0:.1f}s")
    return w


def _bounds_job(args):
    from .refine import probe_bounds
    cfg, ds, st, tg, k0, k1 = args
    return probe_bounds(cfg, ds, st, tg, k0, k1)


def window_bounds(cfg: Config, ds: Dataset, w: Windows, workers: int | None = None, chunk: int = 20000):
    """网格窗口 w 的按秒真实可见区间 (L, R)，下标与 w 的数组一致（判定、余量都与 refine.probe_bounds 相同）。
    按目标排序后分块、多进程计算。"""
    order = np.argsort(w.target, kind="stable")
    st, tg = w.station[order].astype(np.int64), w.target[order].astype(np.int64)
    k0, k1 = w.k0[order].astype(np.int64), w.k1[order].astype(np.int64)
    cuts = list(range(0, len(order), chunk)) + [len(order)]
    jobs = [(cfg, ds, st[a:b], tg[a:b], k0[a:b], k1[a:b]) for a, b in zip(cuts[:-1], cuts[1:])]
    L, R = np.empty(len(order), np.int64), np.empty(len(order), np.int64)
    with ProcessPoolExecutor(workers or _default_workers(), mp_context=multiprocessing.get_context("spawn")) as ex:
        with _spawn_without_main():
            res = list(ex.map(_bounds_job, jobs))
    for (a, b), (lo, hi) in zip(zip(cuts[:-1], cuts[1:]), res):
        L[order[a:b]], R[order[a:b]] = lo, hi
    return L, R


def _edge_margin_windows(cfg: Config, ds: Dataset, refresh: bool = False) -> Windows:
    """cfg.edge_margin_s = B > 0：在不留余量的窗口上，把两端离真实可见边界不到 B 秒的那一格往里收。
    收完不足 120 秒（4 格）的窗口：剩 3 格的归入短窗口（按秒精修还可能用上），更短的丢掉。"""
    from dataclasses import replace
    B, cell = int(cfg.edge_margin_s), cfg.cell_s
    base_cfg = replace(cfg, edge_margin_s=0)
    base = get_windows(base_cfg, ds, refresh)
    key0 = base_cfg.scenario_key()
    raw = Path(cfg.cache_dir) / f"winbounds_{key0}.npz"           # 不留余量的按秒边界，各个余量共用
    if raw.exists() and not refresh and len(np.load(raw)["L"]) == len(base.k0):
        z = np.load(raw)
        L, R = z["L"], z["R"]
    else:
        t0 = time.time()
        L, R = window_bounds(base_cfg, ds, base)
        _save_atomic(raw, L=L, R=R)
        print(f"[windows] 探查全部 {len(L)} 个窗口的按秒边界，用时 {time.time() - t0:.1f}s")
    from .refine import edge_margin                               # 规划期起点 0 和终点（规范截止时刻）处的规则见那里
    L2, R2 = edge_margin(cfg, ds, base.station, base.target, L, R, B)
    k0 = np.maximum(-(-L2 // cell), base.k0).astype(base.k0.dtype)
    k1 = np.minimum(R2 // cell, base.k1).astype(base.k1.dtype)
    keep = k1 - k0 >= cfg.min_cells
    demote = k1 - k0 == cfg.min_cells - 1
    sp = Path(cfg.cache_dir) / f"short_{key0}.npz"               # 不留余量时的短窗口；有的缓存只存了窗口文件
    if sp.exists():
        z = np.load(sp)
        short0 = tuple(z[n] for n in ("station", "target", "k0", "k1"))
    else:
        short0 = compute_windows(base_cfg, ds, keep_short=True).short
        _save_atomic(sp, **dict(zip(("station", "target", "k0", "k1"), short0)))
    short = tuple(np.concatenate([s0, a[demote]]) for s0, a in
                  zip(short0, (base.station, base.target, k0, k1)))
    idx = np.nonzero(keep)[0]
    idx = idx[np.lexsort((k0[idx], base.station[idx]))]
    w = Windows(base.station[idx], base.target[idx], k0[idx], k1[idx], base.dark, base.n_samples, base.sgp4_failed)
    w.short = short
    moved = int(((k0 != base.k0) | (k1 != base.k1)).sum())
    print(f"[windows] 边界余量 {B} 秒：{moved} 个窗口往里收了一格，其中 {int(demote.sum())} 个降为短窗口、"
          f"{int((~keep & ~demote).sum())} 个丢掉；剩 {len(idx)} 个窗口、{np.unique(w.target).size} 颗目标可观测")
    return w


def _clip_end(cfg: Config, w: Windows) -> Windows:
    """窗口的末个采样点不超过 cfg.end_s（默认规划期的最后 1 秒 8/7 0:00 不在规范范围里，贴着终点的窗口少一格）；
    少一格后不够最短观测的窗口去掉。缓存里存的是没截的窗口，读回或算完都在这里截。"""
    kmax = cfg.end_s // cfg.cell_s
    if len(w.k1) == 0 or int(w.k1.max()) <= kmax:
        return w
    k1 = np.minimum(w.k1, kmax).astype(w.k1.dtype)
    keep = k1 - w.k0 >= cfg.min_cells
    out = Windows(w.station[keep], w.target[keep], w.k0[keep], k1[keep], w.dark, w.n_samples, w.sgp4_failed)
    if hasattr(w, "short"):
        out.short = w.short
    return out


def get_windows(cfg: Config, ds: Dataset, refresh=False) -> Windows:
    path = Path(cfg.cache_dir) / f"windows_{cfg.scenario_key()}.npz"
    if path.exists() and not refresh:
        try:
            return _clip_end(cfg, Windows.load(path, ds.n_stations))
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
            path.rename(path.with_suffix(f".corrupt-{time.time_ns()}.npz"))
    path.parent.mkdir(parents=True, exist_ok=True)
    w = _edge_margin_windows(cfg, ds, refresh) if cfg.edge_margin_s > 0 else compute_windows(cfg, ds, keep_short=True)
    w.save(path)
    st, tg, k0, k1 = w.short
    _save_atomic(path.with_name(f"short_{cfg.scenario_key()}.npz"), station=st, target=tg, k0=k0, k1=k1)
    return _clip_end(cfg, w)
