"""加分项：环境影响报告——一份计划在"考虑地球天气与太空环境"之后还能完成多少。

说明文档原话："题目没有考虑地球天气和太空天体环境变化，如果可以额外考虑，输出标准结果和考虑之后的结果，可以酌情加分。"
这里对任意一份计划逐任务算三项环境因素，再给出"名义结果"和"考虑环境之后的结果"：

- 月光（太空环境）：观测期间月亮在地平线以上、且目标离月亮不到 moon_sep_deg 度时，天空背景太亮，按观测失败计。
  月亮位置用 DE421 星历（与 Skyfield 校验同一份），目标位置用 SGP4（与窗口计算同一模型），每 step_s 秒采样一次。
- 目标亮度（太空环境）：光学望远镜只能看到足够亮的目标。用漫反射球模型估算目标视星等
  m = m_std + 5·log10(距离 / 1000 km) − 2.5·log10(π·F(φ))，F(φ) = (sin φ + (π − φ)·cos φ) / π，φ 为相位角
  （太阳—目标—测站的夹角）。赛题数据没有目标尺寸，m_std（1000 km、相位角 90° 时的星等）统一取一个可调的典型值，
  暗于 limit_mag 的任务按观测失败计。这一项依赖假设，报告里同时给出几个极限星等下的结果。
- 天气（地球天气）：把计划放到过去 10 年同期每个站的真实逐小时云量里（Open-Meteo 历史再分析，云量 ≤ 30% 算晴），
  观测期间每个小时都晴才算成功，取 10 年平均（environment.evaluate_under_weather）。

"考虑之后的结果"= 去掉被月光、亮度判为失败的任务后再按天气取期望；覆盖和得分都按赛题口径（48 小时间隔）重算。
"""
from __future__ import annotations

import numpy as np

from .config import Config
from .data import Dataset
from .schedule import Schedule, evaluate, score_ref

CLOUD_THRESHOLD = 30.0


def task_geometry(cfg: Config, ds: Dataset, sch: Schedule, step_s: float = 10.0) -> dict:
    """逐任务按 step_s 秒采样：月亮是否在地平线以上、目标离月亮的角距、目标视星等所需的距离与相位角。
    返回每个任务的 最小月距（只看月亮在地平线以上的时刻，否则为 180°）、最大距离、最大相位角。"""
    from sgp4.api import Satrec
    from .visibility import gmst82, julian, moon_ecef, station_ecef, sun_unit_teme, teme_to_ecef
    n = len(sch)
    t0 = np.asarray(sch.start_s, float)
    t1 = t0 + np.asarray(sch.dur_s, float)
    k = np.maximum(np.ceil((t1 - t0) / step_s).astype(int), 1) + 1          # 每个任务的采样点数（含两端）
    owner = np.repeat(np.arange(n), k)
    frac = np.concatenate([np.linspace(0.0, 1.0, m) for m in k])
    sec = t0[owner] + frac * (t1 - t0)[owner]
    jd, fr = julian(cfg, sec)
    theta = gmst82(jd, fr)
    r = np.full((len(sec), 3), np.nan)
    tg = np.asarray(sch.target)[owner]
    order = np.argsort(tg, kind="stable")
    bounds = np.flatnonzero(np.diff(tg[order])) + 1
    for idx in np.split(order, bounds):
        t = int(tg[idx[0]])
        sat = Satrec.twoline2rv(ds.line1[t], ds.line2[t])
        err, rr, _ = sat.sgp4_array(jd[idx], fr[idx])
        rr = np.asarray(rr, float)
        rr[np.asarray(err) != 0] = np.nan
        r[idx] = rr
    r = teme_to_ecef(r, theta)
    pos, up = station_ecef(ds.st_lon, ds.st_lat, ds.st_alt_m)
    st = np.asarray(sch.station)[owner]
    sp, su = pos[st], up[st]
    los = r - sp
    rng = np.linalg.norm(los, axis=1)
    los_u = los / rng[:, None]
    moon = moon_ecef(cfg, sec) - sp
    moon_u = moon / np.linalg.norm(moon, axis=1)[:, None]
    moon_up = np.einsum("nk,nk->n", moon_u, su) > 0
    sep = np.degrees(np.arccos(np.clip(np.einsum("nk,nk->n", los_u, moon_u), -1, 1)))
    sep = np.where(moon_up, sep, 180.0)
    sun = teme_to_ecef(sun_unit_teme(jd, fr), theta)                         # 太阳方向（单位向量，地固系）
    phase = np.degrees(np.arccos(np.clip(np.einsum("nk,nk->n", sun, -los_u), -1, 1)))
    out_sep = np.full(n, 180.0)
    out_rng = np.zeros(n)
    out_phase = np.zeros(n)
    np.minimum.at(out_sep, owner, sep)
    np.maximum.at(out_rng, owner, np.nan_to_num(rng, nan=0.0))
    np.maximum.at(out_phase, owner, np.nan_to_num(phase, nan=0.0))
    return {"moon_sep_min": out_sep, "range_max_km": out_rng, "phase_max_deg": out_phase}


def magnitude(range_km: np.ndarray, phase_deg: np.ndarray, m_std: float) -> np.ndarray:
    """漫反射球的视星等：m_std 是 1000 km、相位角 90° 时的星等。"""
    ph = np.radians(np.clip(phase_deg, 0.0, 179.9))
    f = (np.sin(ph) + (np.pi - ph) * np.cos(ph)) / np.pi
    return m_std + 5.0 * np.log10(np.maximum(range_km, 1.0) / 1000.0) - 2.5 * np.log10(np.maximum(np.pi * f, 1e-6))


def _metrics(cfg: Config, ds: Dataset, sch: Schedule, keep: np.ndarray, cloud: np.ndarray | None) -> dict:
    ev = evaluate(cfg, ds, sch, keep)
    out = {"tasks": int(keep.sum()), "covered": int(ev["covered"]), "score": round(float(ev["score"]), 1),
           "combined": round(float(ev["combined"]), 6)}
    if cloud is not None:
        from .environment import evaluate_under_weather
        sub = Schedule(sch.station[keep], sch.target[keep], sch.start_s[keep], sch.dur_s[keep])
        w = evaluate_under_weather(cfg, ds, sub, cloud, CLOUD_THRESHOLD)
        out["weather_covered_mean"] = round(w["coverage_mean"], 1)
        out["weather_score_mean"] = round(w["score_mean"], 1)
        out["weather_combined_mean"] = round(cfg.w_cov * w["coverage_mean"] / ds.n_targets
                                             + cfg.w_score * w["score_mean"] / score_ref(cfg, ds), 6)
    return out


def report(cfg: Config, ds: Dataset, sch: Schedule, moon_sep_deg: float = 30.0, m_std: float = 6.0,
           limit_mag: float = 15.0, limits=(13.0, 14.0, 15.0, 16.0), weather: bool = True, geom: dict | None = None) -> dict:
    """一份计划的环境影响：每项因素各影响多少任务，名义结果与考虑之后的结果。"""
    g = task_geometry(cfg, ds, sch) if geom is None else geom
    moon_bad = g["moon_sep_min"] < moon_sep_deg
    mag = magnitude(g["range_max_km"], g["phase_max_deg"], m_std)
    dim_bad = mag > limit_mag
    cloud = None
    if weather:
        from .environment import fetch_cloud_history
        cloud = fetch_cloud_history(cfg, ds, verbose=False)
    all_ok = np.ones(len(sch), bool)
    res = {
        "assumptions": {"moon_sep_deg": moon_sep_deg, "m_std": m_std, "limit_mag": limit_mag,
                        "cloud_threshold_pct": CLOUD_THRESHOLD, "weather_years": None if cloud is None else int(cloud.shape[0])},
        "affected_tasks": {"moon": int(moon_bad.sum()), "dim": int(dim_bad.sum()), "moon_or_dim": int((moon_bad | dim_bad).sum())},
        "dim_by_limit": {f"{lm:g}": int((mag > lm).sum()) for lm in limits},
        "nominal": _metrics(cfg, ds, sch, all_ok, cloud),
        "after_moon": _metrics(cfg, ds, sch, ~moon_bad, None),
        "after_moon_dim": _metrics(cfg, ds, sch, ~(moon_bad | dim_bad), cloud),
        "magnitude_pct": {p: round(float(np.percentile(mag, p)), 2) for p in (50, 90, 99)},
    }
    return res


# ---------------------------------------------------------------------------------------------------------------
# 有物理依据的判据（obsplan/skybright.py）：目标视星等 vs 月光下的极限星等。以下都是新函数，不改上面函数的签名与结果。
# 用法：
#   from obsplan.skybright import SkyParams
#   g = env_report.sample_geometry(cfg, ds, station, target, seconds)        # 任意 (站, 目标, 时刻) 采样点的几何量
#   ph = env_report.task_photometry(cfg, ds, sch, SkyParams())              # 每个任务的最小星等余量、是否受月光/太暗
#   w2 = env_report.photometric_windows(cfg, ds, windows, SkyParams())      # 规划用：把看不见的时段从窗口里切掉
#   r = env_report.report_physical(cfg, ds, sch, SkyParams(), weather=True) # 标准结果 vs 考虑之后的结果（物理判据）
# ---------------------------------------------------------------------------------------------------------------

AU_KM = 1.495978707e8


def _sun_moon(cfg: Config, sec: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """时刻 sec 的太阳单位向量、月亮地心位置（地固系）和月相角 α（度，0 = 满月）。"""
    from .visibility import gmst82, julian, moon_ecef, sun_unit_teme, teme_to_ecef
    sec = np.asarray(sec, float)
    jd, fr = julian(cfg, sec)
    sun = teme_to_ecef(sun_unit_teme(jd, fr), gmst82(jd, fr))
    moon = moon_ecef(cfg, sec)
    to_sun = sun * AU_KM - moon
    to_earth = -moon
    cosa = np.einsum("nk,nk->n", to_sun, to_earth) / (np.linalg.norm(to_sun, axis=1) * np.linalg.norm(to_earth, axis=1))
    return sun, moon, np.degrees(np.arccos(np.clip(cosa, -1, 1)))


def sample_geometry(cfg: Config, ds: Dataset, station, target, sec, sun_moon=None) -> dict:
    """(站, 目标, 时刻) 采样点的几何量：目标天顶距、距离、相位角（太阳—目标—测站）、月亮天顶距、目标离月亮的角距、月相角。
    sun_moon：可选，(sun, moon, alpha) 已按 sec 算好的值（窗口切分时按格点复用）。"""
    from sgp4.api import Satrec
    from .visibility import gmst82, julian, station_ecef, teme_to_ecef
    station = np.asarray(station, np.int64)
    target = np.asarray(target, np.int64)
    sec = np.asarray(sec, float)
    jd, fr = julian(cfg, sec)
    r = np.full((len(sec), 3), np.nan)
    order = np.argsort(target, kind="stable")
    bounds = np.flatnonzero(np.diff(target[order])) + 1
    for idx in np.split(order, bounds):
        if len(idx) == 0:
            continue
        t = int(target[idx[0]])
        sat = Satrec.twoline2rv(ds.line1[t], ds.line2[t])
        err, rr, _ = sat.sgp4_array(jd[idx], fr[idx])
        rr = np.asarray(rr, float)
        rr[np.asarray(err) != 0] = np.nan
        r[idx] = rr
    r = teme_to_ecef(r, gmst82(jd, fr))
    pos, up = station_ecef(ds.st_lon, ds.st_lat, ds.st_alt_m)
    sp, su = pos[station], up[station]
    sun, moon, alpha = _sun_moon(cfg, sec) if sun_moon is None else sun_moon
    los = r - sp
    rng = np.linalg.norm(los, axis=1)
    lu = los / rng[:, None]
    mv = moon - sp
    mu = mv / np.linalg.norm(mv, axis=1)[:, None]
    z_obs = np.degrees(np.arccos(np.clip(np.einsum("nk,nk->n", lu, su), -1, 1)))
    z_moon = np.degrees(np.arccos(np.clip(np.einsum("nk,nk->n", mu, su), -1, 1)))
    sep = np.degrees(np.arccos(np.clip(np.einsum("nk,nk->n", lu, mu), -1, 1)))
    phase = np.degrees(np.arccos(np.clip(np.einsum("nk,nk->n", sun, -lu), -1, 1)))
    return {"z_obs": z_obs, "range_km": rng, "phase_deg": phase, "z_moon": z_moon, "sep_deg": sep, "alpha_deg": alpha}


def _margin(g: dict, p) -> tuple[np.ndarray, np.ndarray]:
    """(有月光时的星等余量, 假设没有月亮时的星等余量)。"""
    from .skybright import limiting_mag, moon_sky_nl, target_mag
    m = target_mag(g["range_km"], g["phase_deg"], p.m_std)
    b = moon_sky_nl(g["z_obs"], g["z_moon"], g["sep_deg"], g["alpha_deg"], p.k_ext)
    too_close = (g["z_moon"] < 90.0) & (g["sep_deg"] < p.min_moon_sep_deg)       # 杂散光 / 月面遮挡的硬约束
    return np.where(too_close, -99.0, limiting_mag(g["z_obs"], b, p) - m), limiting_mag(g["z_obs"], 0.0, p) - m


def task_photometry(cfg: Config, ds: Dataset, sch: Schedule, p=None, step_s: float = 10.0) -> dict:
    """逐任务按 step_s 秒采样（含两端），返回每个任务整个观测期间的最小星等余量；
    fail_moon：有月光时余量 < 0 但没有月亮时 ≥ 0（月光造成的失败）；fail_dim：没有月亮也看不见（目标太暗）。"""
    from .skybright import SkyParams
    p = SkyParams() if p is None else p
    n = len(sch)
    t0 = np.asarray(sch.start_s, float)
    t1 = t0 + np.asarray(sch.dur_s, float)
    k = np.maximum(np.ceil((t1 - t0) / step_s).astype(int), 1) + 1
    owner = np.repeat(np.arange(n), k)
    frac = np.concatenate([np.linspace(0.0, 1.0, m) for m in k]) if n else np.zeros(0)
    sec = t0[owner] + frac * (t1 - t0)[owner]
    g = sample_geometry(cfg, ds, np.asarray(sch.station)[owner], np.asarray(sch.target)[owner], sec)
    mg, mg0 = _margin(g, p)
    out, out0 = np.full(n, np.inf), np.full(n, np.inf)
    np.minimum.at(out, owner, np.nan_to_num(mg, nan=-99.0))
    np.minimum.at(out0, owner, np.nan_to_num(mg0, nan=-99.0))
    sep = np.where(g["z_moon"] < 90.0, g["sep_deg"], 180.0)
    sep_min = np.full(n, 180.0)
    np.minimum.at(sep_min, owner, sep)
    bad_geom = np.zeros(n, bool)
    np.logical_or.at(bad_geom, owner, np.isnan(g["range_km"]))
    return {"margin": out, "margin_nomoon": out0, "fail_moon": (out < 0) & (out0 >= 0), "fail_dim": out0 < 0,
            "moon_sep_min": sep_min, "invalid_geometry": bad_geom}   # invalid：SGP4 报错（保守按失败计入 fail_dim）


def _photometric_chunk(args):
    cfg, ds, st, tg, k0, k1, sun_moon_grid, p = args
    n_cells = k1 - k0 + 1
    owner = np.repeat(np.arange(len(k0)), n_cells)
    kk = k0[owner] + (np.arange(len(owner)) - np.repeat(np.cumsum(n_cells) - n_cells, n_cells))
    sun, moon, alpha = (a[kk] for a in sun_moon_grid)
    g = sample_geometry(cfg, ds, st[owner], tg[owner], kk * float(cfg.cell_s), sun_moon=(sun, moon, alpha))
    mg, _ = _margin(g, p)
    return np.nan_to_num(mg, nan=-99.0) >= p.margin_mag


def photometric_windows(cfg: Config, ds: Dataset, w, p=None, workers: int = 6, chunk: int = 20000):
    """规划用：每个窗口逐格（30 秒）算星等余量，把"月光下或本身太暗看不见"的格切掉，剩下的连续段（≥ 最短观测）作为新窗口。
    返回新的 Windows；附加属性 cut_lo / cut_hi 标记新窗口的起点 / 终点是不是被切出来的（按秒精修时不能越过）。"""
    from concurrent.futures import ProcessPoolExecutor
    from .skybright import SkyParams
    from .visibility import Windows
    p = SkyParams() if p is None else p
    grid = np.arange(w.n_samples + 2, dtype=float) * cfg.cell_s
    sm = _sun_moon(cfg, grid)
    st, tg = w.station.astype(np.int64), w.target.astype(np.int64)
    k0, k1 = w.k0.astype(np.int64), w.k1.astype(np.int64)
    jobs = [(cfg, ds, st[i:i + chunk], tg[i:i + chunk], k0[i:i + chunk], k1[i:i + chunk], sm, p)
            for i in range(0, len(k0), chunk)]
    if workers > 1 and len(jobs) > 1:
        import multiprocessing
        from .visibility import _spawn_without_main
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
            with _spawn_without_main():
                res = ex.map(_photometric_chunk, jobs)
            ok = np.concatenate(list(res))
    else:
        ok = np.concatenate([_photometric_chunk(j) for j in jobs]) if jobs else np.zeros(0, bool)
    n_cells = k1 - k0 + 1
    start = np.cumsum(n_cells) - n_cells
    S, T, A, B, CL, CH = [], [], [], [], [], []
    bad_win = np.add.reduceat(~ok, start) > 0 if len(k0) else np.zeros(0, bool)
    keep = ~bad_win
    for i in np.nonzero(bad_win)[0]:
        seg = ok[start[i]:start[i] + n_cells[i]].astype(np.int8)
        d = np.diff(np.concatenate([[0], seg, [0]]))
        for a, b in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0] - 1):
            if b - a >= cfg.min_cells:
                S.append(st[i]); T.append(tg[i]); A.append(k0[i] + a); B.append(k0[i] + b)
                CL.append(a > 0); CH.append(b < n_cells[i] - 1)
    st2 = np.concatenate([st[keep], np.array(S, np.int64)])
    tg2 = np.concatenate([tg[keep], np.array(T, np.int64)])
    a2 = np.concatenate([k0[keep], np.array(A, np.int64)])
    b2 = np.concatenate([k1[keep], np.array(B, np.int64)])
    cl = np.concatenate([np.zeros(keep.sum(), bool), np.array(CL, bool)])
    ch = np.concatenate([np.zeros(keep.sum(), bool), np.array(CH, bool)])
    o = np.lexsort((a2, st2))
    out = Windows(st2[o].astype(w.station.dtype), tg2[o].astype(w.target.dtype), a2[o].astype(w.k0.dtype),
                  b2[o].astype(w.k1.dtype), w.dark, w.n_samples, w.sgp4_failed)
    out.cut_lo, out.cut_hi = cl[o], ch[o]
    out.stats = {"windows_in": int(len(k0)), "windows_touched": int(bad_win.sum()), "windows_out": int(len(o)),
                 "cells_bad": int((~ok).sum()), "cells_total": int(len(ok))}
    return out


def clamp_bounds(pb, sch: Schedule, bounds):
    """按秒精修的可见区间不越过被切出来的窗口端点（photometric_windows 切掉的格）。"""
    from .refine import _task_windows
    L, R = bounds
    w = _task_windows(pb, sch)
    win = pb.win
    if not hasattr(win, "cut_lo"):
        return L, R
    lo = np.where(win.cut_lo[w], pb.w_k0[w] * pb.cfg.cell_s, -np.inf)
    hi = np.where(win.cut_hi[w], pb.w_k1[w] * pb.cfg.cell_s, np.inf)
    return np.maximum(L, lo).astype(np.int64), np.minimum(R, hi).astype(np.int64)


def report_physical(cfg: Config, ds: Dataset, sch: Schedule, p=None, weather: bool = True, cloud=None,
                    phot: dict | None = None) -> dict:
    """同 report()，但月光和亮度用物理判据（目标视星等 vs 极限星等），同时给出固定 30° 判据下的数字作对照。"""
    from .skybright import SkyParams
    p = SkyParams() if p is None else p
    ph = task_photometry(cfg, ds, sch, p) if phot is None else phot
    if weather and cloud is None:
        from .environment import fetch_cloud_history
        cloud = fetch_cloud_history(cfg, ds, verbose=False)
    bad = ph["fail_moon"] | ph["fail_dim"]
    sep30 = ph["moon_sep_min"] < 30.0
    all_ok = np.ones(len(sch), bool)
    return {
        "assumptions": {**p.to_dict(), "cloud_threshold_pct": CLOUD_THRESHOLD,
                        "weather_years": None if cloud is None else int(cloud.shape[0])},
        "affected_tasks": {"moon": int(ph["fail_moon"].sum()), "dim": int(ph["fail_dim"].sum()),
                           "moon_or_dim": int(bad.sum()), "sep30_rule": int(sep30.sum())},
        "nominal": _metrics(cfg, ds, sch, all_ok, cloud),
        "after_moon_dim": _metrics(cfg, ds, sch, ~bad, cloud),
        "after_sep30": _metrics(cfg, ds, sch, ~sep30, None),
        "margin_pct": {q: round(float(np.percentile(ph["margin"], q)), 2) for q in (1, 5, 50)},
    }
