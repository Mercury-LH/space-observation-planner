"""主办方提交格式规范 v3.0（2026-11-23，原文见仓库 docs/官方提交格式规范_v3.0.md）：导出提交用的 JSON，并按规范复算得分。

导出：`to_records` / `write_json`。生成 JSON 数组，每条有 noradId、siteCode、startTime、endTime 四个字段；
先按站点分组（site_1 … site_10），组内按开始时间升序。

复算：`score_submission`。按规范逐条判为正常、软错误或硬错误，再算有效得分、错误率系数和最终得分。

规范里的"预报窗口"由主办方给出，我们拿不到。这里用 Skyfield 逐秒重算来近似，判定条件与 validator.py 相同：
仰角 10–85°、站点太阳高度角 < −6°、目标受照、轨道外推可信（不考虑月光，规范里没有）。
规范没写清楚的地方，除 48 小时一条外都取更严的理解，算出来的分只会偏低：
  - 偏差：观测落在预报窗口外的秒数，开始早于窗口起点、结束晚于窗口终点两端相加；
  - 有效时长：观测与预报窗口的交集。即使偏差 ≤ 1 秒，交集不足 120 秒也判硬错误；
  - 偏差超过 5 秒一律判硬错误（规范原文是"超过 5 秒且无有效交集"）；
  - 30 秒切换、48 小时冷却都从此前同站（同卫星）观测中最晚的结束时刻算到这一条开始，违规的算后一条。
    按开始时间排序后，被前面一条长观测整个盖住的观测也会被查出来；
  - 48 小时：规范 7.3 前两句按"相邻两次"判，第三句说"第二次起都不计分"。默认只判违规的那一条；
    cascade_48h=True 时，该卫星从这一条起之后的观测都判硬错误；
  - 覆盖卫星数（错误率的分母）：方案里至少有一条不是硬错误的卫星数。规范第 9 节的示例只说明未知编号不算、
    有软错误的算，"只有硬错误的已知卫星算不算"它分不出来；这里取不算（分母更小、系数更低），
    把"编号认得出就算"的结果另外给出（factor_loose、final_score_loose）。
逐秒判定只看整秒，窗口边界的真实位置在相邻两个整秒之间，所以这里的偏差最多比真实值多算不到 1 秒。
格式已判硬错误的记录（编号、站点、时间格式不对或超出时间范围）不再计算逐秒可见性。

shrink_s > 0 表示把每个预报窗口的两端各收紧这么多秒，用来估计：如果主办方的窗口比我们算的短几秒，会丢多少分。
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from sgp4.api import Satrec

from .config import SPEC_END_UTC, SPEC_START_UTC, Config
from .data import Dataset
from .schedule import Schedule, score_ref, task_score

SPEC_VERSION = "v3.0"
SPEC_START = SPEC_START_UTC + "Z"               # 规范第 4 节：时间范围（含两端），定义在 config.py
SPEC_END = SPEC_END_UTC + "Z"
TOL_NORMAL_S = 1.0                              # 偏差 ≤ 1 秒正常计分
TOL_SOFT_S = 5.0                                # 1–5 秒为软错误（该条 ×50%），超过 5 秒为硬错误
SOFT_FACTOR = 0.5
FIELDS = ("noradId", "siteCode", "startTime", "endTime")
TIME_FMT = "%Y-%m-%dT%H:%M:%SZ"
_TIME_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?Z$")

NORMAL, SOFT, HARD = "正常", "软错误", "硬错误"
NOT_5_DIGIT = "noradId 不是 5 位数（按只认 5 位编号的理解）"


def _utc(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(timezone.utc)


def site_code(j: int) -> str:
    """站点下标（从 0 起）→ 规范的站点编码。规范第 3 节的 10 个站与站址文件的顺序、坐标一一对应。"""
    return f"site_{int(j) + 1}"


# ---------------------------------------------------------------- 导出

def to_records(cfg: Config, ds: Dataset, sch: Schedule) -> list[dict]:
    """计划 → 规范格式的观测列表（已按站点分组、组内按开始时间升序）。起止时刻取整到秒。"""
    t0 = cfg.start_dt
    start = np.rint(np.asarray(sch.start_s, float)).astype(np.int64)
    end = np.rint(np.asarray(sch.start_s, float) + np.asarray(sch.dur_s, float)).astype(np.int64)
    order = np.lexsort((start, sch.station))
    return [{"noradId": int(ds.satnum[sch.target[i]]),
             "siteCode": site_code(sch.station[i]),
             "startTime": (t0 + timedelta(seconds=int(start[i]))).strftime(TIME_FMT),
             "endTime": (t0 + timedelta(seconds=int(end[i]))).strftime(TIME_FMT)} for i in order]


def fit_to_range(cfg: Config, sch: Schedule, spec_start: str = SPEC_START,
                 spec_end: str = SPEC_END) -> tuple[Schedule, dict]:
    """把计划裁进规范的时间范围（含两端）：跨出范围的任务裁掉超出的部分，裁完仍不短于最短观测时长的保留，
    否则删掉。只缩短、不挪动，所以 30 秒切换、48 小时间隔、可见性和边界余量都仍然满足，代价只是这几条短了
    几秒（删掉的任务会让覆盖变少，返回值里有条数）。
    规划期是 8/1 0 点到 8/7 0 点，规范的截止是 8/6 23:59:59，最好计划有几条正好结束在 8/7 0 点，裁 1 秒即可。"""
    t0 = cfg.start_dt
    lo = int(round((_utc(spec_start) - t0).total_seconds()))
    hi = int(round((_utc(spec_end) - t0).total_seconds()))
    s = np.rint(np.asarray(sch.start_s, float)).astype(np.int64)
    e = np.rint(np.asarray(sch.start_s, float) + np.asarray(sch.dur_s, float)).astype(np.int64)
    ns, ne = np.maximum(s, lo), np.minimum(e, hi)
    keep = ne - ns >= cfg.obs_min_s
    trimmed = keep & ((ns != s) | (ne != e))
    out = Schedule(np.asarray(sch.station)[keep], np.asarray(sch.target)[keep], ns[keep], (ne - ns)[keep],
                   algo=sch.algo, runtime_s=sch.runtime_s, info=dict(sch.info))
    return out, {"trimmed": int(trimmed.sum()), "dropped": int((~keep).sum()),
                 "trimmed_s": int(((ns - s) + (e - ne))[trimmed].sum())}


def fit_applies(cfg: Config) -> bool:
    """规划期的起点在规范的时间范围里（默认规划期就是）：这时 `plan` 自动把计划裁进范围。
    起点在范围外的场景（例如 10 月口径的泛化检验）不裁，否则整份计划都会被删掉。"""
    return _utc(SPEC_START) <= cfg.start_dt <= _utc(SPEC_END)


def fit_note(fi: dict) -> str:
    return f"按规范时间范围裁短 {fi['trimmed']} 条（共 {fi['trimmed_s']} 秒）、删掉 {fi['dropped']} 条"


def write_json(cfg: Config, ds: Dataset, sch: Schedule, path: str | Path) -> dict:
    """写出提交文件（UTF-8、JSON 数组），返回需要提醒的情况：编号不是 5 位的条数、超出规范时间范围的条数。"""
    recs = to_records(cfg, ds, sch)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(recs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lo, hi = _utc(SPEC_START), _utc(SPEC_END)
    return {"path": str(path), "records": len(recs),
            "not_5_digit": sum(len(str(r["noradId"])) != 5 for r in recs),
            "six_digit": sum(len(str(r["noradId"])) > 5 for r in recs),
            "out_of_range": sum(not (lo <= _utc(r["startTime"]) and _utc(r["endTime"]) <= hi) for r in recs)}


def load_json(path: str | Path) -> list:
    """读提交文件。规范示例里有整行的 // 注释，标准 JSON 不允许；读不进来时去掉整行注释再试一次。"""
    text = Path(path).read_text(encoding="utf-8-sig")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = json.loads("\n".join(ln for ln in text.splitlines() if not ln.lstrip().startswith("//")))
    if isinstance(data, dict):
        data = data.get("observations", data.get("tasks", []))
    if not isinstance(data, list):
        raise ValueError("提交文件应为 JSON 数组")
    return data


# ---------------------------------------------------------------- 逐条格式检查

@dataclass
class Parsed:
    """逐条解析结果。station / target 为 −1、start_s / end_s 为 nan 表示这一条解析不出来。"""
    station: np.ndarray
    target: np.ndarray
    start_s: np.ndarray            # 相对 cfg.start_dt 的秒数
    end_s: np.ndarray
    hard: list                     # 每条的硬错误原因（列表）
    warnings: dict = field(default_factory=dict)


def parse_records(cfg: Config, ds: Dataset, rows: list, spec_start: str = SPEC_START,
                  spec_end: str = SPEC_END, five_digit_only: bool = False) -> Parsed:
    """按规范第 2–4、10 节检查每一条：字段齐全、类型、编号和站点认得出、时间格式、时间范围。
    排序要求单独统计在 warnings 里（规范没说排序不对怎么罚）。
    five_digit_only=True：按"主办方只认 5 位编号"的理解，不是 5 位的编号判硬错误（默认只提醒）。"""
    n = len(rows)
    idx = {int(s): i for i, s in enumerate(ds.satnum)}
    sites = {site_code(j): j for j in range(ds.n_stations)}
    t0 = cfg.start_dt
    lo, hi = (_utc(spec_start) - t0).total_seconds(), (_utc(spec_end) - t0).total_seconds()
    st, tg = np.full(n, -1, np.int64), np.full(n, -1, np.int64)
    a, b = np.full(n, np.nan), np.full(n, np.nan)
    hard = [[] for _ in range(n)]
    warn = defaultdict(int)
    for k, r in enumerate(rows):
        if not isinstance(r, dict) or any(f not in r for f in FIELDS):
            hard[k].append("缺少必填字段")
            continue
        nid = r["noradId"]
        if isinstance(nid, bool) or not isinstance(nid, int):
            hard[k].append("noradId 不是整数")
        elif nid not in idx:
            hard[k].append("未知卫星编号")
        else:
            tg[k] = idx[nid]
            if five_digit_only and len(str(nid)) != 5:
                hard[k].append(NOT_5_DIGIT)
            elif len(str(nid)) > 5:
                warn["noradId 超过 5 位（Alpha-5 编号转成的数字，写法待主办方确认）"] += 1
            elif len(str(nid)) < 5:
                warn["noradId 不足 5 位（整数没有前导 0）"] += 1
        if not isinstance(r["siteCode"], str) or r["siteCode"] not in sites:
            hard[k].append("未知站点编码")
        else:
            st[k] = sites[r["siteCode"]]
        ts = [r["startTime"], r["endTime"]]
        if not all(isinstance(x, str) and _TIME_RE.match(x) for x in ts):
            hard[k].append("时间格式不对（须为 ISO 8601 UTC，以 Z 结尾）")
            continue
        try:
            a[k], b[k] = ((_utc(x) - t0).total_seconds() for x in ts)
        except ValueError:
            hard[k].append("时间格式不对（须为 ISO 8601 UTC，以 Z 结尾）")
            a[k] = b[k] = np.nan
            continue
        if b[k] <= a[k]:
            hard[k].append("结束时间不晚于开始时间")
        if a[k] < lo or b[k] > hi:
            hard[k].append("超出规定时间范围")
    # 排序：同一站点连续排列、站点按 site_1 … 的顺序、组内开始时间升序
    seq = [st[k] for k in range(n) if st[k] >= 0]
    if seq:
        groups = [s for i, s in enumerate(seq) if i == 0 or s != seq[i - 1]]
        if len(groups) != len(set(groups)):
            warn["同一站点的观测没有连续排列"] += 1
        elif groups != sorted(groups):
            warn["站点分组没有按 site_1、site_2 … 的顺序"] += 1
    for j in range(ds.n_stations):
        k = np.nonzero((st == j) & np.isfinite(a))[0]
        if np.any(np.diff(a[k]) < 0):
            warn["组内没有按开始时间升序"] += 1
    return Parsed(st, tg, a, b, hard, dict(warn))


def resource_errors(cfg: Config, p: Parsed, cascade_48h: bool = False) -> list:
    """规范第 7.1、7.3 节：同站相邻观测间隔 < 30 秒、同一卫星相邻观测间隔 < 48 小时，都判后一条为硬错误。
    按开始时间排序后，拿每一条的开始和此前所有观测中最晚的结束比（不只是前一条），重叠的观测都能查出来。"""
    hard = [[] for _ in range(len(p.station))]
    ok_t = np.isfinite(p.start_s) & np.isfinite(p.end_s)
    for key, arr, gap, why in ((0, p.station, cfg.switch_s, "同站相邻观测间隔不足 30 秒"),
                               (1, p.target, cfg.repeat_gap_h * 3600, "同一卫星相邻观测间隔不足 48 小时")):
        for v in np.unique(arr[(arr >= 0) & ok_t]):
            k = np.nonzero((arr == v) & ok_t)[0]
            k = k[np.argsort(p.start_s[k], kind="stable")]
            broken = False
            last_end = p.end_s[k[0]]
            for y in k[1:]:
                bad = p.start_s[y] < last_end + gap
                if key == 1 and cascade_48h:
                    broken |= bad
                    bad = broken
                if bad:
                    hard[y].append(why)
                last_end = max(last_end, p.end_s[y])
    return hard


# ---------------------------------------------------------------- 预报窗口（Skyfield 逐秒近似）

def visibility_masks(cfg: Config, ds: Dataset, station: np.ndarray, target: np.ndarray,
                     first_s: np.ndarray, last_s: np.ndarray, verbose: bool = False) -> list:
    """每条观测在整秒 first_s … last_s（相对 cfg.start_dt）上是否满足观测条件，逐秒用 Skyfield 计算。
    判定与 validator.validate 相同：仰角 [elev_min, elev_max]、站点太阳高度角 < sun_max、目标受照、轨道可信。"""
    from skyfield.api import EarthSatellite, wgs84

    from .validator import SUN_CHUNK, _ephemeris_dir, _sky

    ts, eph = _sky(_ephemeris_dir(cfg))
    earth, sun = eph["earth"], eph["sun"]
    st0 = cfg.start_dt
    n = len(station)
    secs = [np.arange(int(first_s[i]), int(last_s[i]) + 1, dtype=float) for i in range(n)]
    ok = [np.ones(len(s), bool) for s in secs]

    def times(x):
        return ts.utc(st0.year, st0.month, st0.day, st0.hour, st0.minute, st0.second + x)

    sites = [wgs84.latlon(float(ds.st_lat[j]), float(ds.st_lon[j]), elevation_m=float(ds.st_alt_m[j]))
             for j in range(ds.n_stations)]
    if cfg.use_sun:
        for j in range(ds.n_stations):
            idx = np.nonzero(station == j)[0]
            if len(idx) == 0:
                continue
            allx = np.concatenate([secs[i] for i in idx])
            alt = np.concatenate([(earth + sites[j]).at(times(allx[c:c + SUN_CHUNK])).observe(sun).apparent()
                                  .altaz()[0].degrees for c in range(0, len(allx), SUN_CHUNK)])
            pos = 0
            for i in idx:
                m = len(secs[i])
                ok[i] &= alt[pos:pos + m] < cfg.sun_max
                pos += m
    by_target = defaultdict(list)
    for i in range(n):
        by_target[int(target[i])].append(i)
    for done, (t, idx) in enumerate(by_target.items()):
        sat = EarthSatellite(ds.line1[t], ds.line2[t], ts=ts)
        raw = Satrec.twoline2rv(ds.line1[t], ds.line2[t])
        a_km = (398600.4418 / (raw.no_kozai / 60.0) ** 2) ** (1 / 3)
        allx = np.concatenate([secs[i] for i in idx])
        tt = times(allx)
        geo = sat.at(tt)
        rn = np.linalg.norm(geo.position.km, axis=0)
        good = np.isfinite(rn) & (rn >= 0.9 * a_km * (1 - raw.ecco)) & (rn <= 1.1 * a_km * (1 + raw.ecco))
        if cfg.use_sunlit:
            good &= geo.is_sunlit(eph)
        pos = 0
        for i in idx:
            m = len(secs[i])
            sl = slice(pos, pos + m)
            pos += m
            alt = (sat - sites[int(station[i])]).at(tt[sl]).altaz()[0].degrees
            ok[i] &= good[sl] & (alt >= cfg.elev_min) & (alt <= cfg.elev_max)
        if verbose and (done + 1) % 2000 == 0:
            print(f"  [复算] 已算 {done + 1}/{len(by_target)} 颗目标", flush=True)
    return ok


def judge_window(start: float, end: float, first: int, ok: np.ndarray, shrink_s: float = 0.0) -> tuple:
    """在逐秒可见性 ok（整秒 first, first+1, … 上的布尔数组）里找与观测 [start, end] 交集最大的预报窗口，
    返回 (有交集, 偏差秒数, 有效时长秒数)。偏差是观测落在这个窗口外的秒数（两端相加）。
    shrink_s 把窗口两端各收紧这么多秒；碰到数组两头的窗口，真实边界在数组之外，那一端不收紧。"""
    last = first + len(ok) - 1
    v = np.concatenate([[False], ok, [False]]).astype(np.int8)
    d = np.diff(v)
    ra = np.nonzero(d == 1)[0] + first                 # 每段连续可见的第一秒
    rb = np.nonzero(d == -1)[0] - 1 + first            # 最后一秒
    if len(ra) == 0:
        return False, np.inf, 0.0
    ra = np.where(ra > first, ra + shrink_s, ra).astype(float)
    rb = np.where(rb < last, rb - shrink_s, rb).astype(float)
    keep = ra <= rb
    ra, rb = ra[keep], rb[keep]
    if len(ra) == 0:
        return False, np.inf, 0.0
    inter = np.minimum(end, rb) - np.maximum(start, ra)
    k = int(np.argmax(inter))
    if inter[k] < 0:
        return False, np.inf, 0.0
    dev = max(0.0, ra[k] - start) + max(0.0, end - rb[k])
    return True, float(dev), float(inter[k])


def judge_intervals(start: float, end: float, wins: np.ndarray, shrink_s: float = 0.0) -> tuple:
    """和 judge_window 一样，但预报窗口直接给出（wins 是 (k, 2) 的起止秒数，例如主办方的预报窗口文件）。"""
    if len(wins) == 0:
        return False, np.inf, 0.0
    ra, rb = wins[:, 0] + shrink_s, wins[:, 1] - shrink_s
    keep = ra <= rb
    ra, rb = ra[keep], rb[keep]
    if len(ra) == 0:
        return False, np.inf, 0.0
    inter = np.minimum(end, rb) - np.maximum(start, ra)
    k = int(np.argmax(inter))
    if inter[k] < 0:
        return False, np.inf, 0.0
    dev = max(0.0, ra[k] - start) + max(0.0, end - rb[k])
    return True, float(dev), float(inter[k])


def forecast_windows(cfg: Config, ds: Dataset, forecasts: list) -> dict:
    """预报窗口列表（与提交文件同样的四个字段）→ {(目标下标, 站点下标): (k, 2) 起止秒数}。认不出的条目报错。"""
    idx = {int(s): i for i, s in enumerate(ds.satnum)}
    sites = {site_code(j): j for j in range(ds.n_stations)}
    out = defaultdict(list)
    for n, r in enumerate(forecasts):
        if not isinstance(r, dict) or any(f not in r for f in FIELDS):
            raise ValueError(f"预报窗口第 {n + 1} 条缺少字段")
        if r["noradId"] not in idx or r["siteCode"] not in sites:
            raise ValueError(f"预报窗口第 {n + 1} 条的卫星编号或站点认不出")
        a, b = ((_utc(r[k]) - cfg.start_dt).total_seconds() for k in ("startTime", "endTime"))
        if not b > a:
            raise ValueError(f"预报窗口第 {n + 1} 条结束不晚于开始")
        out[idx[r["noradId"]], sites[r["siteCode"]]].append((a, b))
    return {k: np.array(sorted(v), float) for k, v in out.items()}


# ---------------------------------------------------------------- 计分

def classify(cfg: Config, overlap: bool, dev: float, eff: float) -> tuple[str, str | None]:
    """规范第 7.2、7.4 节：按偏差和有效时长判一条观测的状态，返回 (状态, 原因)。"""
    if not overlap:
        return HARD, "与预报窗口没有交集"
    if dev > TOL_SOFT_S:
        return HARD, "偏差超过 5 秒"
    if eff < cfg.obs_min_s:
        return HARD, "有效时长不足 120 秒"
    if dev > TOL_NORMAL_S:
        return SOFT, "偏差 1–5 秒"
    return NORMAL, None


def summarize(cfg: Config, priority: np.ndarray, target: np.ndarray, status: list, eff: np.ndarray,
              n_targets_total: int, ref: float) -> dict:
    """规范第 8 节：单条得分 = 优先级分 × 时长得分，软错误 ×50%、硬错误 0 分；
    错误率系数 = max(0, 1 − (硬错误数 + 软错误数) / 覆盖卫星数)；最终得分 = 有效得分之和 × 错误率系数。
    覆盖卫星数取至少有一条不是硬错误的卫星数（covered_scoring）；按"编号认得出就算"（covered）
    算出的系数和最终得分放在 factor_loose、final_score_loose 里，只作对照。
    priority 是每条的优先级分（未知编号填 0），target 是每条的目标下标（未知编号为 −1）。"""
    status = np.asarray(status, dtype=object)
    base = task_score(cfg, np.asarray(priority, float), np.asarray(eff, float))
    got = np.where(status == NORMAL, base, np.where(status == SOFT, SOFT_FACTOR * base, 0.0))
    target = np.asarray(target)
    covered = len(np.unique(target[target >= 0]))
    cov_ok = len(np.unique(target[(target >= 0) & (status != HARD)]))
    n_soft, n_hard = int((status == SOFT).sum()), int((status == HARD).sum())
    n_err = n_soft + n_hard
    factor = max(0.0, 1.0 - n_err / cov_ok) if cov_ok else 0.0
    factor_loose = max(0.0, 1.0 - n_err / covered) if covered else 0.0
    valid = float(got.sum())
    final = valid * factor
    return {"records": int(len(status)), "covered": covered, "covered_scoring": cov_ok,
            "normal": int((status == NORMAL).sum()), "soft": n_soft, "hard": n_hard,
            "valid_score": valid, "factor": factor, "final_score": final,
            "factor_loose": factor_loose, "final_score_loose": valid * factor_loose,
            "combined": cfg.w_cov * cov_ok / n_targets_total + cfg.w_score * final / ref,
            "task_score": got}


def score_submission(cfg: Config, ds: Dataset, rows: list, shrinks=(0.0,), cascade_48h: bool = False,
                     verbose: bool = False, spec_start: str = SPEC_START, spec_end: str = SPEC_END,
                     forecasts: list | None = None, five_digit_only: bool = False) -> dict:
    """按规范 v3.0 复算一份提交（rows 为 load_json 读出的列表）。逐秒可见性只算一次，shrinks 里每个收紧秒数各出一份结果。
    forecasts：给出预报窗口列表（例如主办方的预报窗口文件）时直接用它，不再用 Skyfield 逐秒近似。

    返回 {"parsed": Parsed, "reports": [每个 shrink 一份汇总], "details": [每个 shrink 一份逐条明细]}。
    汇总里 reasons 是各原因的条数（一条有多个原因时都计入，状态按最重的算）。"""
    p = parse_records(cfg, ds, rows, spec_start, spec_end, five_digit_only)
    res_hard = resource_errors(cfg, p, cascade_48h)
    n = len(rows)
    fmt_ok = np.array([not h for h in p.hard], bool)          # 格式已判硬错误的不再算逐秒可见性
    vis = np.nonzero(fmt_ok & (p.station >= 0) & (p.target >= 0) & np.isfinite(p.start_s)
                     & np.isfinite(p.end_s) & (p.end_s > p.start_s))[0]
    pad = int(np.ceil(TOL_SOFT_S + max(shrinks, default=0.0))) + 2
    first = np.floor(p.start_s[vis]).astype(np.int64) - pad
    last = np.ceil(p.end_s[vis]).astype(np.int64) + pad
    fw = None if forecasts is None else forecast_windows(cfg, ds, forecasts)
    if fw is not None:
        masks = []
    else:
        masks = visibility_masks(cfg, ds, p.station[vis], p.target[vis], first, last, verbose) if len(vis) else []
    pri = np.where(p.target >= 0, ds.priority[np.maximum(p.target, 0)], 0.0)
    ref = score_ref(cfg, ds)
    reports, details = [], []
    for sh in shrinks:
        status = [HARD] * n
        reasons = [list(p.hard[k]) + list(res_hard[k]) for k in range(n)]
        dev, eff = np.full(n, np.nan), np.zeros(n)
        for m, k in enumerate(vis):
            if fw is None:
                ov, dev[k], eff[k] = judge_window(p.start_s[k], p.end_s[k], int(first[m]), masks[m], sh)
            else:
                wins = fw.get((int(p.target[k]), int(p.station[k])), np.zeros((0, 2)))
                ov, dev[k], eff[k] = judge_intervals(p.start_s[k], p.end_s[k], wins, sh)
            s, why = classify(cfg, ov, dev[k], eff[k])
            if why:
                reasons[k].append(why)
            status[k] = HARD if (p.hard[k] or res_hard[k]) else s
        rep = summarize(cfg, pri, p.target, status, eff, ds.n_targets, ref)
        cnt = defaultdict(int)
        for r in reasons:
            for w in r:
                cnt[w] += 1
        got = rep.pop("task_score")
        rep.update(shrink_s=float(sh), reasons=dict(sorted(cnt.items(), key=lambda x: -x[1])),
                   warnings=p.warnings, cascade_48h=cascade_48h, spec=SPEC_VERSION)
        reports.append(rep)
        details.append({"status": status, "reasons": reasons, "deviation_s": dev, "effective_s": eff,
                        "score": got})
    return {"parsed": p, "reports": reports, "details": details}


def details_rows(rows: list, det: dict) -> list[dict]:
    """逐条明细，便于另存为 CSV：原始四个字段 + 状态、原因、偏差、有效时长、得分。"""
    out = []
    for k, r in enumerate(rows):
        r = r if isinstance(r, dict) else {}
        out.append({**{f: r.get(f, "") for f in FIELDS}, "status": det["status"][k],
                    "reasons": "；".join(det["reasons"][k]),
                    "deviation_s": "" if not np.isfinite(det["deviation_s"][k]) else f"{det['deviation_s'][k]:g}",
                    "effective_s": f"{det['effective_s'][k]:g}", "score": f"{det['score'][k]:.4f}"})
    return out


# ---------------------------------------------------------------- 网页交付（obsplan/worker.py、obsplan/api.py 用）
# 网页后台原来有一套自己的评分（feat/product-experience 分支），整合时统一成本文件这一套，口径见文件开头；
# 下面保留那套的接口名（records、to_schedule、parse_json 等），并把复算结果转成网页结果页读的格式。

START = _utc(SPEC_START)
END = _utc(SPEC_END)
END_EXCLUSIVE = END + timedelta(seconds=1)
POLICY = {
    "version": "v3.0-scheme-h-1",
    "document": "主办方提交格式规范 v3.0（2026-11-23）",
    "forecast": "主办方的预报窗口拿不到时，用 Skyfield 逐秒近似：仰角 10–85°、站点太阳高度角 < −6°、目标受照",
    "deviation": "观测落在预报窗口外的秒数，开始和结束两端相加",
    "over_5s": "偏差超过 5 秒一律判硬错误",
    "short_overlap": "与预报窗口的交集不足 120 秒判硬错误",
    "adjacency": "30 秒切换、48 小时间隔：与此前同站（同卫星）所有记录中最晚的结束时刻比，违规的算后一条",
    "coverage": "错误率的分母：至少有一条不是硬错误的卫星数",
    "norad_id": "目录里认得出的整数编号都接受；不是 5 位的给出提醒，并另算主办方不认时的分数",
}
_STATUS_EN = {NORMAL: "normal", SOFT: "soft", HARD: "hard"}


def utc(value: datetime) -> str:
    return value.astimezone(timezone.utc).strftime(TIME_FMT)


def json_bytes(value) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def parse_json(data: str | bytes) -> list:
    """严格读 JSON 数组：不允许 NaN/Infinity、不允许同一对象里字段重复（网页上传和下载自检用）。"""
    def reject(value):
        raise ValueError(f"JSON 不允许 {value}")

    def unique(pairs):
        out = {}
        for key, value in pairs:
            if key in out:
                raise ValueError(f"重复 JSON 字段：{key}")
            out[key] = value
        return out

    if isinstance(data, bytes):
        data = data.decode("utf-8-sig")
    value = json.loads(data, parse_constant=reject, object_pairs_hook=unique)
    if not isinstance(value, list):
        raise ValueError("提交文件必须为标准 JSON 数组")
    return value


def records(cfg: Config, ds: Dataset, sch: Schedule) -> list[dict]:
    """导出提交记录（to_records），并确认起止都是整秒、都在规范时间范围里；不满足就报错，不静默修改。
    计划要先经 fit_to_range（它会取整并裁进范围）。"""
    a = np.asarray(sch.start_s, float)
    d = np.asarray(sch.dur_s, float)
    if not (np.isfinite(a).all() and np.isfinite(d).all() and np.all(a == np.rint(a)) and np.all(d == np.rint(d))):
        raise ValueError("提交计划的起止时间必须是整秒")
    out = to_records(cfg, ds, sch)
    for r in out:
        if not START <= _utc(r["startTime"]) < _utc(r["endTime"]) <= END:
            raise ValueError("观测超出 v3.0 时间范围")
    return out


def to_schedule(rows: list, cfg: Config, ds: Dataset) -> Schedule:
    """严格重新解析提交记录：任何一条格式不对、或排序不对都报错，不跳过。"""
    p = parse_records(cfg, ds, rows)
    bad = [(k, h) for k, h in enumerate(p.hard) if h]
    if bad:
        k, h = bad[0]
        raise ValueError(f"第 {k + 1} 条：{'；'.join(h)}（共 {len(bad)} 条有问题）")
    order_warn = [w for w in p.warnings if "排列" in w or "顺序" in w or "升序" in w]
    if order_warn:
        raise ValueError("；".join(order_warn))
    return Schedule(p.station, p.target, p.start_s, p.end_s - p.start_s)


def submission_problem(pb, stations: list[int], five_digit_only: bool = False):
    """网页只选部分站点（或只排 5 位编号）时的子问题；选全部站点且不限编号时原样返回。保留原始目标下标。"""
    stations = sorted(set(int(s) for s in stations))
    if stations == list(range(pb.ds.n_stations)) and not five_digit_only:
        return pb
    from .problem import Problem
    from .visibility import Windows
    sel = np.isin(pb.w_st, stations)
    if five_digit_only:
        sel &= ((pb.ds.satnum >= 10000) & (pb.ds.satnum <= 99999))[pb.w_tg]
    w = pb.win
    sub = Windows(w.station[sel], w.target[sel], w.k0[sel], w.k1[sel], w.dark, w.n_samples, w.sgp4_failed)
    if hasattr(w, "short"):
        st, tg, k0, k1 = w.short
        keep = np.isin(st, stations)
        if five_digit_only:
            keep &= ((pb.ds.satnum >= 10000) & (pb.ds.satnum <= 99999))[tg]
        sub.short = (st[keep], tg[keep], k0[keep], k1[keep])
    return Problem.build(pb.cfg, pb.ds, sub)


def web_report(cfg: Config, ds: Dataset, rows: list, shrinks=(0.0, 1.0, 2.0), forecasts: list | None = None,
               source: dict | None = None, verbose: bool = False) -> dict:
    """按本文件的口径复算，输出网页结果页读的格式：逐条 tasks（status 为 normal/soft/hard）+ summary。
    summary 里另有：窗口两端各收紧 1、2 秒时的分数（shrink），以及主办方只认 5 位编号时的分数（five_digit_only）。"""
    import hashlib
    shrinks = tuple(dict.fromkeys([0.0, *[float(x) for x in shrinks]]))
    res = score_submission(cfg, ds, rows, shrinks=shrinks, forecasts=forecasts, verbose=verbose)
    p, rep, det = res["parsed"], res["reports"][0], res["details"][0]
    tasks = []
    for k, row in enumerate(rows):
        dev = det["deviation_s"][k]
        tasks.append({"task_id": k + 1, "observation": row, "status": _STATUS_EN[det["status"][k]],
                      "reasons": list(det["reasons"][k]),
                      "effective_duration_s": float(det["effective_s"][k]),
                      "deviation_s": None if not np.isfinite(dev) else float(dev),
                      "score": float(det["score"][k])})
    # 主办方只认 5 位编号时：不是 5 位的记录改判硬错误，重新汇总（不用重算可见性）
    nid = [r.get("noradId") if isinstance(r, dict) else None for r in rows]
    not5 = np.array([isinstance(n, int) and not isinstance(n, bool) and len(str(n)) != 5 for n in nid], bool)
    status5 = [HARD if not5[k] else s for k, s in enumerate(det["status"])]
    pri = np.where(p.target >= 0, ds.priority[np.maximum(p.target, 0)], 0.0)
    strict = summarize(cfg, pri, p.target, status5, det["effective_s"], ds.n_targets, score_ref(cfg, ds))
    strict.pop("task_score")
    format_errors = [{"task_id": k + 1, "reason": "；".join(h)} for k, h in enumerate(p.hard) if h]
    order_warn = {w: c for w, c in p.warnings.items() if "排列" in w or "顺序" in w or "升序" in w}
    summary = {
        "tasks": len(rows), "covered": rep["covered_scoring"], "covered_known": rep["covered"],
        "normal": rep["normal"], "hard_errors": rep["hard"], "soft_errors": rep["soft"], "unresolved": 0,
        "base_score": rep["valid_score"], "penalty_factor": rep["factor"], "final_score": rep["final_score"],
        "final_score_loose": rep["final_score_loose"], "combined": rep["combined"],
        "n_targets": int(ds.n_targets), "reasons": rep["reasons"], "warnings": p.warnings,
        "clean": bool(rows) and rep["hard"] == 0 and rep["soft"] == 0 and not format_errors and not order_warn,
        "shrink": [{"shrink_s": r["shrink_s"], "final_score": r["final_score"], "hard": r["hard"], "soft": r["soft"],
                    "combined": r["combined"]} for r in res["reports"]],
        "five_digit_only": {"records_affected": int(not5.sum()), "final_score": strict["final_score"],
                            "hard": strict["hard"], "covered": strict["covered_scoring"],
                            "combined": strict["combined"]},
    }
    src = source or {"kind": "skyfield-local-1s" if forecasts is None else "provided-file", "official": False}
    return {"policy": POLICY, "forecast_source": src, "tasks": tasks, "format_valid": not format_errors and not order_warn,
            "format_errors": format_errors, "summary": summary,
            "submission_sha256": hashlib.sha256(json_bytes(rows)).hexdigest()}
