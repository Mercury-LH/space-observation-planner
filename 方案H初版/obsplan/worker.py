"""单计算进程。与 HTTP 服务分离；崩溃后的任务与完整产物可追踪。"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import os
import shutil
import tempfile
import threading
import time
import uuid
from pathlib import Path

import numpy as np

from . import algorithms
from .algorithms import AlgorithmError, label as algorithm_label
from .app_backend import Run, load_problem, run_planning
from .config import Config, SCHEME_DIR
from .data import load
from . import env_options
from .errors import UserError
from .jobs import Store
from .schedule import evaluate, export_csv
from .submission import (fit_applies, fit_to_range, json_bytes, parse_json, records, submission_problem,
                         to_schedule, web_report)
from .tiers import RECOMMENDED_CHAIN_MIN, TEN_MINUTE_CHAIN_MIN

# 网页上的三个档位：弹射链分钟数（用时见 README"时间-质量前沿"，M1 Pro 上全程约 54 秒、96 秒、9 分钟）
TIERS = {"fast": 0.5, "recommended": RECOMMENDED_CHAIN_MIN, "ten": TEN_MINUTE_CHAIN_MIN}

LOG = logging.getLogger("obsplan.worker")


def dataset_fingerprint(ds):
    digest = hashlib.sha256()
    for line in ds.line1 + ds.line2 + ds.names + ds.priority_label:
        digest.update(line.encode("utf-8") + b"\n")
    for values in (ds.satnum, ds.priority, ds.st_lon, ds.st_lat, ds.st_alt_m):
        digest.update(values.tobytes())
    return digest.hexdigest()


def compact_bytes(value) -> bytes:
    """网页读的大文件（result.json、validation.json）不缩进：7 天 10 站的结果从约 10 MB 降到一半多一点。"""
    return (json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def plan_stats(cfg, ds, sch) -> dict:
    """结果页用的计划统计：各优先级的目标按观测次数分布、各站任务数与观测时长。"""
    counts = np.bincount(np.asarray(sch.target, np.int64), minlength=ds.n_targets)
    by_priority = []
    for p in sorted(set(ds.priority.tolist()), reverse=True):
        sel = ds.priority == p
        label = ds.priority_label[int(np.flatnonzero(sel)[0])]
        hist = np.bincount(counts[sel], minlength=5)
        by_priority.append({"priority": float(p), "label": label, "targets": int(sel.sum()),
                            "observations": {str(k): int(v) for k, v in enumerate(hist) if v}})
    st = np.asarray(sch.station, np.int64)
    du = np.asarray(sch.dur_s, float)
    stations = [{"station": j + 1, "tasks": int((st == j).sum()), "hours": round(float(du[st == j].sum()) / 3600, 2)}
                for j in range(ds.n_stations)]
    return {"by_priority": by_priority, "stations": stations}


def write_result(folder, run, ds, request, report=None, check=None):
    cfg = Config.from_saved(run.cfg)
    sch = run.schedule()
    rows = records(cfg, ds, sch)
    payload = json_bytes(rows)
    # The file to be downloaded is parsed again, with no skipped records.
    back = to_schedule(parse_json(payload), cfg, ds)
    expected = sorted(zip(sch.station, sch.target, sch.start_s, sch.dur_s))
    actual = sorted(zip(back.station, back.target, back.start_s, back.dur_s))
    if expected != actual:
        raise ValueError("提交文件重新解析与本次计划不一致")
    (folder / "submission.json").write_bytes(payload)
    export_csv(cfg, ds, sch, folder / "plan.csv", check)
    public_cfg = {k: v for k, v in run.cfg.items() if k not in ("data_dir", "cache_dir")}
    env_section = run.notes.get("environment")
    summary_notes = {k: v for k, v in run.notes.items() if k != "environment"} if env_section else run.notes
    summary = {"run_id": run.run_id, "algo": algorithm_label(run.algo), "config": public_cfg,
               "request": request, "metrics": run.metrics, "runtime_s": run.runtime_s,
               "notes": summary_notes, "validation": run.validation, "stats": plan_stats(cfg, ds, sch),
               "submission_sha256": hashlib.sha256(payload).hexdigest(),
               "v3": None if report is None else report["summary"],
               "forecast_source": None if report is None else report["forecast_source"]}
    (folder / "summary.json").write_bytes(json_bytes(summary))
    with (folder / "plan.csv").open(encoding="utf-8-sig", newline="") as file:
        tasks = list(csv.DictReader(file))
    if report is not None:
        # 计划 CSV 与提交文件都按站点、开始时间排序，但按 (站点, 编号, 开始, 结束) 对上更稳妥
        verdicts = {(o["siteCode"], int(o["noradId"]), o["startTime"], o["endTime"]): v
                    for v in report["tasks"] for o in [v["observation"]]}
        for task in tasks:
            verdict = verdicts[(f"site_{task['station_id']}", int(task["target_id"]),
                                task["observation_start_utc"], task["observation_end_utc"])]
            task["validation_status"] = verdict["status"]
            task["validation_reasons"] = verdict["reasons"]
            task["v3_score"] = verdict["score"]
        (folder / "validation.json").write_bytes(compact_bytes(report))
    result = {"summary": summary, "tasks": tasks, "stationIds": [str(s) for s in request["stations"]],
              "outages": [], "startUtc": request["date"] + "T00:00:00Z"}
    if env_section:
        result["environment"] = env_section
    (folder / "result.json").write_bytes(compact_bytes(result))


def publish(store, rid, revision, build):
    parent = store.artifact_dir(rid, revision).parent
    parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".building-", dir=parent))
    destination = store.artifact_dir(rid, revision)
    try:
        build(temporary)
        # Ensure bytes are durable before the database exposes the revision.
        for path in temporary.iterdir():
            with path.open("rb") as file:
                os.fsync(file.fileno())
        if destination.exists():
            if store.get(rid)["revision"] >= revision:
                raise FileExistsError("已发布的结果版本不能覆盖")
            # A crash can occur after rename but before the DB transaction. Preserve
            # that orphan and allow a failed validation to be retried safely.
            destination.rename(parent / f".orphan-{revision}-{uuid.uuid4().hex}")
        os.replace(temporary, destination)
        fd = os.open(parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def environment_section(cfg, ds, run, env):
    """结果 JSON 的 environment 段：选了哪些因素、规划阶段做了什么、标准结果 vs 考虑环境之后的结果。"""
    planning = {"moon_avoidance_deg": env["moon_sep_deg"] if env["moon"] else None,
                "weather_aware": bool(run.notes.get("weather_aware"))}
    if env["weather_aware"] and not planning["weather_aware"]:
        planning["note"] = run.notes.get("weather_aware_ignored", "天气感知规划未生效")
    section = {"options": env, "planning": planning, "report": None}
    if env["moon"] or env["brightness"] or env["weather_replay"]:
        section["report"] = env_options.build_report(cfg, ds, run.schedule(), env)
    return _jsonable(section)


def plan(store, row):
    request, rid = row["request"], row["id"]
    started = time.monotonic()
    try:
        alg = algorithms.get(request["algo"])
    except KeyError as exc:
        raise AlgorithmError(exc.args[0]) from None
    cfg = Config(start_utc=request["date"] + "T00:00:00", days=request["days"],
                 edge_margin_s=int(request.get("edge_margin_s", 5)))
    env = env_options.normalize(request.get("environment"))       # None = 不考虑环境，与没有这个字段完全相同
    cfg = env_options.apply_config(cfg, env)                      # 月光影响 → moon_sep_deg
    ds = load(cfg)
    fingerprint = dataset_fingerprint(ds)
    # Cache namespace includes all input data and rule parameters, not just date.
    rule_key = hashlib.sha256(cfg.to_json().encode()).hexdigest()[:16]
    cfg = cfg.with_(cache_dir=str(Path(cfg.cache_dir) / "api-v3" / fingerprint[:16] / rule_key))
    cell_weight = None
    weather_aware_ignored = None
    if env:
        store.progress(rid, .03, "准备环境因素数据")
        if env["moon"] or env["brightness"] or env["weather_replay"]:
            env_options.ensure_ephemeris(cfg)
        want_aware = bool(env["weather_aware"])
        if want_aware and not alg.supports_weather_aware:
            weather_aware_ignored = f"算法 {alg.id} 不支持天气感知规划，已按不考虑天气规划"
        if env["weather_replay"] or (want_aware and alg.supports_weather_aware):
            cloud = env_options.load_cloud(cfg, ds)               # 缺数据时抛 UserError：任务状态里显示中文提示
            if want_aware and alg.supports_weather_aware:
                cell_weight = env_options.cell_weight(cfg, cloud)
            del cloud
    store.progress(rid, .05, "准备数据与可见窗口")
    ds, pb, timing = load_problem(cfg)
    stations = [s - 1 for s in request["stations"]]
    five = request.get("norad_policy") == "five_digit_only"
    pb = submission_problem(pb, stations, five_digit_only=five)
    # 全部站点、不限编号时才是完整问题：这时做按秒补覆盖和弹射链（子集里被抽掉的目标会被误当成候选）
    full = sorted(stations) == list(range(ds.n_stations)) and not five
    chain = TIERS[request.get("tier", "recommended")] if full else 0.0
    store.progress(rid, .15, "计算观测计划")
    def progress(fraction, message):
        stage = "按秒调整观测时间" if fraction >= .97 else "优化观测计划" if fraction >= .9 else "分配观测时段"
        store.progress(rid, .15 + .75 * fraction, stage)

    run = run_planning(pb, request["algo"], iters=150, fast=True, refine_seconds=True,
                       full_problem=full, chain_minutes=chain, progress=progress,
                       tier=request.get("tier", "recommended"), cell_weight=cell_weight)
    del pb, cell_weight
    sch = run.schedule()
    if fit_applies(cfg):                                    # 取整到秒、裁进规范时间范围（只缩短，不挪动）
        sch, fit = fit_to_range(cfg, sch)
        run.station, run.target, run.start_s, run.dur_s = sch.station, sch.target, sch.start_s, sch.dur_s
        run.notes.setdefault("spec_fit", fit)
        run.metrics = evaluate(cfg, ds, sch)
    run.run_id = rid
    not5 = (ds.satnum < 10000) | (ds.satnum > 99999)
    run.notes.update({"input_sha256": fingerprint, "preparation": timing,
                      "tier": request.get("tier", "recommended"), "chain_minutes": chain,
                      "edge_margin_s": cfg.edge_margin_s, "norad_policy": "five_digit_only" if five else "accept_all",
                      "eligible_targets": int(ds.n_targets - (not5.sum() if five else 0)),
                      "not_five_digit_targets": int(not5.sum()),
                      "full_problem_supplement": full,
                      "total_seconds": round(time.monotonic() - started, 3)})
    if weather_aware_ignored:
        run.notes.setdefault("weather_aware_ignored", weather_aware_ignored)
    if env:
        store.progress(rid, .93, "计算环境影响（月光、目标亮度、天气）")
        run.notes["environment"] = environment_section(cfg, ds, run, env)
    store.progress(rid, .95, "导出并重新解析提交文件")

    def build(folder):
        run.save(folder)
        write_result(folder, run, ds, request)

    publish(store, rid, 1, build)
    return 1


def validate_job(store, row):
    from .validator import validate
    rid, rev = row["id"], row["revision"]
    folder = store.artifact_dir(rid, rev)
    run = Run.load(folder / f"{rid}.npz")
    cfg = Config.from_saved(run.cfg)
    ds = load(cfg)
    if dataset_fingerprint(ds) != run.notes["input_sha256"]:
        raise ValueError("数据目录已改变，不能用另一份输入校验原运行；请恢复数据或新建规划")
    started = time.monotonic()
    check = validate(cfg, ds, run.schedule())
    run.validation = {"legal": check["legal"], "violations": check["violations"],
                      "task_violations": check["task_violations"], "seconds": round(time.monotonic() - started, 3)}
    run.per_task = check["per_task"].astype(np.float32)
    rows = parse_json((folder / "submission.json").read_bytes())
    report = web_report(cfg, ds, rows)
    report.update(run_id=rid, geometry=run.validation, seconds=round(time.monotonic() - started, 3))

    def build(out):
        run.save(out)
        write_result(out, run, ds, row["request"], report, check)

    publish(store, rid, rev + 1, build)
    return rev + 1, "passed" if check["legal"] and report["summary"]["clean"] else "issues"


def work_one(store):
    job = store.claim()
    if not job:
        return False
    try:
        row = store.get(job["run_id"])
        if job["kind"] == "plan":
            store.finish(job, revision=plan(store, row))
        else:
            revision, verdict = validate_job(store, row)
            store.finish(job, revision=revision, verdict=verdict)
    except Exception as exc:
        LOG.exception("job %s (%s) failed", job["id"], job["run_id"])
        store.finish(job, error=str(exc) if isinstance(exc, (UserError, AlgorithmError)) else f"{type(exc).__name__}: {exc}")
    return True


def main():
    import fcntl
    parser = argparse.ArgumentParser(description="单实例观测规划队列 worker（Linux/macOS）")
    parser.add_argument("--store", default=os.environ.get("OBSPLAN_STORE", str(SCHEME_DIR / "outputs" / "service")))
    parser.add_argument("--once", action="store_true", help="处理一项任务后退出")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    store = Store(args.store)
    with (store.root / "worker.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("此存储目录已有计算 worker，拒绝重复启动") from None
        store.recover()
        stopped = threading.Event()

        def heartbeat():
            while not stopped.is_set():
                store.heartbeat()
                stopped.wait(5)

        thread = threading.Thread(target=heartbeat, daemon=True)
        thread.start()
        try:
            while True:
                active = work_one(store)
                if args.once:
                    break
                if not active:
                    time.sleep(.5)
        finally:
            stopped.set()
            thread.join(timeout=6)


if __name__ == "__main__":
    main()
