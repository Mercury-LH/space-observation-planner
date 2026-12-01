"""生成网页首页展示的预置结果（results/web_presets/<名字>/），所有访问者都能看、能下载，服务器上不用重算：

    uv run python scripts/make_web_presets.py                       # 默认：正式提交文件（留 5 秒余量）

服务器内存小，跑不动 7 天 10 站的规划（峰值约 4 GB）和逐秒校验（约 1.6 GB），所以在本机算好随仓库发布。
做的事和网页后台对一次运行做"独立校验"相同：Skyfield 逐秒校验 + 按规范 v3.0 复算（含窗口每端收紧 1、2 秒、
主办方只认 5 位编号两种情况），文件格式与 obsplan/worker.py 写出的一致。
写出的 submission.json 必须与源提交文件逐字节相同，否则报错。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from obsplan.__main__ import read_plan  # noqa: E402
from obsplan.app_backend import Run  # noqa: E402
from obsplan.config import Config  # noqa: E402
from obsplan.data import load  # noqa: E402
from obsplan.schedule import evaluate  # noqa: E402
from obsplan.submission import fit_to_range, json_bytes, records, web_report  # noqa: E402
from obsplan.validator import validate  # noqa: E402
from obsplan.worker import dataset_fingerprint, write_result  # noqa: E402

PRESETS = {
    "formal": {
        "title": "正式提交文件",
        "description": "7 天 10 站，留 5 秒边界余量；长跑优化 + 弹射链 + 打磨（破坏-重建，含定向拆解高优先级重复观测）得到的最好计划",
        "plan": "outputs/final_best/best_7d_edge5.csv",
        "submission": "outputs/final_best/submission_7d_edge5.json",
        "edge_margin_s": 5,
    },
}


def build(name: str, spec: dict, out_root: Path) -> dict:
    cfg = Config(edge_margin_s=spec["edge_margin_s"])
    ds = load(cfg)
    sch, skipped = read_plan(cfg, ds, ROOT / spec["plan"])
    if skipped:
        raise SystemExit(f"{spec['plan']} 有 {len(skipped)} 行读不进来")
    sch, fit = fit_to_range(cfg, sch)
    source = (ROOT / spec["submission"]).read_bytes()
    if json_bytes(records(cfg, ds, sch)) != source:
        raise SystemExit(f"{spec['plan']} 导出的提交记录与 {spec['submission']} 不一致")
    t0 = time.time()
    check = validate(cfg, ds, sch)
    print(f"[{name}] Skyfield 逐秒校验 {time.time() - t0:.0f} 秒：", "全部合法" if check["legal"] else check["violations"])
    t0 = time.time()
    rows = json.loads(source)
    report = web_report(cfg, ds, rows, verbose=True)
    print(f"[{name}] 按规范 v3.0 复算 {time.time() - t0:.0f} 秒：最终得分 {report['summary']['final_score']:.1f}，"
          f"硬错误 {report['summary']['hard_errors']}，软错误 {report['summary']['soft_errors']}")
    run = Run(name, "H", json.loads(cfg.to_json()), {}, sch.station, sch.target, sch.start_s, sch.dur_s,
              evaluate(cfg, ds, sch), 0.0,
              notes={"input_sha256": dataset_fingerprint(ds), "edge_margin_s": cfg.edge_margin_s,
                     "tier": "polished", "norad_policy": "accept_all", "spec_fit": fit,
                     "full_problem_supplement": True, "source_plan": spec["plan"]})
    run.validation = {"legal": check["legal"], "violations": check["violations"],
                      "task_violations": check["task_violations"]}
    run.per_task = check["per_task"]
    request = {"date": cfg.start_utc[:10], "days": int(cfg.days), "stations": list(range(1, ds.n_stations + 1)),
               "algo": "H", "tier": "polished", "edge_margin_s": cfg.edge_margin_s, "norad_policy": "accept_all"}
    report.update(run_id=name, geometry=run.validation)
    folder = out_root / name
    folder.mkdir(parents=True, exist_ok=True)
    write_result(folder, run, ds, request, report, check)
    if (folder / "submission.json").read_bytes() != source:
        raise SystemExit("写出的 submission.json 与源提交文件不一致")
    s = report["summary"]
    meta = {"title": spec["title"], "description": spec["description"], "source": spec["submission"],
            "submission_sha256": hashlib.sha256(source).hexdigest(), "final_score": s["final_score"],
            "covered": s["covered"], "tasks": s["tasks"], "hard_errors": s["hard_errors"],
            "soft_errors": s["soft_errors"], "combined": s["combined"], "legal": bool(check["legal"]),
            "edge_margin_s": cfg.edge_margin_s}
    (folder / "preset.json").write_bytes(json_bytes(meta))
    print(f"[{name}] 已写出 {folder}")
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", choices=sorted(PRESETS))
    ap.add_argument("--out", default=str(ROOT / "results" / "web_presets"))
    args = ap.parse_args()
    for name, spec in PRESETS.items():
        if args.only in (None, name):
            build(name, spec, Path(args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
