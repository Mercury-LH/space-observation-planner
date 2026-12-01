"""官方评测对照表：主办方只给一次官方评测机会，拿到分数后用这张表反推"官方和我们差在哪"。

    uv run python scripts/official_lookup.py outputs/final_best/submission_7d_edge5.json

按规范 v3.0 复算同一份提交在几种"官方口径与我们不同"的假设下的得分（obsplan.submission.score_submission）：
- 主办方的预报窗口每端比我们的可见窗口短 k 秒（k = 0、1、…、30），对应轨道 / 地影 / 太阳高度角模型的系统差；
- 6 位的 noradId（Alpha-5 编号转成的数字）不被认、不足 5 位的不被认、两者都不被认（这些记录判硬错误）。
官方分落在哪一行附近，就说明大概是哪种差别；与第一行（k = 0）相同说明口径一致。
结果写 results/submission_v3/<提交文件名>_lookup.json，并打印一张表。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from obsplan.config import Config  # noqa: E402
from obsplan.data import load  # noqa: E402
from obsplan.submission import load_json, score_submission  # noqa: E402

KEYS = ("records", "covered", "normal", "soft", "hard", "valid_score", "factor", "final_score")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("submission", help="提交格式的 JSON")
    ap.add_argument("--shrinks", default="0,1,2,3,4,5,6,7,8,10,15,20,30", help="预报窗口每端短几秒（逗号分隔）")
    args = ap.parse_args()
    path = Path(args.submission).resolve()
    cfg = Config()
    ds = load(cfg)
    rows = load_json(path)
    shrinks = [float(x) for x in args.shrinks.split(",")]

    out = {"submission": path.name, "window_shorter_by_s": [], "norad_rejected": []}
    res = score_submission(cfg, ds, rows, shrinks=shrinks)
    for sh, rep in zip(shrinks, res["reports"]):
        out["window_shorter_by_s"].append({"shrink_s": sh, **{k: rep[k] for k in KEYS}})

    def rejected(pred):
        bad = 0
        new = []
        for r in rows:
            r2 = dict(r)
            if pred(len(str(r["noradId"]))):
                r2["noradId"] = -1                            # 一个肯定对不上的编号 → 判"未知卫星编号"硬错误
                bad += 1
            new.append(r2)
        return bad, new

    for name, pred in (("6 位编号不被认", lambda n: n > 5), ("不足 5 位不被认", lambda n: n < 5),
                       ("两者都不被认", lambda n: n != 5)):
        bad, new = rejected(pred)
        rep = score_submission(cfg, ds, new, shrinks=(0.0,))["reports"][0]
        out["norad_rejected"].append({"case": name, "records_rejected": bad, **{k: rep[k] for k in KEYS}})

    dst = ROOT / "results" / "submission_v3" / f"{path.stem}_lookup.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    base = out["window_shorter_by_s"][0]["final_score"]
    print(f"| 假设 | 正常 / 软错 / 硬错 | 系数 | 最终得分 | 比口径一致时 |\n|---|---|---:|---:|---:|")
    for r in out["window_shorter_by_s"]:
        print(f"| 预报窗口每端短 {r['shrink_s']:g} 秒 | {r['normal']} / {r['soft']} / {r['hard']} | {r['factor']:.4f} "
              f"| {r['final_score']:.1f} | {r['final_score'] - base:+.1f} |")
    for r in out["norad_rejected"]:
        print(f"| {r['case']}（{r['records_rejected']} 条） | {r['normal']} / {r['soft']} / {r['hard']} | {r['factor']:.4f} "
              f"| {r['final_score']:.1f} | {r['final_score'] - base:+.1f} |")
    print(f"写入 {dst.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
