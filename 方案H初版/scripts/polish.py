"""深度打磨（随时可停）：在一份已经留好边界余量的计划上，轮换几组弹射链设置反复跑，只接受变好的。

    uv run python scripts/polish.py --margin 5 --plan outputs/final_best/best_7d_edge5.csv --minutes 30 --profile wide
    uv run python scripts/polish.py --margin 5 --plan 某计划.csv --minutes 30 --profile deep --threads 3 --out outputs/polish/deep

弹射链（obsplan.chain.improve）做到头会自己停：一轮涨不到 escalate_gain、深度 2 的换位置也不涨就返回。
这里停了就换下一组设置（随机种子、最低优先级、链深度、时间线切法）接着做，直到总时长用完或连续一整圈都不涨。
设置组（--profile）：
  default：默认设置，只换随机种子（候选目标的尝试顺序不同，会落到不同的局部最优）；
  wide：中、低优先级目标也用弹射链加重复观测（默认只给高优先级找链，其余只往空当里直接塞）；
  deep：更深的链、更多重试、更大的插入范围、四种时间线切法轮换；重排节奏的中间几步允许先亏 3 分（最后要补回来）。
--ruin-below G（破坏-重建）：某一步涨不到 G 分，就把当前最好计划里中、低优先级目标的重复观测全部拆掉
（每颗只留最早一次，覆盖不变），从拆完的计划接着做。对偶上界的最优解几乎不排中优先级重复、把时间留给高优先级
的第 4 次观测；一点点换位置很难从现有结构走过去，整体拆掉再重建可以。只接受比最好计划更好的结果。
--ruin-high F（定向拆解，2026-12-01 起正式文件用它）：破坏时再随机挑 F 比例"还没排满最多次数"的高优先级目标，
拆掉它们除最早一次以外的观测，让弹射链按"第 1、3、5、7 天各一次"的节奏重排。实测 F = 0.10～0.20 明显好于只拆
中低优先级重复（同一起点 40 分钟左右 +24～28 分对 +2～8 分），0.35 拆太多、重建不回来。配合 --ruin-first（第一步之前
就先拆一次）和多路并行、定期把全局最好分发给各路使用，见 docs/最终提交_2026-12-01.md。
--ruin-single / --ruin-days / --cover-protect：拆掉某几天的中低优先级单次覆盖、先只重建高优先级、再补覆盖（补覆盖时
先只许删中低优先级重复观测）。试过没用（补回覆盖后比起点低约 56 分），保留供以后试验。--ruin-travel：从最近一步而不是
最好计划拆（记录对记录），未测。
每次变好都把当前最好存成 <out>/best.csv（可以随时停，停了用它接着跑）。最后与 scripts/margin_repair.py 相同：
裁进规范的时间范围，按不留余量的真实边界核对每个任务离边界至少 B 秒，Skyfield 逐秒校验，
写 <out>/plan_edge{B}.csv、plan_edge{B}.json（提交格式）和 polish_edge{B}.json（每一步的记录）。
退出码：合法且余量全满足为 0，否则 1。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from margin_repair import raw_bounds, shrink  # noqa: E402

from obsplan.__main__ import read_plan  # noqa: E402
from obsplan.chain import improve  # noqa: E402
from obsplan.config import Config  # noqa: E402
from obsplan.data import load  # noqa: E402
from obsplan.problem import Problem  # noqa: E402
from obsplan.schedule import Schedule, evaluate, export_csv  # noqa: E402
from obsplan.submission import fit_applies, fit_to_range, write_json  # noqa: E402
from obsplan.validator import validate  # noqa: E402
from obsplan.visibility import get_windows  # noqa: E402

PROFILES = {
    "default": [{}],
    "wide": [{"min_priority": 3.0}, {"min_priority": 2.0}, {}],
    "deep": [{"depth": 6, "retries": 10, "shift": 6, "repattern_depth": 4, "repattern_slack": 3.0},
             {"depth": 8, "rounds": "0:0,40:0,40:20,0:0", "retries": 8},
             {"depth": 6, "min_priority": 3.0, "shift": 6}],
}
KEYS = ("covered", "score", "combined", "tasks")


def drop_repeats(ds, sch: Schedule) -> tuple[Schedule, int]:
    """拆掉最高优先级以外目标的重复观测（每颗只留最早一次）。返回拆完的计划和拆掉的条数。"""
    o = np.lexsort((sch.start_s, sch.target))
    t = sch.target[o]
    rep = np.r_[False, t[1:] == t[:-1]] & (ds.priority[t] < ds.priority.max())
    keep = np.ones(len(sch), bool)
    keep[o[rep]] = False
    return Schedule(sch.station[keep], sch.target[keep], sch.start_s[keep], sch.dur_s[keep]), int(rep.sum())


def drop_high(ds, sch: Schedule, frac: float, rng: np.random.Generator, k_max: int) -> tuple[Schedule, int]:
    """定向拆解：随机挑 frac 比例"只排了不到 k_max 次"的最高优先级目标，拆掉它们除最早一次以外的观测（覆盖不变），
    让弹射链按 k_max 次的节奏重排（7 天排四次要求第一次在第一天、最后一次在第七天）。"""
    if frac <= 0:
        return sch, 0
    top = ds.priority.max()
    cnt = np.bincount(sch.target, minlength=len(ds.priority))
    cand = np.flatnonzero((ds.priority == top) & (cnt >= 2) & (cnt < k_max))
    pick = cand[rng.random(len(cand)) < frac]
    if not len(pick):
        return sch, 0
    sel = np.zeros(len(ds.priority), bool)
    sel[pick] = True
    o = np.lexsort((sch.start_s, sch.target))
    t = sch.target[o]
    rep = np.r_[False, t[1:] == t[:-1]] & sel[t]
    keep = np.ones(len(sch), bool)
    keep[o[rep]] = False
    return Schedule(sch.station[keep], sch.target[keep], sch.start_s[keep], sch.dur_s[keep]), int(rep.sum())


def drop_single(ds, sch: Schedule, frac: float, rng: np.random.Generator, days: tuple[int, ...]) -> tuple[Schedule, int]:
    """拆单次覆盖：随机挑 frac 比例"只观测一次、且这一次落在 days（第几天，从 1 起）"的中、低优先级目标，把这一次拆掉
    （这些目标暂时没覆盖）。用来给高优先级的第 1、7 天腾地方；之后先只重建高优先级、再补覆盖（见 --ruin-single）。"""
    if frac <= 0:
        return sch, 0
    top = ds.priority.max()
    cnt = np.bincount(sch.target, minlength=len(ds.priority))
    day = (sch.start_s // 86400).astype(np.int64) + 1
    m = (cnt[sch.target] == 1) & (ds.priority[sch.target] < top) & np.isin(day, np.asarray(days))
    m &= rng.random(len(sch)) < frac
    keep = ~m
    return Schedule(sch.station[keep], sch.target[keep], sch.start_s[keep], sch.dur_s[keep]), int(m.sum())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--margin", type=int, required=True, help="边界余量 B（秒，0～10；输入计划须已满足）")
    ap.add_argument("--plan", required=True, help="起点计划（CSV 或提交格式 JSON）")
    ap.add_argument("--minutes", type=float, default=30.0, help="总时长上限（分钟）")
    ap.add_argument("--step", type=float, default=8.0, help="每组设置最多跑几分钟（做到头会提前返回）")
    ap.add_argument("--profile", choices=sorted(PROFILES), default="default")
    ap.add_argument("--seed", type=int, default=1, help="第一组设置的随机种子，之后每步加 1")
    ap.add_argument("--threads", type=int, default=None, help="弹射链线程数（默认按核数，最多 8）")
    ap.add_argument("--ruin-below", type=float, default=0.0,
                    help="某一步涨不到这么多分就拆掉中、低优先级的重复观测再重建（0 = 不拆，默认）")
    ap.add_argument("--ruin-high", type=float, default=0.0,
                    help="破坏时再随机拆掉这个比例的'不足最多次数'的高优先级目标的重复观测（0 = 不拆，默认）")
    ap.add_argument("--ruin-travel", type=float, default=0.0,
                    help="破坏时如果最近一步的计划离最好不到这么多分，就从最近一步的计划拆（记录对记录；0 = 总从最好的拆）")
    ap.add_argument("--ruin-first", action="store_true", help="第一步之前先破坏一次（配合 --ruin-high 试定向拆解）")
    ap.add_argument("--ruin-single", type=float, default=0.0,
                    help="破坏时再随机拆掉这个比例的'只观测一次、且在 --ruin-days 那几天'的中低优先级目标（暂时不覆盖）；"
                         "下一步先不补覆盖、只重建高优先级，再补覆盖（0 = 不拆，默认）")
    ap.add_argument("--ruin-days", default="1,7", help="--ruin-single 拆哪几天的单次覆盖（第几天，从 1 起）")
    ap.add_argument("--cover-protect", action="store_true",
                    help="补覆盖时先只许删中低优先级的重复观测，找不到链再放开（obsplan.chain.cover_pass 的 protect）")
    ap.add_argument("--out", help="输出目录，默认 方案H初版/outputs/polish/<profile>/")
    ap.add_argument("--no-validate", action="store_true", help="最后不做 Skyfield 校验（只用于试验）")
    args = ap.parse_args()
    B = int(args.margin)
    if not 0 <= B <= 10:
        ap.error("--margin 要在 0～10 秒之间")
    out = Path(args.out).resolve() if args.out else ROOT / "outputs" / "polish" / args.profile
    out.mkdir(parents=True, exist_ok=True)
    plan = Path(args.plan).resolve()

    cfg0 = Config()
    cfgB = cfg0.with_(edge_margin_s=B)
    ds = load(cfg0)
    pb0 = Problem.build(cfg0, ds, get_windows(cfg0, ds))
    pbB = pb0 if B == 0 else Problem.build(cfgB, ds, get_windows(cfgB, ds))
    best = read_plan(cfgB, ds, plan)[0]
    e0 = evaluate(cfgB, ds, best)
    best_ev = e0
    print(f"起点：{plan.name}，{e0['tasks']} 个任务、得分 {e0['score']:.1f}、覆盖 {e0['covered']} 颗；"
          f"设置组 {args.profile}，总时长 {args.minutes:g} 分钟", flush=True)

    t_start = time.time()
    hard = t_start + args.minutes * 60
    steps, last_save = [], [0.0]

    def save(sch, ev, used):
        nonlocal best, best_ev
        if ev["combined"] > best_ev["combined"]:
            best, best_ev = sch, ev
        if time.time() - last_save[0] > 60:                # 最多每分钟存一次
            export_csv(cfgB, ds, best, out / "best.csv")
            last_save[0] = time.time()

    k, dry, ruins = 0, 0, 0
    cur, cur_ev = best, best_ev                             # 这一步从哪份计划接着做（拆过之后不是最好的那份）
    prof = PROFILES[args.profile]
    days = tuple(int(x) for x in args.ruin_days.split(","))
    pending = False                                         # 刚拆了单次覆盖：下一步先只重建高优先级
    if args.ruin_first:
        cur, n = drop_repeats(ds, best)
        rng = np.random.default_rng(args.seed * 1000 + ruins)
        cur, nh = drop_high(ds, cur, args.ruin_high, rng, pbB.k_max)
        cur, ns = drop_single(ds, cur, args.ruin_single, rng, days)
        pending = ns > 0
        cur_ev = evaluate(cfgB, ds, cur)
        ruins += 1
        print(f"  先破坏：拆掉 {n} 次中、低优先级的重复观测、{nh} 次高优先级重复观测、{ns} 次单次覆盖，"
              f"从 {cur_ev['score']:.1f} 分、覆盖 {cur_ev['covered']} 颗重建", flush=True)
    while time.time() < hard - 30 and (args.ruin_below > 0 or dry < len(prof) + 1):
        kw = dict(prof[k % len(prof)])
        kw.setdefault("seed", args.seed + k)
        left = (hard - time.time()) / 60
        m = min(args.step, left)
        if args.cover_protect:
            kw["cover_protect"] = True
        if pending:                                         # 先不补覆盖、不补中低优先级重复，只给高优先级找链
            kw.update(cover=False, fill=False)
            m = min(m, 5.0)
            pending = False
        before = best_ev["score"]
        t0 = time.time()
        sch, ci = improve(pbB, cur, minutes=m, threads=args.threads, on_best=save, **kw)
        ev = evaluate(cfgB, ds, sch)
        if ev["combined"] > best_ev["combined"]:
            best, best_ev = sch, ev
        gain = best_ev["score"] - before
        step_gain = ev["score"] - cur_ev["score"]
        dry = 0 if gain > 1e-6 else dry + 1
        steps.append({"step": k, "settings": kw, "minutes": round(m, 2), "seconds": round(time.time() - t0, 1),
                      "from_score": round(cur_ev["score"], 3), "to_score": round(ev["score"], 3),
                      "score_before": round(before, 3), "score_after": round(best_ev["score"], 3),
                      "covered": best_ev["covered"], "tasks": best_ev["tasks"]})
        here = f"这一步 {cur_ev['score']:.1f} → {ev['score']:.1f}，" if abs(cur_ev["score"] - before) > 1e-6 else ""
        print(f"第 {k + 1} 步 {kw}：{time.time() - t0:.0f} 秒，{here}最好 {before:.1f} → {best_ev['score']:.1f}"
              f"（{gain:+.1f}），覆盖 {best_ev['covered']} 颗，已用 {(time.time() - t_start) / 60:.1f} 分钟", flush=True)
        cur, cur_ev = sch, ev
        export_csv(cfgB, ds, best, out / "best.csv")
        last_save[0] = time.time()
        k += 1
        if args.ruin_below > 0 and step_gain < args.ruin_below and time.time() < hard - 60:
            base, where = best, "最好计划"
            if args.ruin_travel > 0 and sch is not best and ev["score"] >= best_ev["score"] - args.ruin_travel:
                base, where = sch, f"最近一步的计划（{ev['score']:.1f}）"
            cur, n = drop_repeats(ds, base)
            rng = np.random.default_rng(args.seed * 1000 + ruins)
            cur, nh = drop_high(ds, cur, args.ruin_high, rng, pbB.k_max)
            cur, ns = drop_single(ds, cur, args.ruin_single, rng, days)
            pending = ns > 0
            if ns:
                nh = f"{nh}（另拆 {ns} 次单次覆盖）"
            cur_ev = evaluate(cfgB, ds, cur)
            ruins += 1
            steps[-1]["ruined"] = n
            steps[-1]["ruined_high"] = nh
            extra = f"、{nh} 次高优先级重复观测" if nh else ""
            print(f"  这一步只涨 {step_gain:.1f} 分：拆掉{where}里 {n} 次中、低优先级的重复观测{extra}，从 {cur_ev['score']:.1f} 分重建",
                  flush=True)

    rep, spec_fit = best, None
    if fit_applies(cfgB):                                    # 与 `obsplan plan` 相同：裁进规范的时间范围
        rep, spec_fit = fit_to_range(cfgB, rep)
    e_rep = evaluate(cfgB, ds, rep)
    L2, R2 = raw_bounds(pb0, rep)                            # 按不留余量的真实边界核对余量
    LB2, RB2 = shrink(cfg0, ds, rep, L2, R2, B)
    rs = np.rint(rep.start_s).astype(np.int64)
    re = rs + np.rint(rep.dur_s).astype(np.int64)
    short_of_margin = int(((L2 < 0) | (rs < LB2) | (re > RB2)).sum())
    chk = None if args.no_validate else validate(cfgB, ds, rep)
    legal = None if chk is None else bool(chk["legal"])
    print(f"打磨 {(time.time() - t_start) / 60:.1f} 分钟：得分 {e0['score']:.1f} → {e_rep['score']:.1f}、覆盖 {e_rep['covered']} 颗、"
          f"任务 {e_rep['tasks']} 个；余量不足 {short_of_margin} 个；Skyfield 校验 "
          f"{'未做' if chk is None else ('合法' if legal else chk['violations'])}", flush=True)
    export_csv(cfgB, ds, rep, out / f"plan_edge{B}.csv", chk)
    notes = {k_: v for k_, v in write_json(cfgB, ds, rep, out / f"plan_edge{B}.json").items() if k_ != "path"}
    rel = lambda p: str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else p.name     # noqa: E731  不写本机绝对路径
    info = {"margin_s": B, "plan": rel(plan), "profile": args.profile, "minutes": args.minutes,
            "ruin_below": args.ruin_below, "ruins": ruins,
            "input": {k_: e0[k_] for k_ in KEYS}, "polished": {k_: e_rep[k_] for k_ in KEYS}, "steps": steps,
            "short_of_margin": short_of_margin, "legal": legal,
            "violations": None if chk is None else chk["violations"], "spec_fit": spec_fit, "submission_notes": notes}
    (out / f"polish_edge{B}.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=float),
                                              encoding="utf-8")
    return 0 if legal is not False and short_of_margin == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
