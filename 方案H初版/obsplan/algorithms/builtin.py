"""内置算法 H / E / B：代码从 app_backend.run_planning 原样搬来，结果与改动前逐位相同。"""
from __future__ import annotations

import numpy as np

from .base import Algorithm, SolveOptions, SolveResult


def solve_h(pb, opt: SolveOptions, tier, progress):
    from .. import lagrange
    kw, notes = {}, {}
    if opt.cell_weight is not None:             # 天气感知：按晴空概率做期望价值规划（此时不用演化规则）
        kw = {"cell_weight": opt.cell_weight, "backup": np.zeros(pb.n_targets)}
        notes["weather_aware"] = True
    elif opt.evolved_rule:
        from ..evolved import load_rule
        kw["rule"] = load_rule()
        kw["portfolio"] = True          # 稳健模式：人工规则也排一份，取综合高的（两份局部搜索并发，用时基本不变）
        notes["famou_rule"] = kw["rule"] is not None
    from ..tiers import local_search_kw
    ls_kw = local_search_kw(opt.fast, opt.chain_minutes if (opt.refine_seconds and opt.full_problem) else 0.0)
    if ls_kw:
        kw["ls_kw"] = ls_kw
    sch, info = lagrange.solve(pb, iters=opt.iters, verbose=False, progress=progress, fast=opt.fast, **kw)
    if "portfolio" in info:
        pf = info["portfolio"]
        notes["famou_rule"] = pf["picked"] == "rule"
        notes["rule_pick"] = {"picked": pf["picked"], "objective": {k: float(v) for k, v in pf["objective"].items()}}
    notes["mode"] = "快速" if opt.fast else "高质量"
    mu = info["mu"].astype(np.float32)
    if 3 * (pb.gap + pb.m_min) + pb.m_min > pb.n_samples - 1:
        notes["ub_relaxed"] = float(info["ub_relaxed"])
    else:
        # 七天允许第四次观测，原价格子问题只选择至多三次；不能再称全问题上界。
        notes["price_objective"] = float(info["ub_relaxed"])
        notes["price_subproblem_observation_limit"] = 3
    return SolveResult(sch, notes, mu)


def solve_e(pb, opt: SolveOptions, tier, progress):
    from .. import ga
    from ..greedy import algo_weighted
    from ..local_search import improve
    if progress:
        progress(0.1, "遗传算法学习打分权重……")
    w, gi = ga.train(pb, verbose=False)
    if progress:
        progress(0.6, "贪心构造与局部搜索……")
    sch, st = algo_weighted(pb, w, "E", return_state=True)
    improve(pb, st, repeat_min_priority=3.0 if opt.fast else None)
    sch = st.schedule(pb, "E", 0)
    return SolveResult(sch, {"weights": [float(x) for x in w], "mode": "快速" if opt.fast else "高质量"})


def solve_b(pb, opt: SolveOptions, tier, progress):
    from ..greedy import algo_priority
    return SolveResult(algo_priority(pb), {})


BUILTINS = [
    Algorithm("H", "价格协调（推荐）",
              "拉格朗日价格协调：给每个站点的每个时间格定价，各目标按「价值 − 价格」选最划算的观测，迭代调价直到互不冲突；"
              "再用局部搜索、按秒精修和弹射链收尾。支持天气感知规划。",
              solve_h, builtin=True, supports_weather_aware=True),
    Algorithm("E", "进化权重贪心 + 局部搜索（对比基线）",
              "遗传算法（伐谋演化）学习多因素打分权重，按分数贪心排程，再做局部搜索。",
              solve_e, builtin=True),
    Algorithm("B", "固定优先级贪心（对比基线）",
              "高优先级先排、最早可行位置放置的固定规则贪心，作为最简单的基线。",
              solve_b, builtin=True),
]
