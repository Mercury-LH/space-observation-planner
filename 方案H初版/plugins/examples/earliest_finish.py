"""示例算法：最早结束优先贪心（EARLIEST）。能跑通，用来演示接入方法，也可作为对比基线。

启用：环境变量 OBSPLAN_EXAMPLES=1 启动 API 和 worker，或把本文件复制到 plugins/algorithms/。
做法：目标按优先级从高到低排；每颗目标在它的所有窗口里找"能最早结束"的位置（先按最短 4 格放），
放好后尽量往后延长到最长 8 格；再按 48 小时间隔补第二、三、四次观测。纯 Python，只适合小规模场景。
"""
import numpy as np

from obsplan.schedule import Schedule


def _earliest(busy_row, lo, hi, need):
    """busy_row 中 [a, a+need) 全空、且 lo <= a <= hi 的最小 a；没有返回 -1。"""
    if hi < lo:
        return -1
    seg = np.concatenate([[0], np.cumsum(busy_row[lo:hi + need])])
    free = np.flatnonzero(seg[need:need + hi - lo + 1] - seg[:hi - lo + 1] == 0)
    return int(lo + free[0]) if len(free) else -1


def solve(pb, options, tier, progress):
    sw = pb.cfg.switch_cells
    busy = np.zeros((pb.n_stations, pb.n_samples + pb.m_max + sw + 4), np.int8)
    order = np.lexsort((np.arange(pb.n_targets), -pb.P))
    station, target, start, length = [], [], [], []
    last_end = np.full(pb.n_targets, -10**9)
    count = np.zeros(pb.n_targets, int)
    for round_ in range(pb.k_max):
        if progress:
            progress(round_ / pb.k_max, f"第 {round_ + 1} 轮：为每颗目标找最早结束的位置")
        for t in order:
            if count[t] != round_:
                continue
            best = None                                  # (结束格, 站点, 开始格, 窗口末格)
            for w in pb.t_win[pb.t_ptr[t]:pb.t_ptr[t + 1]]:
                s, k0, k1 = int(pb.w_st[w]), int(pb.w_k0[w]), int(pb.w_k1[w])
                lo = max(k0, int(last_end[t]) + pb.gap if round_ else k0)
                a = _earliest(busy[s], lo, k1 - pb.m_min, pb.m_min + sw)
                if a >= 0 and (best is None or a + pb.m_min < best[0]):
                    best = (a + pb.m_min, s, a, k1)
            if best is None:
                continue
            _, s, a, k1 = best
            m = pb.m_min
            while m < pb.m_max and a + m + 1 <= k1 and not busy[s, a + m + sw:a + m + 1 + sw].any() \
                    and not busy[s, a + m:a + m + 1].any():
                m += 1
            busy[s, a:a + m + sw] = 1
            station.append(s); target.append(int(t)); start.append(a); length.append(m)
            last_end[t] = a + m
            count[t] += 1
    if progress:
        progress(1.0, "完成")
    return Schedule.from_cells(pb.cfg, station, target, start, length)


ALGORITHM = {
    "id": "EARLIEST",
    "name": "最早结束优先贪心（示例）",
    "description": "示例插件：高优先级目标先排，每颗目标选能最早结束的窗口位置，放好后尽量延长到 8 格，再补 48 小时后的重复观测。",
    "solve": solve,
}
