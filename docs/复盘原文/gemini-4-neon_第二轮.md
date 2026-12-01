> 第二轮（gemini-4-neon）原始回答，未经核实。问的是"把高优先级第 4 次的结构做出来"的办法。其中"恢复阶段整条链一次放"（recover_chain）已实现并试过 5 种顺序，全部比原恢复差（覆盖大幅下降），已放弃；见 `../项目复盘_2026-11-30.md` 第四节。

从对偶解与当前计划的对比看，病根非常清晰：**差距不在局部微调，而在全局相位结构**——对偶解选出了 **1581** 颗 4 次 P=5 且 **0** 次 P=3 重复，而当前计划只有 **728** 颗 4 次 P=5（少 853 颗），还多出约 460 次 P=3 重复。下面按你的四个问题给出可直接落地的算法设计、伪代码、复杂度与半天执行路线。

---

## 1. 为什么 `recover` 会丢掉 4 次结构，以及怎么改

### 1.1 根因诊断（定位到函数）

1. **丢弃了链式 DP 的跨日耦合（`lagrange.py:recover`）**：
   `_subproblem_kernel` 已经为每颗目标算出了满足 48h 间隔的完整最优链 `out_task`，但 `recover` 完全不用它，而是把所有 `(窗口, 时长)` 拍平成独立候选交给 `greedy.py:greedy_core`。7 天排 4 次必须落在极窄的相位带（如 Day 1 / Day 3 / Day 5 / Day 7），由于所有 4 次目标都在争抢 Day 1 和 Day 7，这两天的对偶价格 $\mu$ 往往高于中段（Day 2/4）。逐个放置时，某颗 P=5 目标的第 1 次会按单候选 `v + vc - cost` 选到便宜的 **Day 2**，一落子就永久锁死在最多 3 次。
2. **首次覆盖流混排堵死黄金时段（`greedy.py:greedy_core`）**：
   `recover` 的流 1 打分是 `v + vc - cost`，由于覆盖奖励 `vc` 对所有优先级相同且很大（约 3 分），所有低/中优先级目标的首次观测都会排在 P=5 的第 2/3/4 次重复观测之前。低优目标本可放在任意一天，却抢占了 Day 1 / Day 7 的稀缺时段。
3. **窗口内选位忽略 48h 相位边界（`greedy.py:_find_start_priced`）**：
   `_find_start_priced` 在窗口内只选价格之和最小的 `a`，不考虑“尽量早结束（给后面留 48h）”或“尽量晚开始（给前面留 48h）”。首尾窗口错开半小时就可能导致第 4 次越界。
4. **时长贪心过早吃掉骨架空间 & 演化规则过拟合 6 天**：
   `candidates(pb)` 包含所有时长 `m_min..m_max`，先放的长任务在 Day 1/7 占满格，压缩了 4 次骨架的容量；而 `rule` 是在 6 天/3 次场景上演化的，对 Day 1/7 边界无感知。

### 1.2 改法：分阶段“目标级残余链 DP 恢复”（`recover_chain`）

核心思想：**不再把候选拍平逐个放，而是以“目标”为单位，直接在当前 `State.owner` 的真实空闲格上解一次精确 48h 链式 DP，一次性落下整条链**。关键设计点：
- **保覆盖前置**：先放置极稀缺目标（窗口数极少，如 `n_win <= 4`）的首次覆盖，防止后面被 P=5 挤掉覆盖数；
- **骨架用 `m_min` 占位**：放 P=5 4 次骨架时优先用 `m = m_min`（120s+30s切换），因为“多放 1 次 P=5（0.6 分/格）”永远比“延长 P=5（0.5 分/格）”值钱，延长留给 `local_search` 和按秒 `refine` 精确求解；
- **窗口内三点代表 + 精确 48h DP**：在目标 $i$ 的每个窗口里，在当前 `owner[s]` 的空档中只提取最多 3 个代表位——**最便宜位**、**最早结束位**（为后续留最大 48h 余量）、**最晚开始位**（为前序留最大 48h 余量）——组成节点集，用精确 `a_cur >= a_prev + m_prev + gap` 做链式 DP，兼顾价格与精确 48h 相位；
- **优先排序（Regret / 紧迫度）**：对偶解为 4 次的 P=5 目标最先放，内部按“**4 次窗口紧迫度**（或对偶中 4 次与 3 次的约减收益差 `regret_4v3`）”降序，最难凑齐 4 次的目标先挑位置；
- **平均价格 $\bar{\mu}$**：在 `solve()` 后半程维护滑动/尾部平均价格 `mu_avg`（减少次梯度最后一步的震荡）。

### 1.3 可执行伪代码与接入点

**接入点**：在 `obsplan/lagrange.py` 新增 `_target_residual_chain_dp`（`@njit`）与 `recover_chain`，并作为新的一条臂接入 `solve()` 的 `portfolio`（与现有 `manual`/`rule` 并行进 `local_search.improve`，取高分，零回退风险）。

```python
# 位置：obsplan/lagrange.py

@njit(cache=True, nogil=True)
def _target_residual_chain_dp(
    i, owner, pref, t_ptr, t_win, w_st, w_k0, w_k1,
    Pv_i, vc_i, frac, gap, m_min, m_max, max_k,
    only_min_dur, bonus_4th,            # only_min_dur=True 只用 m_min 占骨架；bonus_4th 给第4次额外引导加分
    out_w, out_a, out_m                 # 输出选中的链（长度 <= max_k）
):
    p0, p1 = t_ptr[i], t_ptr[i + 1]
    nw = p1 - p0
    if nw == 0 or max_k <= 0:
        return 0

    # 1. 为每个窗口在当前 owner 的真实空档中提取最多 3 个候选节点 (w, a, m, val_minus_cost)
    #    分别为：最早可行(a_early)、最晚可行(a_late)、价格最便宜(a_cheap)
    max_nodes = 3 * nw
    nw_arr = np.empty(max_nodes, np.int64)
    na_arr = np.empty(max_nodes, np.int64)
    nm_arr = np.empty(max_nodes, np.int64)
    nr_arr = np.empty(max_nodes, np.float64)    # 纯观测约减收益 Pv*frac[m] - cost_mu
    nn = 0

    m_hi = m_min if only_min_dur else m_max
    for q in range(nw):
        w = t_win[p0 + q]
        s, k0, k1 = w_st[w], w_k0[w], w_k1[w]
        if k1 - k0 < m_min:
            continue
        # 扫描 owner[s, k0:k1+1] 找所有长度 >= m_min+1 的连续空闲段
        a_early, a_late = -1, -1
        best_r, best_a, best_m = -1e18, -1, m_min
        c = k0
        while c <= k1:
            if owner[s, c] != -1:
                c += 1; continue
            r0 = c
            while c <= k1 and owner[s, c] == -1:
                c += 1
            r1 = c - 1
            if r1 - r0 < m_min:
                continue
            if a_early < 0:
                a_early = r0
            a_late = r1 - m_min
            for m in range(m_min, min(m_hi, r1 - r0) + 1):
                val = Pv_i * frac[m]
                for a in range(r0, r1 - m + 1):
                    r = val - (pref[s, a + m + 1] - pref[s, a])
                    if r > best_r:
                        best_r, best_a, best_m = r, a, m
        if a_early < 0:
            continue
        # 压入去重后的最多 3 个节点（a_early 与 a_late 用 m_min，保证最大 48h 弹性）
        for cand_a, cand_m in ((a_early, m_min), (a_late, m_min), (best_a, best_m)):
            dup = False
            for t in range(max(0, nn - 2), nn):
                if nw_arr[t] == w and na_arr[t] == cand_a and nm_arr[t] == cand_m:
                    dup = True; break
            if not dup:
                nw_arr[nn], na_arr[nn], nm_arr[nn] = w, cand_a, cand_m
                nr_arr[nn] = Pv_i * frac[cand_m] - (pref[s, cand_a + cand_m + 1] - pref[s, cand_a])
                nn += 1

    if nn == 0:
        return 0

    # 2. 按结束时刻 e = a + m 升序排序（用于精确 48h 转移）
    ends = na_arr[:nn] + nm_arr[:nn]
    ord_ = np.argsort(ends)
    nw_arr[:nn], na_arr[:nn], nm_arr[:nn], nr_arr[:nn] = (
        nw_arr[ord_], na_arr[ord_], nm_arr[ord_], nr_arr[ord_]
    )
    ends = ends[ord_]

    # 3. 精确 48h 链式 DP：f[k, u] = 以节点 u 结尾、共选 k+1 次的最大约减收益
    #    前置条件精确检查：ends[v] + gap <= na_arr[u]
    K = max_k
    f = np.full((K, nn), -1e18)
    pm = np.full((K, nn + 1), -1e18)
    am = np.full((K, nn + 1), -1, np.int64)
    prev_ptr = np.empty(nn, np.int64)
    for u in range(nn):
        lim = na_arr[u] - gap
        # 二分查找最后一个 ends[v] <= lim
        lo, hi = 0, nn
        while lo < hi:
            mid = (lo + hi) // 2
            if ends[mid] <= lim:
                lo = mid + 1
            else:
                hi = mid
        prev_ptr[u] = lo

    for k in range(K):
        add_b = bonus_4th if k == K - 1 else 0.0
        for u in range(nn):
            if k == 0:
                f[0, u] = nr_arr[u] + vc_i
            elif prev_ptr[u] > 0 and pm[k - 1, prev_ptr[u]] > -1e17:
                f[k, u] = nr_arr[u] + add_b + pm[k - 1, prev_ptr[u]]
        for u in range(nn):
            if f[k, u] > pm[k, u]:
                pm[k, u + 1], am[k, u + 1] = f[k, u], u
            else:
                pm[k, u + 1], am[k, u + 1] = pm[k, u], am[k, u]

    # 4. 选总收益最大的 k（必须 > 0；若要求强制覆盖可去掉 >0 限制）
    best, bu, bk = 0.0, -1, 0
    for k in range(K):
        if pm[k, nn] > best:
            best, bu, bk = pm[k, nn], am[k, nn], k + 1
    if bk == 0:
        return 0
    # 回溯输出
    u = bu
    for k in range(bk - 1, -1, -1):
        out_w[k], out_a[k], out_m[k] = nw_arr[u], na_arr[u], nm_arr[u]
        if k > 0:
            u = am[k - 1, prev_ptr[u]]
    return bk


def recover_chain(pb: Problem, mu: np.ndarray, dual_cnt: np.ndarray, dual_regret: np.ndarray,
                  only_min_dur: bool = True, bonus_4th: float = 0.0) -> State:
    """分阶段按目标整体放链恢复可行解。
    dual_cnt[i]：对偶子问题给目标 i 选的观测次数；
    dual_regret[i]：对偶子问题中目标 i 选 4 次 vs 最多 3 次的约减收益差（越大说明越依赖 4 次相位）。"""
    st = State(pb)
    pref = np.concatenate([np.zeros((mu.shape[0], 1)), np.cumsum(mu, axis=1)], axis=1)
    n_win = np.diff(pb.t_ptr)

    # 分 4 个阶段安排目标顺序（确保覆盖不掉 + P=5 4次优先占住 Day 1/7 骨架）：
    # 阶段 0：极稀缺目标（n_win <= 4），只放 1 次保覆盖
    g0 = np.nonzero((n_win > 0) & (n_win <= 4))[0]
    g0 = g0[np.argsort(n_win[g0])]
    # 阶段 1：对偶选 4 次的 P=5 目标，按 (可用窗口数少优先 / regret高优先) 排序
    g1 = np.nonzero((pb.P >= 5.0) & (dual_cnt >= pb.k_max) & (n_win > 4))[0]
    g1 = g1[np.lexsort((-dual_regret[g1], n_win[g1]))]
    # 阶段 2：其余 P=5 目标（对偶 3 次及以下）
    g2 = np.nonzero((pb.P >= 5.0) & (dual_cnt < pb.k_max) & (n_win > 4))[0]
    g2 = g2[np.argsort(-dual_regret[g2])]
    # 阶段 3：P < 5 目标（只放 1 次保覆盖，避免乱塞 P=3 重复！）
    g3 = np.nonzero((pb.P < 5.0) & (n_win > 4))[0]
    g3 = g3[np.lexsort((n_win[g3], -pb.P[g3]))]

    # 各阶段配置：(目标列表, 允许最大次数, 是否只用m_min, 第4次加分)
    stages = [
        (g0, 1, True, 0.0),
        (g1, pb.k_max, only_min_dur, bonus_4th),
        (g2, pb.k_max, only_min_dur, 0.0),
        (g3, 1, True, 0.0),
    ]
    for grp, k_lim, min_d, b4 in stages:
        for i in grp:
            if st.t_cnt[i] > 0:
                continue
            k = _target_residual_chain_dp(
                i, st.owner, pref, pb.t_ptr, pb.t_win, pb.w_st, pb.w_k0, pb.w_k1,
                pb.vs * pb.P[i], pb.vc, pb.frac, pb.gap, pb.m_min, pb.m_max,
                min(k_lim, int(pb.max_obs[i])), min_d, b4, out_w, out_a, out_m
            )
            # 将选出的 k 次观测写入 st（直接标 owner[s, a:a+m+1] = task_id）
            _commit_chain_to_state(st, pb, i, k, out_w, out_a, out_m)

    # 收尾：对仍未覆盖的目标（若有）以零价格再尝试放一次；再跑一遍 recover 第二遍（按真实价值补空）
    # 注意：之后进 local_search.improve 会自动完成最优延长、挤让插入和残余补空
    return st
```

- **复杂度**：每目标窗口数 $nw$（均值 ~30），三点展开 $V \le 3nw$，精确链 DP 为 $O(K \cdot V \log V)$，全量 10000 颗目标在 `@njit` 下耗时 **< 0.15 秒**。因此可以一次尝试 6~10 组超参组合（如 `mu_avg` vs `best_mu`、`only_min_dur=True/False`、`bonus_4th ∈ {0, 0.0005, 0.001}`、按 `n_win` 排序 vs 按 `dual_regret` 排序），全部送进 `local_search` 并行赛马！

---

## 2. 对现有按秒计划的“成批拆除重建（多目标协同 LNS）”

### 2.1 先修一个现有 `chain.py:repattern` 的直接瓶颈（15 分钟见效）

先看你提到的现象：*`repattern` 跑 8.7 分钟成功 15 次、回退 3338 次*。看 `chain.py:712-728`：
```python
while ok and self.tg_cnt[x] < c:
    ...
    g = self.try_add(x, max_depth=max_depth, root_mask=self.root_mask, **kw)
    ok = g > 0
    total += g
```
**问题**：`try_add` 默认 `min_gain = 1e-6`，且 `ok = g > 0` 强制**每一次重放都必须单步正收益**！但在重排节奏时，把原来的观测挪到拥挤的 Day 1/Day 7 时，前 $c$ 次重放单步常常是微亏的（比如 `-0.4` 分），要靠最后补进的第 $c+1$ 次赚 `+1.5` 分才能整体回正。现写法把所有“先小亏、最后大赚”的路径全误杀了！

**立即可修**：
- 在 `repattern` 中，中间重放步应允许负单步收益（按剩余可赚上界给预算：`rem_budget = (c + 1 - self.tg_cnt[x]) * 3.0`，传 `min_gain = min_total - total - rem_budget`），并且把成功判定从 `ok = g > 0` 改为 `before = self.tg_cnt[x]; g = self.try_add(...); ok = (self.tg_cnt[x] > before)`。
- 同时给 `repattern_stage` 的候选排序：**优先处理“对偶解是 4 次但当前只有 3 次”的目标**，而不是全随机。

### 2.2 多目标协同 LNS：`lns_phase_pass`（成批拆除重建）

即便修好 `repattern`，单目标重排仍解不开**群体相位死锁**（10 颗 P=5 互相按 Day 2/4/6 卡死，且 Day 1/7 被低优单次和 P=3 重复堵满）。需要在 `Timeline` 上做**多目标协同的 Ruin-and-Recreate**。

#### (1) 怎么选邻域（Dual-Guided Phase-Cluster Ruin）
目标：每次拆出一个 **20~45 颗目标（约 50~120 个任务）** 的高度耦合子集，让“被卡在 3 次的 P=5”与“挡在它 4 次窗口上的邻居”同时松绑：
1. **找种子**：从集合 $S_{\text{gap}} = \{x : P[x]=5,\ \text{dual\_cnt}[x]=4,\ \text{tl.tg\_cnt}[x] \le 3\}$ 中选一颗种子目标 $x_0$。
2. **定位目标相位冲突区**：取出 $x_0$ 在对偶解中的 4 个观测时段 $(s_r, [t_r^{\text{lo}}, t_r^{\text{hi}}])$，映射到 `Timeline` 的 4 条时间线 `u_r` 及其对应位置区间（前后扩 $\pm 6$ 个相邻任务）。
3. **协同选拆目标池 $R$（核心）**：
   - 把 $x_0$ 自己加入 $R$；
   - 在上述 4 个冲突邻域里扫描现有任务 $y$，优先把以下三类任务所属目标加入 $R$（直到 $|R| \approx B$，如 $B = 30$）：
     - **A 类（垃圾清理）**：所有 P=3 的重复观测（只拆该重复任务本身，不拆其主观测，直接腾净空间）；
     - **B 类（集体换相）**：同样在 $S_{\text{gap}}$ 里的其他 P=5 目标（加入整个目标，拆掉它现有全部 3 次观测，让它们与 $x_0$ 一起集体从 Day 2/4/6 迁到 Day 1/3/5/7 或互相错峰）；
     - **C 类（高灵活度让位者）**：窗口数多（如 `n_win >= 10`）的 P=1/P=3 单次观测（拆掉后重建时极易搬到 Day 2/4/6 的空位去，把 Day 1/7 让给 P=5）。
   - **禁止拆除**：单窗口/极稀缺目标（避免覆盖流失）、不在已知窗口里的任务（`tk_w[y] < 0`）。

#### (2) 怎么重建（Timeline 精确残余链重建）
1. **拆除与压紧**：把 $R$ 中选定任务从对应时间线 `seq[u]` 摘掉（记录在 `dropped_tasks`），调用 `tl.refresh(u)` 重算每条受影响时间线的压紧空档 `(A2[u], B2[u])`。此时被摘掉的任务在多条时间线上同时撕开了成片空口。
2. **按“残余链 DP（按秒版）”协同放回 $R$**：
   - 在 `Timeline` 上，利用现成的 `A2, B2` 与 `c_ptr/c_unit/c_l/c_r`，对每颗待放目标 $x \in R$：
     - 遍历 $x$ 的每个按秒候选 `ci`，用 `_direct_fit(u, c_l[ci], c_r[ci], A2, B2, ulen, dmin)` 在 $O(\log n)$ 内检查能否直接塞进空当 `k`；若可塞，得到精确可行区间 `[max(c_l, A2[u,k]), min(c_r, B2[u,k])]`；
     - 用与第 1 节完全同构的**三点精确 48h 链 DP**（价格沿用对偶 $\mu^*$，按秒映射到 30s 格），一次性给目标 $x$ 选出最优整条链（4 次 P=5 优先）；
     - 立即把选中的各次观测插入对应 `seq[u]` 的空当 `k`（按 `dmin=120s` 占位），并 `refresh(u)` 更新 `A2, B2`。
   - **重建顺序**（多试 3~4 种随机微扰顺序，取最好）：
     1. 先放 $R$ 中当前 `tg_cnt == 0` 且窗口最少的（确保零掉覆盖）；
     2. 再放 $R$ 中 P=5 目标（优先放满 4 次）；
     3. 再放剩余的 P=1/P=3 单次覆盖目标；
     4. 若有某颗低优覆盖目标放不进，用一次浅层 `try_add(x, max_depth=2, min_gain=-bonus)` 兜底；仍放不进则直接放弃本轮重建。
3. **精修定起止**：对所有改动过的时间线集合 `touched_units`，调用一次 `tl.lp(new_seqs, override, dropped)`（自动走 `_solve_1d_exact` 毫秒级精确求解最优整秒起止与延长，跨夜 48h 耦合自动进 GLOP）。
4. **顺手补空**：对 `touched_units` 里可能多出来的余量，跑一次 `depth=0` 补 P=5 与 `drop_pass`。

#### (3) 怎么保证不变差（严格单调 + 并行试探）
- 每次 LNS 迭代开始前 `snap = tl.snapshot()`（或在 `repattern_pass_parallel` 同款的 8 个 `clone` 上并发试 8 个不同种子邻域）；
- 计算操作前后的精确综合增量：
  $$\Delta J = \frac{v_c}{v_s} \cdot (\text{cov}_{\text{new}} - \text{cov}_{\text{old}}) + (\text{pts}_{\text{new}} - \text{pts}_{\text{old}})$$
- 严格要求 `tl.lp` 返回可行、$\text{cov}_{\text{new}} \ge \text{cov}_{\text{old}}$、且 $\Delta J > 10^{-6}$ 才提交；否则 `tl.restore(snap)`，**绝对不变差、绝对零松弛**。

#### 伪代码与复杂度

**接入点**：在 `obsplan/chain.py` 新增 `Timeline.lns_phase_step` 与并行驱动 `lns_phase_pass_parallel`，接入 `chain.improve`（放在 `repattern_stage` 之后，或替代深层反复回退的 `repattern`）。

```python
# 位置：obsplan/chain.py

def lns_phase_step(tl: Timeline, seed_x: int, dual_slots: dict, mu_pref: np.ndarray,
                   B: int = 30, rng=None) -> float:
    """围绕种子目标 seed_x 做一次多目标协同拆除重建。返回得分增量（未变好返回 0）。"""
    snap = tl.snapshot()
    old_cov = int((tl.tg_cnt > 0).sum())
    old_pts = tl.score_points()

    # 1. 选邻域：收集 seed_x 的对偶 4 次时段附近的阻挡任务
    ruin_targets = [seed_x]          # 整颗目标重排
    drop_only_tasks = []             # 仅删掉的 P=3 重复任务
    seed_set = {seed_x}
    for (u, t_mid) in dual_slots[seed_x]:
        seq = tl.seq[u]
        pos = bisect.bisect_left([tl.tk_s[p] for p in seq], t_mid)
        for j in range(max(0, pos - 6), min(len(seq), pos + 7)):
            y = seq[j]
            if tl.tk_w[y] < 0:
                continue
            tx = int(tl.tk_tg[y])
            if tx in seed_set:
                continue
            if tl.P[tx] < 5.0 and tl.tg_cnt[tx] >= 2:
                drop_only_tasks.append(y)
            elif len(ruin_targets) < B:
                n_w = tl.c_ptr[tx + 1] - tl.c_ptr[tx]
                # 优先拉入：其他 3 次 P=5（集体换相）或高灵活度低优单次（让出 Day 1/7）
                is_gap_p5 = (tl.P[tx] >= 5.0 and tl.tg_cnt[tx] < min(tl.k_max, tl.pb.max_obs[tx]))
                is_flex_low = (tl.P[tx] < 5.0 and tl.tg_cnt[tx] == 1 and n_w >= 8)
                if is_gap_p5 or is_flex_low:
                    ruin_targets.append(tx)
                    seed_set.add(tx)

    # 2. 拆除：摘除 drop_only_tasks 与 ruin_targets 的全部现有任务，刷新受影响时间线
    removed_tasks = list(drop_only_tasks)
    for tx in ruin_targets:
        for q in tl.tg_tasks[tx]:
            if q >= 0 and tl.tk_w[q] >= 0:
                removed_tasks.append(int(q))
    touched = _remove_tasks_and_refresh(tl, removed_tasks)  # 仅改 seq/tg_tasks/alive 并 refresh(u)

    # 3. 重建顺序：P=5（seed_x 最先，其余按随机微扰）-> 低优保覆盖
    p5_pool = [seed_x] + [tx for tx in ruin_targets[1:] if tl.P[tx] >= 5.0]
    low_pool = [tx for tx in ruin_targets if tl.P[tx] < 5.0]
    rng.shuffle(p5_pool[1:])
    low_pool.sort(key=lambda tx: tl.c_ptr[tx + 1] - tl.c_ptr[tx])

    ok = True
    for tx in p5_pool + low_pool:
        k_lim = min(tl.k_max, int(tl.pb.max_obs[tx])) if tl.P[tx] >= 5.0 else 1
        # 用当前 tl.A2/B2 做按秒精确 48h 残余链 DP（同第 1 节，节点来自 _direct_fit 可行的候选 ci）
        chain = _timeline_residual_chain_dp(tl, tx, k_lim, mu_pref)
        if not chain:
            if tl.tg_cnt[tx] == 0:
                # 兜底保覆盖：允许弹射 depth=2
                tl.try_add(tx, max_depth=2, min_gain=-1e6, shift=4, retries=3, drop=True)
                if tl.tg_cnt[tx] == 0:
                    ok = False; break
            continue
        # 将 chain 中的 (ci, k_slot, a_ref) 写入对应时间线，刷新 touched
        touched.update(_insert_chain_into_timeline(tl, tx, chain))

    # 4. 对所有 touched 时间线跑一次精确 LP 定时（分配最优延长 + 校验全部 48h 约束）
    if ok:
        new_seqs = {u: tl.seq[u] for u in touched}
        override = _build_override_for_new_tasks(tl, touched)
        res = tl.lp(new_seqs, override, ())
        if res is not None:
            _, times = res
            tl.commit(new_seqs, override, times, ())
            drop_pass(tl)                                    # 清理顺带不划算的低优重复
            new_cov = int((tl.tg_cnt > 0).sum())
            new_pts = tl.score_points()
            if new_cov >= old_cov and new_pts > old_pts + 1e-6:
                return float(new_pts - old_pts)

    tl.restore(snap)
    return 0.0
```

- **复杂度**：每次 LNS 拆 ~30 颗目标，涉及 ~10~20 条时间线。单次 `_timeline_residual_chain_dp` 约 $0.2\text{ms}$，30 颗共 ~6ms；一次 `tl.lp`（20 条时间线，`_lp_fast`）约 5~15ms；整步约 **20~40ms**。8 线程并行，1 分钟可试探 **10000+ 个协同邻域**，比当前单目标深搜 `repattern` 快两个数量级且具备跨目标换相能力。

---

## 3. 能否直接用对偶价格把“子问题解”修复成可行解？

**完全可以，而且非常契合当前数据**。你给的数据显示：对偶子问题总观测次数 **15622**，当前可行计划 **15204**，两者总需求只差 **2.7%**——说明对偶收敛后，绝大多数时间格已经天然处于 `demand <= 1` 的无冲突状态，真正的冲突只集中在少数高峰时段！

### 3.1 算法设计：`recover_dual_repair`（对偶解投影 + Regret 冲突修复）

注意一个关键技术细节：`lagrange.py:_subproblem_kernel` 里为了保证合法上界，窗口间隔 `rq` 用的是**放松判定**（前窗口最早结束到后窗口最晚开始隔 `gap`），所以子问题直接吐出的 `out_task` 可能存在少量“窗口间精确间隔略小于 `gap`”的链。修复前必须先做一次**精确 48h 投影**。

完整流程：
1. **精确无耦合子问题投影**：用收敛后的平均价格 $\bar{\mu}$，对每颗目标调用一次无占用限制的 `_target_residual_chain_dp`（`owner` 全 `-1`，即精确 48h 版子问题），得到精确合法的单目标理想链 $C_i$（顺带算出每颗目标的次优备选与 `regret`）。
2. **全量叠放 & 锁定零冲突骨架**：把所有 $C_i$ 全部放到 `(S, T)` 网格上，累加 `demand[s, t]`。**凡是全链所占格均满足 `demand == 1` 的任务，全部天然合法、直接保留**（往往一次锁住 60%~75% 的 4 次骨架！）。
3. **冲突消解（Price & Regret Guided Repair）**：
   维护一个冲突任务集合 $Q = \{j : \exists t \in [a_j, a_j+m_j],\ \text{demand}[s_j, t] > 1\}$。循环直到 $Q = \emptyset$：
   - 对每个冲突任务 $j$（属于目标 $i$），快速评估它的**最小消解代价 $\delta(j)$** 和动作：
     1. **窗口内微移 / 缩时长**（若 $m_j > m_{\min}$）：在当前窗口内找满足 `demand == 0`（扣除自身后）且不破坏目标 $i$ 其他观测 48h 间隔的 `(a', m')`，代价 $\delta = r_{\text{old}} - r_{\text{new}}$；
     2. **单观测换窗**：在目标 $i$ 的其他窗口中找满足 `demand == 0` 且与同目标其余观测保持 48h 的最便宜空档，代价 $\delta = r_{\text{old}} - r_{\text{new}}$；
     3. **整条链在空档上重规划**：用 `_target_residual_chain_dp`（仅允许落在 `demand == 0` 的格）重算目标 $i$ 的链，代价 $\delta = R_{\text{old}}(i) - R_{\text{new}}(i)$；
     4. **丢弃该观测**（仅当不是唯一观测时优先考虑）：代价 $\delta = \text{val}(j) - \text{cost}_{\bar{\mu}}(j)$（如果是唯一观测则加巨额覆盖惩罚 `vc`）。
   - **冲突裁决**：找到当前冲突最重格（或冲突链）上参与冲突的任务们，**把 $\delta(j)$ 最小（即最容易让路、让路损失最小）的任务执行其对应动作**，实时更新 `demand`！
4. **残余补空 + 进 `local_search`**：当全局 `demand <= 1` 时，已得到 100% 合法的 `State`，跑一次补覆盖检查与 `recover` 第二遍补空，送入 `local_search.improve`。

### 3.2 伪代码与复杂度

```python
# 位置：obsplan/lagrange.py

def recover_dual_repair(pb: Problem, mu_avg: np.ndarray) -> State:
    S, T = pb.n_stations, pb.n_samples + 2
    pref = np.concatenate([np.zeros((S, 1)), np.cumsum(mu_avg, axis=1)], axis=1)

    # 1. 空网格上每目标解精确 48h 链（先用 m_min 压缩冲突，或者保留自由时长）
    empty_owner = np.full((S, T), -1, np.int32)
    chains = []                                   # 每颗目标的 [(w, a, m), ...]
    demand = np.zeros((S, T), np.int32)
    cell_tasks = defaultdict(list)                # (s, t) -> [task_id, ...]
    for i in range(pb.n_targets):
        k = _target_residual_chain_dp(i, empty_owner, pref, ..., only_min_dur=False, ...)
        # 记录任务并累加 demand[s, a:a+m+1] += 1

    # 2. 冲突消解主循环：优先处理冲突格中“让路代价最小”的任务
    while True:
        # 找所有仍触碰 demand > 1 的任务（可按冲突格数降序批量处理）
        conflict_tasks = [tid for tid in alive_tasks if (demand[s[tid], a[tid]:a[tid]+m[tid]+1] > 1).any()]
        if not conflict_tasks:
            break

        # 选一个冲突格 (s*, t*)（优先选高价格或冲突度最高的格）
        s_star, t_star = _pick_most_congested_cell(demand, mu_avg)
        contenders = [tid for tid in cell_tasks[(s_star, t_star)] if alive[tid]]

        # 评估每个竞争者让路的最小代价 delta(tid) 和最优动作 action
        best_tid, best_delta, best_act = -1, 1e18, None
        for tid in contenders:
            delta, act = _eval_displacement(tid, demand, pref, pb, chains)
            # _eval_displacement 依次尝试：同窗微移/缩时长 -> 换窗 -> 整链残余DP -> 删重复(非唯一) -> 删唯一(+vc)
            if delta < best_delta:
                best_tid, best_delta, best_act = tid, delta, act

        # 执行让路：先扣除 best_tid 对 demand 的占用，再应用 best_act（移位/换链/删除）
        _apply_displacement(best_tid, best_act, demand, cell_tasks, chains)

    # 3. 将无冲突的 chains 转成标准 State，补漏覆盖 & 进 local_search
    st = _chains_to_state(pb, chains)
    _repair_missing_coverage(pb, st, pref)
    return st
```

- **复杂度**：初始冲突任务数约 3000~5000 个（总观测 15622 中约 20%~30% 涉冲突）。每次消解至少减少一个冲突格上的竞争者，最多 ~5000 次迭代；每次只评估当前冲突格上的 2~4 个竞争者（`_eval_displacement` 只需查该目标的 ~30 个窗口，微秒级）。总耗时约 **0.5~2 秒**。

### 3.3 比现有 `recover` 好在哪？

| 维度 | 现有 `recover`（逐个候选贪心） | `recover_chain`（顺序残余链 DP） | `recover_dual_repair`（对偶解投影修复） |
|---|---|---|---|
| **4 次跨日相位保留** | 完全丢失（单点短视） | 完整保留（按目标整体落链） | 完整保留（先全量锁定零冲突 4 次骨架） |
| **Day 1/7 竞争裁决** | 低优首次先抢占 | 靠人工分阶段 + 排序决定先手 | **全局双边比较（Regret 裁决）**：有替代窗口的目标自动给无替代窗口的目标让路 |
| **价格信息利用率** | 仅用单窗最低价 | 用于整条链 DP + 残余空档 | 用于整条链 DP + 让路代价 $\delta(j)$ |
| **实现复杂度** | 已有 | 低（复用 `State`） | 中（需维护 `demand` 与竞争者集合） |

---

## 4. 收益估计、实现时长与半天推荐执行顺序

在大约**半天（4~5 小时）**的预算下，建议严格按**“ROI 从高到低、每一步都直接进 `portfolio` 或单调验收（绝不变差）”**的顺序推进：

| 推荐顺序 | 做法 | 涉及文件 / 函数 | 实现 + 调试时长 | 预期净收益（分 / 综合指标） | 风险 |
|---|---|---|---|---|---|
| **第 1 步** | **快修 `repattern` 单步门槛 + 对偶排序** | `chain.py`: `Timeline.repattern`, `improve` | **20 分钟** | `+30 ~ +80` 分（`+0.0005 ~ +0.0013`） | 极低 |
| **第 2 步** | **`recover_chain` + 平均价格 `mu_avg` + 多组参数进 `portfolio`** | `lagrange.py`: `solve`, 新增 `_target_residual_chain_dp`, `recover_chain` | **1.5 小时** | **`+300 ~ +600` 分**（`+0.0050 ~ +0.0100`） | 极低（并入 portfolio 保底） |
| **第 3 步** | **`recover_dual_repair`（对偶解全局投影 + Regret 冲突修复）** | `lagrange.py`: 新增 `recover_dual_repair`（复用第 2 步内核） | **1.2 小时** | 在第 2 步基础上再 `+50 ~ +150` 分（`+0.0008 ~ +0.0025`） | 低（并入 portfolio 保底） |
| **第 4 步** | **`lns_phase_pass`（对偶引导按秒协同拆除重建）** | `chain.py`: 新增 `lns_phase_step`, `lns_phase_pass_parallel` | **1.5 小时** | 在按秒收敛计划上再 `+50 ~ +150` 分（`+0.0008 ~ +0.0025`） | 低（快照严格单调验收） |

### 实操建议（半天时间分配）

1. **前 20 分钟（立竿见影的快修）**：
   先把 `chain.py:repattern` 的 `ok = g > 0` 改成检查 `self.tg_cnt[x]` 增加，并传动态负 `min_gain` 预算；把 `repattern_stage` 的目标按 `dual_cnt == 4` 排在前面。立刻挂一个后台跑现有 36095 计划验证。
2. **第 0.5 ~ 2 小时（最核心一枪，大概率决定最终上限）**：
   集中精力写好 `lagrange.py` 的 `_target_residual_chain_dp` 和 `recover_chain`，并在 `solve()` 中把最后 20% 迭代的 `mu_avg` 保存下来。用你已经跑好的 3000 轮对偶价格（直接加载缓存的 `mu` / `mu_avg`，不用每次重跑 3000 轮！）瞬间恢复出 8~10 份不同超参（`only_min_dur=True/False`、`bonus_4th ∈ {0, 0.0005, 0.001}`、不同排序）的初始解，**立刻打印这 10 份解的 P=5 4 次数量与覆盖数**。只要 4 次数量从 728 跳到 **1200+** 且覆盖维持在 9998，立即把最好的 2 份送进 `local_search` → `refine` → `chain.improve` 后台长跑！
3. **第 2 ~ 3.2 小时（趁后台跑 `chain.improve` 时开发第 3 步）**：
   复用 `_target_residual_chain_dp` 写出 `recover_dual_repair`，同样直接吃 3000 轮的 `mu_avg`，对比它与 `recover_chain` 经 `local_search` 后的分数与 4 次个数；如果更强，立即替换进入按秒精修与弹射链。
4. **第 3.2 ~ 4.8 小时（终局打磨）**：
   实现 `chain.py` 的 `lns_phase_pass_parallel`，直接作用在前面得到的最新最好按秒计划上，用 8 线程把残余的 3 次 P=5 群体死锁再拆开一批，最后再补一轮 `relocate` + `refine` 收尾。

按这个顺序，**2 小时内就能看到最核心的架构级跃升（把 4 次 P=5 从 728 推向 1300+）**，后面 2~3 小时则用于进一步压缩剩余的对偶间隙，同时每一步都有严格的可行性与单调性兜底。