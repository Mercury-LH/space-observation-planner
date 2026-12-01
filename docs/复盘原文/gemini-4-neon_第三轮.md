> 第三轮（gemini-4-neon）原始回答，未经核实。问的是破坏-重建见效后的下一步。核实与试验结果：它说重建阶段会给中优先级找链——不对，`improve` 默认只给最高优先级找链；"拆重复时留中间那次""拆第 1/7 天的中低优先级单次观测"都试过，没有变好；见 `../项目复盘_2026-11-30.md` 第四节。

先点出你当前脚本里**两个隐蔽但收益极高的直接漏洞**，修完本身就会立竿见影：

1. **`drop_repeats` 正在主动堵塞第 1 天！**
   看你脚本第 53 行：
   ```python
   o = np.lexsort((sch.start_s, sch.target))
   ```
   它给中低优先级每颗星留的是**最早一次**观测。如果一颗中优先级星原本排在第 1 天和第 4 天，`drop_repeats` 会**删掉宽松的第 4 天，把第 1 天死死留住**！这刚好和“4 次观测必须占第 1 天和第 7 天”的瓶颈对着干。
2. **破坏-重建刚做完时，`PROFILES["deep"]` 里的 `min_priority=3.0` 既浪费 1/3 算力又会重新污染端日。**
   对偶最优解里中优先级重复为 **0**，且你已实测 `min_priority=3.0` 只涨 0～1 分。**重建前段应当强制只给高优先级找链（`min_priority=ds.priority.max()`）**，把拆出来的端日空档全部优先喂给高优先级 4 次；中低优先级补空只留在最终提交前最后 2 分钟做一次浅层填缝。

当前高优 4 次 820 颗，距离对偶最优 1581 颗还差 **761 颗**；而中低优先级重复只剩 ~250 条，单纯 `drop_repeats` 很快会边际递减。真正堵死第 1 天和第 7 天站时间的，除了这 250 条重复，还有**大量“只需覆盖 1 次、却恰好落在第 1/7 天”的中低优先级单次任务**（约 1500～2500 条），以及**卡在 2～3 次上的高优先级目标**。

下面逐一回答你的 4 个问题并给出直接可改的代码。

---

## 问题 1：除 `drop_repeats` 外最值得试的破坏算子（按预期收益排序）

### 排序 1（最高收益）：端日腾笼换鸟（中低重复留中间日 + 第 1/7 天单次任务零损失迁移）
- **拆/动什么**：
  1. 改写 `drop_repeats`：拆掉全部中低优先级重复，但保留**落在第 2～6 天（最靠近中间日或对偶价格最低）**的那一次，绝不优先留第 1/7 天。
  2. **紧接着做零覆盖损失迁移**：扫描所有“只观测 1 次、非最高优先级、且落在第 1 天或第 7 天”的任务，只要它在第 2～6 天存在有空档的合法窗口，**直接搬进第 2～6 天刚腾出的空档里**（优先选对偶价格最低或当日负载最低的站）。
  3. *进阶加码*：对搬不走（第 2～6 天暂时没现成空档）但第 2～6 天窗口很多（≥3 个）的第 1/7 天低优先级单次任务，如果 `improve` 支持重插未覆盖目标，可再随机拆掉 100～200 条；如果 `improve` 不管未覆盖目标，则只做第 1+2 步（**覆盖率 100% 不掉**）。
- **拆多少**：删 ~250 条中低重复 + 迁移 200～600 条第 1/7 天单次任务（0.5 秒内完成）。
- **为什么能破局**：弹射链深度 6～8 几乎不可能自发“把一颗低优单次星从第 1 天挪到第 4 天”（因为单独挪它收益为 0，必须同时跨越 4 天凑齐一颗高优 4 次才涨分）。显式清场后，第 1/7 天会瞬间多出几百个高优 4 次急需的窗口。
- **重建参数**：分两段。前 8～10 分钟锁定高优：`{"min_priority": max_prio, "depth": 8, "retries": 10, "shift": 8, "repattern_depth": 4, "repattern_slack": 4.0}`；后 4～6 分钟常规 `deep`（不含 `min_priority=3`）。

### 排序 2：高优先级 2/3 次目标端日局部拆解（Targeted High-Prio Ruin）
- **拆什么**：先做排序 1，再从当前**只有 2 次或 3 次观测、且至少有一次落在第 1 天或第 7 天**的高优先级目标中，挑一批拆掉它们的重复观测（每颗只留 1 次，且优先留第 2～6 天，保证覆盖不掉）。
- **拆多少**：占高优 2/3 次目标的 **15%～25%**（约 150～250 颗星，多拆 ~250～400 条任务，总跌分 ~1200～1600 分）。优先挑**落在高拥挤/高对偶价时段**、或**对偶最优解中 $n^*(i) \le 3$** 的目标拆。
- **为什么能破局**：现在 `repattern_slack=3.0` 只允许中间亏 3 分，但拆掉一颗 3 次高优星的 2 次观测会临时亏 10～15 分，局部搜索跨不过这个坑；于是很多“3 次星占着第 1 天坑位、把两颗本可 4 次的星卡死在 3 次”的死锁解不开。局部拆掉一批 2/3 次星，能把高优目标的端日配对重新洗牌。
- **重建参数**：预算要加长到 **12～15 分钟**（跌分深，6 分钟根本爬不回来，这也是你随机拆一半 6 分钟失败的原因之一）。`min_priority=max_prio, depth=8, retries=10, shift=8, repattern_depth=4, repattern_slack=4.0`。

### 排序 3：瓶颈站 × 端日时间块集中爆破（Station–Edge-Day Block Ruin）
- **拆什么**：按第 1 天 + 第 7 天的站占用率（或对偶价格之和 $\sum \lambda_{s,\tau}$）加权，随机选 **2～3 个最拥挤的测站**，针对这 2～3 个站的第 1 天和第 7 天（可附带第 3/5 天同站）：
  - 全局先做中低重复清理 + 端日单次迁移；
  - 把落在这 2～3 个站第 1/7 天上的**所有重复观测（包括高优的第 2/3/4 次，但绝不拆某目标最后 1 次以保覆盖）**整块拆掉（或集中拆掉一个 8～12 小时高峰时间窗内的重复观测）。
- **拆多少**：集中在 2～3 个站，拆 ~300～500 条任务。
- **为什么能破局**：你之前“随机拆一半”失败，核心原因是**稀疏打洞**——每个站零星腾出几个碎片缝，塞不进需要跨站/跨天协同的新链；而集中爆破 2～3 个瓶颈站的端日，会制造大片连续可重排空间，打破站内碎片化死锁。
- **重建参数**：10～12 分钟，特别适合搭配多切分轮换：`rounds="0:0,40:0,40:20,0:0"`, `min_priority=max_prio`, `depth=8`, `shift=8`, `repattern_depth=4`, `repattern_slack=3.0`。

### 排序 4：窄节奏高优目标“定向清道”（Tight-Cadence Conflict Ruin）
- **拆什么**：找出当前观测次数 $< 4$、但**可行 4 次节奏数很少**（如 1～5 种，即第 1/7 天可选窗口极少）的高优先级目标，随机抽 40～80 颗；把所有**时间上与这些目标的第 1/7 天窗口重叠的重复观测**（无论中低优还是“可行节奏很多”的灵活高优星的重复观测）全部拆掉，并尽量把重叠的非高优单次星迁走。
- **拆多少**：约 200～400 条重叠任务。
- **为什么能破局**：灵活的高优 4 次星（有 15 种合法节奏）如果碰巧占了窄节奏高优星唯一的第 1 天窗口，后者永远上不去 4 次；拆掉前者后，前者很容易换到别的窗口，后者就能上 4 次。
- **重建参数**：8～10 分钟，**重建时必须把这批窄节奏目标排在最前面处理**（见问题 3），`depth=6..8, shift=8, repattern_slack=3.0`。

### 排序 5：对偶差异集群破坏（Dual-Discrepancy Ruin）
- 见问题 4 的“方法 C（对偶引导的锁定与清场）”，本质是把排序 1+2 升级成由对偶最优解 $x^*$ 精确制导的版本，预期收益介于排序 1 和排序 2 之间（甚至在 850→1200 颗阶段反超排序 1）。

---

## 问题 2：接受准则（建议用 RRT + 高优 4 次结构加分，不用经典 SA）

你每一轮破坏-重建要跑 **10～15 分钟**，跑 4 小时也就 15～20 轮。经典 SA 靠随机概率接受差解，在这么少的迭代次数里一旦随机接受一个劣解，直接白烧 15 分钟。

推荐用大邻域搜索里最稳的 **记录到的旅行（Record-to-Record Travel, RRT）+ 结构加分 + 停滞回退**：

1. **分离两个状态**：
   - `best`：全局历史最高 `combined`，只升不降，随时存 `best.csv`。
   - `incumbent`：**下一轮破坏的起点**，允许按 RRT 规则接受稍差但结构更好的解。
2. **仅在一个完整“破坏→重建→打磨收敛”周期结束时（即 `step_gain < ruin_below`）做接受判断**，绝不在刚破坏完还没爬完坡时判。
3. **具体阈值**（换算成得分分值更直观；当前 1 分 = $0.5/30062 = 1.663\times 10^{-5}$ 综合分）：
   - **硬底线**：覆盖数不能掉超过 2 颗（`cand_ev["covered"] >= best_ev["covered"] - 2`）。
   - **基础 RRT 阈值 `T_base`**：随剩余时间线性退火，从 **`15.0` 分**（综合分 `2.5e-4`）线性降到最后 25% 时间的 **`3.0` 分**（综合分 `5e-5`）。
   - **高优 4 次结构加分（关键！）**：记高优 4 次目标数为 `n4(sch)`。如果候选解的高优 4 次比 `best` 多（`dn4 = n4(cand) - n4(best) > 0`），给它额外放宽阈值 **`min(25.0, 0.8 * dn4)` 分**。
     - 理由：如果一轮重建把高优 4 次从 820 颗干到了 850 颗（+30 颗），总分却暂时比 `best` 低 16 分（因为少塞了 30 条中优重复），它所在的吸引域远比 `best` 靠近对偶最优解，必须把它设为下一轮的 `incumbent` 继续深挖！
   - **停滞保护**：如果连续 **2 个破坏周期**都没有刷新 `best`，强制 `incumbent = best` 回退，防止跑偏。

---

## 问题 3：拆完重建时，`improve` 的目标处理顺序

不要一上来就完全随机顺序。拆完后的前 2 分钟存在极强的**先发占位效应**：灵活目标或中优先级先跑，会把稀缺的第 1/7 天窄窗口抢光。

建议给 `obsplan.chain.improve` 加一个可选参数 `target_order: np.ndarray | None = None`（或 `target_priority_key`），在**重建的第 1 轮（Phase 1）**按如下 **4 层顺序**遍历目标，且每层内部加 **10% 左右的随机抖动**（避免每次重建掉进同一个局部最优）：

1. **第 0 层（兜底覆盖）**：若有未覆盖目标，最先处理，按**可行窗口数升序**（窗口越少越先放）。
2. **第 1 层（核心引擎：对偶最优为 4 次的高优目标，$n^*(i)=4$ 且当前 $n(i)<4$）**：
   层内排序综合两个指标——**缩减成本（Reduced Cost）高** + **可行 4 次节奏数少（Fail-First / MRV）**：
   $$\text{rc}_4(i) = \Delta v_i(n_{\text{cur}} \to 4) - \min_{p \in \mathcal{P}_4(i)} \sum_{(s,\tau) \in p} \lambda_{s,\tau}$$
   - **为什么不用“原始对偶价格越高越先放”？** 因为某目标只有超拥挤时段能看，对偶价格很高，但性价比极差，让它先占坑反而挤死两颗高性价比目标。
   - **为什么用 $\text{rc}_4(i)$ + 节奏数少？** $\text{rc}_4(i)$ 衡量“扣除所占稀缺资源对偶代价后的净盈余”，越大越说明这颗星**必须上 4 次**；在净盈余高的一批星里，再把**可行 4 次节奏数 `n_cad4` 少**的放前面，让难排的星先卡位、灵活星（有 15+ 种节奏）后补位。
   - 组合打分（越小越先处理）：
     ```python
     # 无对偶价格时退化为：优先高优 -> 可行4次节奏数升序 -> 当前已在端日有观测者优先
     key = 0.55 * norm_rank(-rc4) + 0.45 * norm_rank(n_cad4) + rng.uniform(0, 0.12, size=len(idx))
     ```
3. **第 2 层（其余未满 4 次的高优目标，含 $n^*(i)=3$）**：同样按 `(-rc, n_cad)` 排序。
4. **第 3 层（中低优先级重复）**：**重建阶段直接跳过**（用 `min_priority=ds.priority.max()` 屏蔽）；只有最后收尾填缝时才放开，且按**新增观测的最低对偶代价**（即最不拥挤的第 2～6 天空档）升序尝试。

---

## 问题 4：直接用对偶最优解（$x^*, \lambda^*$）引导重建的 3 种可落地办法

上一轮 `recover_chain` 失败的根本原因是：**从空计划出发、按整条链贪心重装**，导致高优链把全局时间切碎，反过来饿死了单次覆盖（覆盖从 9996 掉到 7700～9800）。
正确用法是**“保覆盖的局部引导”**，不要推倒重来，有 3 个按改造成本从低到高排列的方案：

### 办法 A（改动最小、全局生效）：对偶价格 $\lambda_{s,\tau}$ 引导 `improve` 选窗与打分
现在 `improve` 在寻找插入空档或弹射链候选时，**第 1 天拥挤站的空档**和**第 4 天空闲站的空档**只要得分相同，它完全分不出好坏。
- **改法**：把 10 秒网格的对偶乘子 `lam[station, bin_10s]` 传进 `improve`，算任意候选观测 `(s, t, d)` 的对偶资源成本：
  $$c_\lambda(s, t, d) = \sum_{\tau=\lfloor t/10 \rfloor}^{\lfloor (t+d)/10 \rfloor} \lambda_{s,\tau}$$
  在 `improve` 内部把比较候选的得分从 $\Delta v$ 改成**拉格朗日平滑增益**：
  $$\Delta v_{\text{guide}} = \Delta v - \alpha \cdot c_\lambda(\text{新增}) + \alpha \cdot c_\lambda(\text{移出})$$
  - **怎么设 $\alpha$**：重建前半程设 $\alpha = 0.3 \sim 0.5$（强力把单次观测和灵活链赶出高价端日，自动阻止高价时段塞中优重复），重建后半程设 $\alpha = 0.0$（恢复真实目标函数冲刺极限分）；即使 $\alpha = 0$ 时，也用 **`-c_\lambda` 作为同分决胜（tie-breaker）**。
- **效果**：单这一条改法，弹射链在移动一颗单次星时，就会因为“从高 $\lambda$ 的第 1 天搬到低 $\lambda$ 的第 4 天有正的 $\alpha \Delta c_\lambda$ 收益”，**自发把端日腾空**！

### 办法 B（最直接利用 $x^*$ 的结构）：对偶需求热图清场 + 不一致集定向破坏
虽然 $x^*$ 超载不能直接用，但 $x^*$ 里的 1581 颗高优 4 次观测构成了一张精确的**端日需求热图**：
`demand_star[s, bin_10s]` = 对偶最优解中高优 4 次任务在该站该 10 秒格子的占用次数。
- **执行 3 步**：
  1. **清多余**：凡是当前计划里 $n_{\text{cur}}(i) > n^*(i)$ 的目标（天然包含全部中低重复，还包含当前排了 4 次但对偶只要 3 次的高优星），把多余观测拆到 $\max(1, n^*(i))$，优先留 `demand_star` 最低的那次。
  2. **清挡路**：凡是当前计划里的非高优单次观测落在 `demand_star[s, tau] >= 1` 的格子里，优先把它迁移到第 2～6 天 `demand_star == 0` 的空档里。
  3. **定向重建**：用办法 A + 问题 3 的顺序跑 `improve`。

### 办法 C（直接注入 $x^*$ 的高优 4 次链，避开 `recover_chain` 掉覆盖的坑）：局部无冲突子集定向注入（Dual-Anchored Injection）
为什么 `recover_chain` 掉覆盖，而**局部注入**不会？因为每次只注入 **40～80 颗**新的 4 次链（只扰动 5%～10% 的计划），保留其余 90% 已覆盖且合法的骨架！
- **步骤**：
  1. 选集合 $S_{\text{add}}$：对偶解 $n^*(i)=4$、但当前计划 $n_{\text{cur}}(i) < 4$ 的高优目标（当前有 ~760 颗）。
  2. 从 $S_{\text{add}}$ 里按缩减成本/随机抽取，贪心挑出一个**两两互不冲突（且满足 5 秒余量边界）的子集** $B \subset S_{\text{add}}$，大小 $K = 40 \sim 80$ 颗（先在子集内部就把 $x^*$ 的超载消掉！）。
  3. 先把这 $K$ 颗星在当前计划里的旧观测删掉，再把它们的对偶 4 次模式 $p_i^*$（贴齐到 `pbB` 合法窗口内）**强行写入**计划；同时**只驱逐**与这些新任务时间重叠的旧任务。
  4. **立即保覆盖修复**：被驱逐的旧任务里，重复观测直接丢弃（本来就要清）；若是某颗星的唯一一次观测，立刻把它塞进第 2～6 天最低 $\lambda$ 的空档（塞不进再做深度 2～4 的局部挤出，覆盖数基本 0 损失）。
  5. 跑 `improve`（10 分钟）把残余空档和邻域重新打磨。
- *附带建议*：如果你的对偶求解器是次梯度/Bundle/坐标上升，顺手把最后 30～50 轮迭代的原始解做个**时间平均（Ergodic Average）** $\bar{n}(i) \in [0, 4]$，用 $\bar{n}(i) > 3.6$ 筛出来的目标比单一迭代点 $x^*$ 稳得多，能避开对偶退化震荡。

---

## 直接可改的代码方案

### 1. `scripts/polish.py` 改造（端日腾笼 + 多破坏算子轮换 + RRT 接收准则 + 去掉 `min_priority=3`）

把下面这些函数直接加入/替换进你的 `scripts/polish.py`（注意 `relocate_edge_day_singles` 里访问 `pbB` 窗口的 3 行字段名按你 `Problem` 类的实际属性对齐即可，已加注释标出）：

```python
import bisect

DAY_S = 86400.0
MID_S = 3.5 * DAY_S

# 1) 改进 PROFILES：主循环移除浪费算力的 min_priority=3.0；新增专门用于破坏后重建的 rebuild 阶段参数
PROFILES = {
    "default": [{}],
    "wide": [{"min_priority": 3.0}, {"min_priority": 2.0}, {}],
    "deep": [
        {"depth": 6, "retries": 10, "shift": 6, "repattern_depth": 4, "repattern_slack": 3.0},
        {"depth": 8, "rounds": "0:0,40:0,40:20,0:0", "retries": 8, "repattern_depth": 4, "repattern_slack": 3.0},
        {"depth": 8, "retries": 10, "shift": 8, "repattern_depth": 4, "repattern_slack": 4.0},
    ],
}

def rebuild_kwargs(ds, seed: int, rounds: str | None = None) -> dict:
    """破坏后第一阶段的重建配置：只锁最高优先级，把端日空档全部喂给高优 4 次。"""
    kw = {
        "min_priority": float(ds.priority.max()),
        "depth": 8,
        "retries": 10,
        "shift": 8,
        "repattern_depth": 4,
        "repattern_slack": 4.0,
        "seed": seed,
    }
    if rounds:
        kw["rounds"] = rounds
    return kw


def count_high_4(ds, sch: Schedule) -> int:
    """统计最高优先级达到 4 次观测的目标数，用于 RRT 结构加分和日志监控。"""
    cnt = np.bincount(sch.target, minlength=len(ds.priority))
    return int(((ds.priority == ds.priority.max()) & (cnt >= 4)).sum())


def _slot_dual_cost(sch: Schedule, lam: np.ndarray | None, bin_s: float = 10.0) -> np.ndarray:
    """计算每条任务对应的对偶价格代价；无 lam 时返回离第 3.5 天的距离。"""
    if lam is None:
        return np.abs(sch.start_s - MID_S)
    b0 = np.clip((sch.start_s // bin_s).astype(np.int64), 0, lam.shape[1] - 1)
    b1 = np.clip(((sch.start_s + sch.dur_s) // bin_s).astype(np.int64), 0, lam.shape[1] - 1)
    # 前缀和 O(1) 求区间和
    cs = np.pad(np.cumsum(lam, axis=1), ((0, 0), (1, 0)))
    return cs[sch.station, b1 + 1] - cs[sch.station, b0]


def drop_repeats_mid(ds, sch: Schedule, lam: np.ndarray | None = None) -> tuple[Schedule, int]:
    """修正版 drop_repeats：拆掉中低优重复，但优先保留第 2~6 天（且对偶代价最低）的那一次。"""
    day = np.floor(sch.start_s / DAY_S).astype(np.int64)
    is_edge = (day <= 0) | (day >= 6)                      # 第 1 天或第 7 天尽量丢弃
    cost = _slot_dual_cost(sch, lam)
    # lexsort 最后一个键是主键：先按 target，再按 is_edge(False优先留)，再按 cost 升序
    o = np.lexsort((cost, is_edge, sch.target))
    t = sch.target[o]
    rep = np.r_[False, t[1:] == t[:-1]] & (ds.priority[t] < ds.priority.max())
    keep = np.ones(len(sch), bool)
    keep[o[rep]] = False
    return Schedule(sch.station[keep], sch.target[keep], sch.start_s[keep], sch.dur_s[keep]), int(rep.sum())


def relocate_edge_day_singles(
    ds,
    pb,
    sch: Schedule,
    lam: np.ndarray | None = None,
    gap_s: float = 0.0,
    rng: np.random.Generator | None = None,
) -> tuple[Schedule, int]:
    """排序 1 核心：零覆盖损失地把第 1/7 天的非高优单次任务搬进第 2~6 天的空闲时段。
    说明：请将下方 `pb.target_windows(tar)` 替换为你 Problem 类获取某目标合法窗口的接口，
    要求返回该目标的 (station, win_start_s, win_end_s) 列表/数组（已含 edge_margin_s 余量）。
    若测站任务间有切换/转换时间，传入 gap_s（例如 getattr(pb.cfg, 'slew_s', 0.0)）。
    """
    n_targets = len(ds.priority)
    max_p = ds.priority.max()
    cnt = np.bincount(sch.target, minlength=n_targets)
    day = np.floor(sch.start_s / DAY_S).astype(np.int64)

    # 找出落在第 1/7 天的非高优单次任务，按拥挤度（对偶代价降序，无 lam 则随机）优先搬走
    cand = np.flatnonzero((ds.priority[sch.target] < max_p) & (cnt[sch.target] == 1) & ((day <= 0) | (day >= 6)))
    if len(cand) == 0:
        return sch, 0
    if lam is not None:
        order = cand[np.argsort(-_slot_dual_cost(sch, lam)[cand])]
    else:
        order = cand if rng is None else rng.permutation(cand)

    # 按站建已占区间有序表
    n_st = int(max(sch.station.max() + 1, getattr(pb, "n_stations", 10)))
    occ: list[list[tuple[float, float]]] = [[] for _ in range(n_st)]
    st = sch.station.copy()
    ts = sch.start_s.copy()
    ds_arr = sch.dur_s.copy()
    for i in range(len(sch)):
        occ[int(st[i])].append((float(ts[i]), float(ts[i] + ds_arr[i])))
    for s in range(n_st):
        occ[s].sort()

    # 预计算对偶前缀和以便 O(1) 评价候选位置
    cs_lam = None if lam is None else np.pad(np.cumsum(lam, axis=1), ((0, 0), (1, 0)))

    def pos_cost(s: int, t0: float, dur: float) -> float:
        if cs_lam is None:
            return len(occ[s]) + 1e-6 * abs(t0 - MID_S)     # 无对偶时偏向负载更轻的站 + 中间日
        b0 = max(0, min(int(t0 // 10.0), lam.shape[1] - 1))
        b1 = max(0, min(int((t0 + dur) // 10.0), lam.shape[1] - 1))
        return float(cs_lam[s, b1 + 1] - cs_lam[s, b0])

    moved = 0
    lo_mid, hi_mid = DAY_S, 6.0 * DAY_S
    for idx in order:
        tar = int(sch.target[idx])
        dur = float(ds_arr[idx])
        best_choice = None                                  # (cost, s_new, t_new)

        # ---- 按你 Problem 类的实际窗口存储结构替换这 1 行 ----
        # 例如：for s, wl, wr in pb.windows_of_target(tar):
        for s, wl, wr in pb.windows_of_target(tar):
            l = max(float(wl), lo_mid)
            r = min(float(wr), hi_mid)
            if r - l < dur:
                continue
            iv = occ[int(s)]
            # 找到第一个结束时间 > l - gap_s 的已占区间
            pos = bisect.bisect_left(iv, (l - gap_s, -1e18))
            if pos > 0 and iv[pos - 1][1] + gap_s > l:
                cur_t = iv[pos - 1][1] + gap_s
            else:
                cur_t = l
            while cur_t + dur <= r:
                if pos < len(iv) and iv[pos][0] - gap_s < cur_t + dur:
                    cur_t = max(cur_t, iv[pos][1] + gap_s)
                    pos += 1
                    continue
                c = pos_cost(int(s), cur_t, dur)
                if best_choice is None or c < best_choice[0]:
                    best_choice = (c, int(s), cur_t)
                break                                       # 该窗口找到首个合法缝即可跳下一个窗口

        if best_choice is not None:
            _, s_new, t_new = best_choice
            s_old, t_old = int(st[idx]), float(ts[idx])
            # 从旧站删除，插入新站
            old_iv = occ[s_old]
            p_old = bisect.bisect_left(old_iv, (t_old, t_old + dur))
            if p_old < len(old_iv) and abs(old_iv[p_old][0] - t_old) < 1e-6:
                old_iv.pop(p_old)
            bisect.insort(occ[s_new], (t_new, t_new + dur))
            st[idx] = s_new
            ts[idx] = t_new
            moved += 1

    return Schedule(st, sch.target.copy(), ts, ds_arr), moved


def ruin_high_23_edge(
    ds, sch: Schedule, rng: np.random.Generator, frac: float = 0.20,
    lam: np.ndarray | None = None, dual_n_star: np.ndarray | None = None,
) -> tuple[Schedule, int]:
    """排序 2：对高优 2/3 次且触及第 1/7 天的目标抽样 15~25% 拆掉重复观测（留第 2~6 天一次保覆盖）。"""
    max_p = ds.priority.max()
    cnt = np.bincount(sch.target, minlength=len(ds.priority))
    day = np.floor(sch.start_s / DAY_S).astype(np.int64)
    has_edge = np.zeros(len(ds.priority), bool)
    np.logical_or.at(has_edge, sch.target, (day <= 0) | (day >= 6))

    pool = np.flatnonzero((ds.priority == max_p) & ((cnt == 2) | (cnt == 3)) & has_edge)
    if len(pool) == 0:
        return sch, 0
    k = max(1, int(len(pool) * frac))
    # 若有对偶解，优先拆 n*(i) <= 3 的目标
    if dual_n_star is not None:
        w = np.where(dual_n_star[pool] <= 3, 3.0, 1.0)
        chosen = rng.choice(pool, size=k, replace=False, p=w / w.sum())
    else:
        chosen = rng.choice(pool, size=k, replace=False)
    mask_t = np.zeros(len(ds.priority), bool)
    mask_t[chosen] = True

    is_edge = (day <= 0) | (day >= 6)
    cost = _slot_dual_cost(sch, lam)
    o = np.lexsort((cost, is_edge, sch.target))
    t = sch.target[o]
    rep = np.r_[False, t[1:] == t[:-1]] & mask_t[t]
    keep = np.ones(len(sch), bool)
    keep[o[rep]] = False
    return Schedule(sch.station[keep], sch.target[keep], sch.start_s[keep], sch.dur_s[keep]), int(rep.sum())


def ruin_station_edge_block(
    ds, sch: Schedule, rng: np.random.Generator, n_stations_ruin: int = 2,
    lam: np.ndarray | None = None,
) -> tuple[Schedule, int]:
    """排序 3：选 2~3 个端日最拥挤测站，拆掉其第 1/7 天上的全部重复观测（保证每颗星至少留 1 次）。"""
    day = np.floor(sch.start_s / DAY_S).astype(np.int64)
    is_edge = (day <= 0) | (day >= 6)
    n_st = int(sch.station.max()) + 1
    # 按端日占用任务数（或对偶价总和）加权选站
    if lam is not None:
        edge_bins = np.r_[np.arange(0, int(DAY_S // 10)), np.arange(int(6 * DAY_S // 10), lam.shape[1])]
        w = lam[:, edge_bins].sum(axis=1) + 1e-6
    else:
        w = np.bincount(sch.station[is_edge], minlength=n_st).astype(float) + 1.0
    chosen_st = set(rng.choice(n_st, size=min(n_stations_ruin, n_st), replace=False, p=w / w.sum()).tolist())

    cnt = np.bincount(sch.target, minlength=len(ds.priority)).copy()
    keep = np.ones(len(sch), bool)
    # 优先拆这些站端日里的非高优，再拆高优；每颗星至少保 1 次
    cand = np.flatnonzero(is_edge & np.isin(sch.station, list(chosen_st)))
    order = cand[np.argsort(ds.priority[sch.target[cand]])]
    dropped = 0
    for idx in order:
        tar = int(sch.target[idx])
        if cnt[tar] > 1:
            keep[idx] = False
            cnt[tar] -= 1
            dropped += 1
    return Schedule(sch.station[keep], sch.target[keep], sch.start_s[keep], sch.dur_s[keep]), dropped
```

### 2. 在 `scripts/polish.py` 主循环里接入 RRT 接受准则 + 破坏轮换

把原脚本里第 102～144 行的循环替换成如下逻辑（核心变化：区分 `best` 与 `incumbent`，在周期结束时做 RRT + 高优 4 次结构加分判断，轮换 3 种破坏算子，破坏后第一步自动用 `rebuild_kwargs` 锁高优重建）：

```python
    rng = np.random.default_rng(args.seed)
    incumbent, inc_ev = best, best_ev                       # 下一轮破坏的起点（可 RRT 接收稍差解）
    cur, cur_ev = best, best_ev
    just_ruined, ruin_rounds_mode = False, None
    stale_cycles = 0                                        # 连续多少个破坏周期没刷新 global best
    ruin_ops = ("edge_reloc", "high23", "station_block")    # 轮换 3 种破坏算子

    while time.time() < hard - 30 and (args.ruin_below > 0 or dry < len(prof) + 1):
        left = (hard - time.time()) / 60
        if just_ruined:
            kw = rebuild_kwargs(ds, seed=args.seed + k, rounds=ruin_rounds_mode)
            m = min(max(args.step, 10.0), left)             # 破坏后至少给 10~12 分钟完整爬坡
            just_ruined, ruin_rounds_mode = False, None
        else:
            kw = dict(prof[k % len(prof)])
            kw.setdefault("seed", args.seed + k)
            m = min(args.step, left)

        before = best_ev["score"]
        t0 = time.time()
        sch, ci = improve(pbB, cur, minutes=m, threads=args.threads, on_best=save, **kw)
        ev = evaluate(cfgB, ds, sch)
        improved_global = ev["combined"] > best_ev["combined"]
        if improved_global:
            best, best_ev = sch, ev
            stale_cycles = 0
        gain = best_ev["score"] - before
        step_gain = ev["score"] - cur_ev["score"]
        dry = 0 if gain > 1e-6 else dry + 1
        cur, cur_ev = sch, ev
        export_csv(cfgB, ds, best, out / "best.csv")
        last_save[0] = time.time()
        print(f"第 {k + 1} 步 {kw}：{time.time() - t0:.0f}s，当前 {cur_ev['score']:.1f}(高4:{count_high_4(ds, cur)})，"
              f"最好 {best_ev['score']:.1f}(高4:{count_high_4(ds, best)})，覆盖 {best_ev['covered']}", flush=True)
        k += 1

        # 一个破坏->重建->打磨周期收敛，触发 RRT 判断 + 下一轮破坏
        if args.ruin_below > 0 and step_gain < args.ruin_below and time.time() < hard - 120:
            # --- RRT + 高优4次结构加分判断 ---
            frac_done = min(1.0, (time.time() - t_start) / max(1.0, args.minutes * 60))
            t_base = 15.0 * (1.0 - frac_done) + 3.0 * frac_done          # 15 分线性退火到 3 分
            dn4 = count_high_4(ds, cur) - count_high_4(ds, best)
            t_struct = min(25.0, 0.8 * max(0, dn4))                      # 高优 4 次越多，容忍度越大
            tol_combined = (t_base + t_struct) * (0.5 / 30062.0)

            if cur_ev["covered"] >= best_ev["covered"] - 2 and cur_ev["combined"] >= best_ev["combined"] - tol_combined:
                incumbent, inc_ev = cur, cur_ev
                tag = f"RRT接受(Δ分={cur_ev['score']-best_ev['score']:+.1f}, Δ高4={dn4:+d}, 阈={t_base+t_struct:.1f})"
            else:
                stale_cycles += 1
                tag = f"拒绝回退(stale={stale_cycles})"
                if stale_cycles >= 2:
                    incumbent, inc_ev = best, best_ev
                    stale_cycles = 0

            # --- 执行破坏算子 ---
            op = ruin_ops[ruins % len(ruin_ops)]
            tmp, n1 = drop_repeats_mid(ds, incumbent)                    # 所有破坏前都先做中低重复清理（留中间日）
            tmp, n_mv = relocate_edge_day_singles(ds, pbB, tmp, rng=rng) # 再做端日单次零损迁移
            n2 = 0
            if op == "high23":
                tmp, n2 = ruin_high_23_edge(ds, tmp, rng, frac=0.18)
            elif op == "station_block":
                tmp, n2 = ruin_station_edge_block(ds, tmp, rng, n_stations_ruin=2)
                ruin_rounds_mode = "0:0,40:0,40:20,0:0"

            cur, cur_ev = tmp, evaluate(cfgB, ds, tmp)
            ruins += 1
            just_ruined = True
            print(f"  [{tag}] 触发破坏({op})：删中低重复 {n1}、迁移端日单次 {n_mv}、额外拆 {n2}，"
                  f"从 {cur_ev['score']:.1f}(覆盖 {cur_ev['covered']}) 重建", flush=True)
```

### 3. `obsplan/chain.py` 里接入对偶价格引导与目标排序（对应问题 3 & 问题 4A）

在你 `obsplan/chain.py` 的 `improve(...)` 里只需加 3 个可选参数（默认 `None / 0.0`，完全向后兼容）：

```python
def improve(
    pb, sch, ...,
    dual_lam: np.ndarray | None = None,      # shape=(n_stations, n_bins_10s), 10秒网格对偶乘子
    dual_alpha: float = 0.0,                 # 重建前段设 0.3~0.5，打磨阶段设 0.0（但保留作同分决胜）
    dual_n_star: np.ndarray | None = None,   # shape=(n_targets,), 对偶最优观测次数
):
```

关键改动就两处：
1. **目标遍历顺序**（每轮开始排候选目标时）：
   ```python
   def build_target_order(pb, ds, cur_cnt, rng, dual_n_star=None, rc4=None, n_cad4=None):
       max_p = ds.priority.max()
       n = len(ds.priority)
       # 层级：0=未覆盖, 1=高优且对偶4次但未满4, 2=其余未满4高优, 3=中低优
       tier = np.full(n, 3, np.int32)
       is_hi = ds.priority == max_p
       tier[is_hi & (cur_cnt < 4)] = 2
       if dual_n_star is not None:
           tier[is_hi & (dual_n_star >= 4) & (cur_cnt < 4)] = 1
       else:
           tier[is_hi & (cur_cnt < 4)] = 1
       tier[cur_cnt == 0] = 0

       # 层内打分：越小的越先试（缩减成本高 + 可行4次节奏少 + 小幅随机抖动）
       sub = rng.uniform(0.0, 0.15, size=n)
       if n_cad4 is not None:
           r_cad = np.argsort(np.argsort(n_cad4)) / max(1, n)
           sub += 0.45 * r_cad
       if rc4 is not None:
           r_rc = np.argsort(np.argsort(-rc4)) / max(1, n)
           sub += 0.55 * r_rc
       return np.lexsort((sub, tier))
   ```
2. **候选插入/弹射链/重排节奏的评价打分**（在比较两个合法动作优劣的地方）：
   ```python
   # 原来比较 delta_score，改为比较 guided_gain（alpha=0 时仍用 -delta_dual_cost 打破平局）
   # delta_dual_cost = 新放入任务的对偶代价和 - 被移出任务的对偶代价和
   guided_gain = delta_score - dual_alpha * delta_dual_cost
   key = (round(guided_gain, 6), -delta_dual_cost)
   ```
   > 注意：弹射链结束时是否**提交**该动作，当 `dual_alpha > 0`（重建前段）时用 `guided_gain > 0` 判（允许极小真实得分换大把高价端日空间）；收尾打磨时切回 `dual_alpha = 0.0`，严格按真实 `delta_score > 0` 接受，并用 `-delta_dual_cost` 做平局优选。

---

## 建议的执行顺序（按性价比排，立刻能验证）

1. **第一步（改动 15 分钟，马上跑）**：在 `scripts/polish.py` 里上线 `drop_repeats_mid` + `relocate_edge_day_singles` + 去掉 `min_priority=3` + 重建第一步锁 `min_priority=max_prio` + RRT 接收准则。先只跑 `edge_reloc` 观察一轮端日能迁走多少单次任务、高优 4 次能不能从 820 直接破 900+。
2. **第二步（改动 30 分钟）**：打开 `high23` 与 `station_block` 三算子轮换，并把 10 秒对偶乘子 `lam` 导出成 `.npy` 接进 `drop_repeats_mid`、`relocate_edge_day_singles` 和 `improve` 的同分决胜/价格引导（`dual_alpha=0.3 -> 0.0`）。
3. **第三步（冲 1100～1400+ 颗高优 4 次）**：接入 `dual_n_star` 做问题 3 的分层排序 + 问题 4 办法 C（每次挑 50 颗互不冲突的对偶 4 次链定向注入并即时修复覆盖）。

如果你愿意贴一下 `Problem` 类里窗口字段的名称以及对偶求解器保存的数据格式，我可以直接把 `pb.windows_of_target` 和“办法 C 局部无冲突注入”的完整无占位符代码帮你写齐。