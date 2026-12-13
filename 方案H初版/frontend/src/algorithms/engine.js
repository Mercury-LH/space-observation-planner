// 三个算法共用的小引擎：站点占用、放置（先到先得 / 少留碎片 / 找最便宜的位置）、评分、
// 局部搜索、按秒精修。逻辑对应 obsplan/greedy.py、local_search.py、refine.py 的简化版，全部确定性。
import { CELL_S, M_MAX, M_MIN, frac, fracSeconds } from "./toyInstance.js";

export function createState(inst) {
  return {
    owner: Array.from({ length: inst.S }, () => new Array(inst.T).fill(-1)), // 占用该格的目标编号
    task: new Array(inst.targets.length).fill(null),                        // 每颗目标的观测 {s, a, m, w}
  };
}

export function cloneState(st) {
  return { owner: st.owner.map((row) => row.slice()), task: st.task.map((x) => (x ? { ...x } : null)) };
}

export function place(st, t, w, s, a, m) {
  for (let c = a; c <= a + m; c += 1) st.owner[s][c] = t;
  st.task[t] = { s, a, m, w };
}

export function unplace(st, t) {
  const k = st.task[t];
  if (!k) return;
  for (let c = k.a; c <= k.a + k.m; c += 1) if (st.owner[k.s][c] === t) st.owner[k.s][c] = -1;
  st.task[t] = null;
}

/** 窗口内可放的开始格。mode：first 最早可行；fit 碎片最少（greedy._find_start）；price 价格和最低（_find_start_priced）。 */
export function findStart(st, inst, win, m, mode = "fit", price = null) {
  const row = st.owner[win.s];
  const T = inst.T;
  let best = -1;
  let bestKey = Infinity;
  let c = win.k0;
  while (c <= win.k1) {
    if (row[c] !== -1) { c += 1; continue; }
    const r0 = c;
    while (c <= win.k1 && row[c] === -1) c += 1;
    const r1 = c - 1;
    if (r1 - r0 < m) continue;
    let g0 = r0;
    while (g0 - 1 >= 0 && row[g0 - 1] === -1 && r0 - g0 <= m + 1) g0 -= 1;
    let g1 = r1;
    while (g1 + 1 < T && row[g1 + 1] === -1 && g1 - r1 <= m + 1) g1 += 1;
    const waste = (a) => {
      const left = a - g0;
      const right = g1 - (a + m);
      return (left > 0 && left < m + 1 ? left : 0) + (right > 0 && right < m + 1 ? right : 0);
    };
    if (mode === "first") return r0;
    const starts = mode === "price" ? range(r0, r1 - m) : [r0, r1 - m];
    for (const a of starts) {
      const key = mode === "price"
        ? cellCost(price[win.s], a, m) * (1 + 1e-9) + 1e-12 * waste(a)
        : waste(a) * 1000 + a;
      if (key < bestKey) { bestKey = key; best = a; }
    }
  }
  return best;
}

export function cellCost(row, a, m) {
  let sum = 0;
  for (let c = a; c <= a + m; c += 1) sum += row[c];
  return sum;
}

export const range = (lo, hi) => {
  const out = [];
  for (let x = lo; x <= hi; x += 1) out.push(x);
  return out;
};

/** 全部候选 (窗口, 时长)：与 greedy.candidates 相同，外层按时长、内层按窗口编号。 */
export function candidates(inst) {
  const out = [];
  for (let m = M_MIN; m <= M_MAX; m += 1) {
    for (const win of inst.windows) if (win.k1 - win.k0 >= m) out.push({ w: win.id, m });
  }
  return out;
}

export function taskValue(inst, t, m) {
  return inst.vs * inst.targets[t].P * frac(m);
}

/** 当前计划的指标。tasks 里若带 dur（按秒精修后），按秒计分。 */
export function metrics(inst, tasks) {
  let covered = 0;
  let score = 0;
  tasks.forEach((k, t) => {
    if (!k) return;
    covered += 1;
    const f = k.dur != null ? fracSeconds(k.dur) : frac(k.m);
    score += inst.targets[t].P * f;
  });
  const combined = 0.5 * covered / inst.targets.length + 0.5 * score / inst.sumP;
  return { covered, score, combined };
}

/** 动画用的快照：按秒给出开始和时长。 */
export function snapshotTasks(st, extra = {}) {
  return st.task.map((k, t) => (k
    ? { t, s: k.s, w: k.w, a: k.a, m: k.m, start: k.start ?? k.a * CELL_S, dur: k.dur ?? k.m * CELL_S, ...(extra[t] || {}) }
    : null)).filter(Boolean);
}

/** 通用贪心（greedy_core 的单次观测版）：按 values 降序逐个尝试，覆盖过的目标跳过。onStep 记录每一次尝试。 */
export function runGreedy(st, inst, cands, values, { mode = "fit", price = null, cutoff = -Infinity, onStep } = {}) {
  const order = cands.map((c, i) => i).sort((i, j) => values[j] - values[i]);
  for (const i of order) {
    if (values[i] < cutoff) break;
    const { w, m } = cands[i];
    const win = inst.windows[w];
    if (st.task[win.t]) continue;
    const a = findStart(st, inst, win, m, mode, price);
    if (a >= 0) place(st, win.t, w, win.s, a, m);
    onStep?.({ cand: cands[i], value: values[i], placed: a >= 0, a });
  }
  return st;
}

function blockersOf(st, s, a, m) {
  const set = new Set();
  for (let c = a; c <= a + m; c += 1) if (st.owner[s][c] !== -1) set.add(st.owner[s][c]);
  return [...set];
}

/** 把目标 b 在自己的全部窗口里重新放（任意站），时长从 mMax 往下试；返回最好的 {w, s, a, m} 或 null。 */
function bestReplacement(st, inst, b, mMax) {
  let best = null;
  for (let m = mMax; m >= M_MIN && !best; m -= 1) {
    for (const w of inst.targets[b].windows) {
      const win = inst.windows[w];
      if (win.k1 - win.k0 < m) continue;
      const a = findStart(st, inst, win, m, "fit");
      if (a >= 0) { best = { w, s: win.s, a, m }; break; }
    }
  }
  return best;
}

/**
 * 局部搜索（local_search.improve 的简化版），每一次成功的改动都记一条事件：
 * 1. 覆盖修复：没排上的目标按优先级从高到低，先找空档放 120 秒；放不下时试着挤让 1–2 个挡路的任务——
 *    挡路的任务缩短、挪到它自己的其他窗口（可以换站），或者整个让出；净收益为正才接受；
 * 2. 压紧 + 补空：同站任务在各自窗口里尽量往前靠，腾出连续空档，再按价值补插；
 * 3. 延长：用剩余空闲时间把任务延长到 240 秒，高优先级先延长。
 */
export function localSearch(st, inst, onEvent) {
  const byPriority = inst.targets.map((x) => x.id).sort((i, j) => inst.targets[j].P - inst.targets[i].P || i - j);
  for (let round = 0; round < 2; round += 1) {
    let changed = false;
    for (const t of byPriority) {
      if (st.task[t]) continue;
      // 1a 空档直接插入
      let done = false;
      for (const w of inst.targets[t].windows) {
        const win = inst.windows[w];
        const a = findStart(st, inst, win, M_MIN, "fit");
        if (a >= 0) {
          place(st, t, w, win.s, a, M_MIN);
          onEvent?.({ kind: "insert", t, detail: { s: win.s } });
          done = changed = true;
          break;
        }
      }
      if (done) continue;
      // 1b 挤让
      const gain = inst.vc + taskValue(inst, t, M_MIN);
      let best = null;
      for (const w of inst.targets[t].windows) {
        const win = inst.windows[w];
        for (let a = win.k0; a + M_MIN <= win.k1; a += 1) {
          const blockers = blockersOf(st, win.s, a, M_MIN);
          if (blockers.length === 0 || blockers.length > 2) continue;
          const trial = cloneState(st);
          blockers.forEach((b) => unplace(trial, b));
          place(trial, t, w, win.s, a, M_MIN);
          let loss = 0;
          const moves = [];
          for (const b of blockers) {
            const old = st.task[b];
            const rep = bestReplacement(trial, inst, b, old.m);
            if (rep) {
              place(trial, b, rep.w, rep.s, rep.a, rep.m);
              loss += taskValue(inst, b, old.m) - taskValue(inst, b, rep.m);
              moves.push({ b, kind: rep.s !== old.s ? "station" : rep.m < old.m ? "shrink" : "shift", from: old, to: rep });
            } else {
              loss += inst.vc + taskValue(inst, b, old.m);
              moves.push({ b, kind: "drop", from: old });
            }
          }
          const net = gain - loss;
          if (net > 1e-12 && (!best || net > best.net + 1e-12)) best = { net, trial, moves, s: win.s };
        }
      }
      if (best) {
        st.owner = best.trial.owner;
        st.task = best.trial.task;
        onEvent?.({ kind: "displace", t, detail: { moves: best.moves, net: best.net, s: best.s } });
        changed = true;
      }
    }
    // 2 压紧 + 补空
    let moved = false;
    for (let s = 0; s < inst.S; s += 1) {
      const order = st.task.map((k, t) => (k && k.s === s ? t : -1)).filter((t) => t >= 0)
        .sort((x, y) => st.task[x].a - st.task[y].a);
      for (const t of order) {
        const k = st.task[t];
        const win = inst.windows[k.w];
        let a = k.a;
        while (a - 1 >= win.k0 && st.owner[s][a - 1] === -1) a -= 1;
        if (a !== k.a) {
          unplace(st, t);
          place(st, t, k.w, s, a, k.m);
          moved = true;
        }
      }
    }
    const before = st.task.filter(Boolean).length;
    const cands = candidates(inst).filter((c) => c.m === M_MIN);
    const values = cands.map((c) => inst.vc + taskValue(inst, inst.windows[c.w].t, c.m));
    const filled = [];
    runGreedy(st, inst, cands, values, { mode: "fit", onStep: (e) => e.placed && filled.push(inst.windows[e.cand.w].t) });
    if (moved || st.task.filter(Boolean).length > before) {
      onEvent?.({ kind: "compact", t: filled[0] ?? -1, detail: { filled, moved } });
      changed = true;
    }
    if (!changed) break;
  }
  // 3 延长
  const extended = [];
  for (const t of byPriority) {
    const k = st.task[t];
    if (!k) continue;
    const win = inst.windows[k.w];
    const m0 = k.m;
    let { a, m } = k;
    while (m < M_MAX) {
      if (a + m + 1 <= win.k1 && st.owner[k.s][a + m + 1] === -1) m += 1;
      else if (a - 1 >= win.k0 && st.owner[k.s][a - 1] === -1) { a -= 1; m += 1; }
      else break;
    }
    if (m !== m0) {
      unplace(st, t);
      place(st, t, k.w, k.s, a, m);
      extended.push({ t, from: m0, to: m });
    }
  }
  if (extended.length) onEvent?.({ kind: "extend", t: extended[0].t, detail: { extended } });
  return st;
}

/**
 * 按秒精修（refine.py 的思路）：任务集合与每个站上的先后顺序不变，窗口两端放宽到真实可见边界
 * （网格端点外的零头秒数），在 120–240 秒、同站留 30 秒切换的约束下最大化 Σ 优先级 × 时长。
 * 后端用线性规划；这里每个站是一条链，用按秒动态规划求精确最优。
 */
export function refineSeconds(st, inst) {
  const out = st.task.map((k) => (k ? { ...k } : null));
  const H = inst.T * CELL_S + 60;
  for (let s = 0; s < inst.S; s += 1) {
    const chain = out.map((k, t) => (k && k.s === s ? t : -1)).filter((t) => t >= 0).sort((x, y) => out[x].a - out[y].a);
    if (!chain.length) continue;
    // F[i][e]：第 i 个任务恰好在 e 秒结束时前 i+1 个任务的最大价值；G 为前缀最大值
    let G = new Array(H + 1).fill(0);
    const choice = [];
    for (const t of chain) {
      const win = inst.windows[out[t].w];
      const lo = Math.max(0, win.k0 * CELL_S - win.dl);
      const hi = Math.min(inst.T * CELL_S, win.k1 * CELL_S + win.dr);
      const P = inst.targets[t].P;
      const F = new Array(H + 1).fill(-Infinity);
      const pick = new Array(H + 1).fill(-1);
      for (let e = lo + 120; e <= Math.min(hi, H); e += 1) {
        for (let d = 120; d <= 240; d += 1) {
          const sStart = e - d;
          if (sStart < lo) break;
          const prev = sStart - CELL_S;
          const base = prev < 0 ? (choice.length ? -Infinity : 0) : G[prev];
          const v = base + P * d;
          if (v > F[e]) { F[e] = v; pick[e] = d; }
        }
      }
      const G2 = new Array(H + 1).fill(-Infinity);
      const arg = new Array(H + 1).fill(-1);
      for (let e = 0; e <= H; e += 1) {
        if (e > 0 && G2[e - 1] >= F[e]) { G2[e] = G2[e - 1]; arg[e] = arg[e - 1]; } else { G2[e] = F[e]; arg[e] = e; }
      }
      choice.push({ t, pick, arg });
      G = G2;
    }
    // 回溯
    let e = choice[choice.length - 1].arg[H];
    for (let i = choice.length - 1; i >= 0; i -= 1) {
      const { t, pick } = choice[i];
      const d = pick[e];
      out[t].start = e - d;
      out[t].dur = d;
      if (i > 0) e = choice[i - 1].arg[e - d - CELL_S];
    }
  }
  return out;
}

/** 检查一份计划（按秒）是否合法：窗口、时长、同站 30 秒切换。测试用。 */
export function checkPlan(inst, tasks) {
  const errors = [];
  const byStation = new Map();
  for (const k of tasks) {
    const win = inst.windows[k.w];
    if (win.t !== k.t || win.s !== k.s) errors.push(`${k.t} 窗口不符`);
    const lo = Math.max(0, win.k0 * CELL_S - (k.refined ? win.dl : 0));
    const hi = Math.min(inst.T * CELL_S, win.k1 * CELL_S + (k.refined ? win.dr : 0));
    if (k.start < lo || k.start + k.dur > hi) errors.push(`${k.t} 超出窗口`);
    if (k.dur < 120 || k.dur > 240) errors.push(`${k.t} 时长 ${k.dur}`);
    if (!byStation.has(k.s)) byStation.set(k.s, []);
    byStation.get(k.s).push(k);
  }
  for (const list of byStation.values()) {
    list.sort((x, y) => x.start - y.start);
    for (let i = 1; i < list.length; i += 1) {
      if (list[i].start < list[i - 1].start + list[i - 1].dur + CELL_S) errors.push(`${list[i - 1].t}/${list[i].t} 切换不足`);
    }
  }
  const seen = new Set();
  for (const k of tasks) { if (seen.has(k.t)) errors.push(`${k.t} 重复`); seen.add(k.t); }
  return errors;
}
