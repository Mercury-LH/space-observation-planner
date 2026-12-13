// 三个算法在玩具实例上真的跑一遍，把每一步记成快照（steps），界面只负责播放这些快照。
// H：obsplan/lagrange.py（价格协调）；E：greedy.algo_weighted + ga.train + local_search.improve；B：greedy.algo_priority。
// 三个算法最后都做按秒精修（与 app_backend.run_planning 相同，refine_seconds 默认开启）。
import { M_MAX, M_MIN, frac } from "./toyInstance.js";
import {
  candidates, cellCost, cloneState, createState, findStart, localSearch, metrics, place,
  refineSeconds, runGreedy, snapshotTasks, taskValue,
} from "./engine.js";

const name = (inst, t) => inst.targets[t].name;
const pr = (inst, t) => ({ 5: "高", 3: "中", 2: "低" })[inst.targets[t].P];
const secs = (m) => `${m * 30} 秒`;
const stn = (s) => `站点 0${s + 1}`;

function frame(inst, st, extra) {
  const tasks = extra.tasks ?? snapshotTasks(st, extra.marks);
  return { tasks, metrics: metrics(inst, extra.taskList ?? st.task), ...extra };
}

function describeLocal(inst, e) {
  if (e.kind === "insert") {
    return { title: `补排 ${name(inst, e.t)}`, caption: `${stn(e.detail.s)}有空档，可为 ${name(inst, e.t)} 安排 120 秒观测。` };
  }
  if (e.kind === "displace") {
    const parts = e.detail.moves.map(({ b, kind, from, to }) => {
      if (kind === "station") return `${name(inst, b)} 换到${stn(to.s)}`;
      if (kind === "shrink") return `${name(inst, b)} 从 ${secs(from.m)} 缩到 ${secs(to.m)}`;
      if (kind === "shift") return `${name(inst, b)} 调整了窗口内的开始时间`;
      return `${name(inst, b)} 移出计划`;
    });
    return {
      title: `调整时段，补排 ${name(inst, e.t)}`,
      caption: `${parts.join("，")}。空出的时段用于观测 ${name(inst, e.t)}。`,
    };
  }
  if (e.kind === "compact") {
    const list = e.detail.filled.map((t) => name(inst, t));
    return {
      title: "合并空档",
      caption: list.length
        ? `同站任务提前后，空档足以安排  ${list.join("、")}。`
        : "同站任务提前，剩余时段连成一段。",
    };
  }
  const list = e.detail.extended.map(({ t, from, to }) => `${name(inst, t)} ${secs(from)}→${secs(to)}`);
  return { title: "延长", caption: `优先延长高优先级目标的观测。${list.join("，")}。` };
}

function marksFor(e) {
  if (e.kind === "displace") {
    const marks = { [e.t]: { status: "new" } };
    e.detail.moves.forEach(({ b, kind }) => { if (kind !== "drop") marks[b] = { status: "moved" }; });
    return marks;
  }
  if (e.kind === "insert") return { [e.t]: { status: "new" } };
  if (e.kind === "compact") return Object.fromEntries(e.detail.filled.map((t) => [t, { status: "new" }]));
  return Object.fromEntries(e.detail.extended.map(({ t }) => [t, { status: "moved" }]));
}

function localSteps(inst, st, phase = "local") {
  const steps = [];
  localSearch(st, inst, (e) => {
    const { title, caption } = describeLocal(inst, e);
    steps.push(frame(inst, st, { phase, title, caption, marks: marksFor(e), focus: e.kind === "extend" ? [] : [e.t] }));
  });
  if (!steps.length) {
    steps.push(frame(inst, st, { phase, title: "局部搜索", caption: "本轮补排、换位和延长均未提高得分。" }));
  }
  return steps;
}

function refineStep(inst, st) {
  const refined = refineSeconds(st, inst);
  const before = metrics(inst, st.task);
  const after = metrics(inst, refined);
  const tasks = refined.map((k, t) => (k ? { t, s: k.s, w: k.w, a: k.a, m: k.m, start: k.start, dur: k.dur, refined: true, status: "refined" } : null)).filter(Boolean);
  return {
    phase: "refine",
    title: "按秒精修",
    caption: `保留观测顺序，按秒调整开始时间和时长。精修前 ${before.score.toFixed(1)} 分，精修后 ${after.score.toFixed(1)} 分。`,
    tasks,
    taskList: refined,
    metrics: after,
    refinedPlan: refined,
  };
}

// ------------------------------------------------------------------ H 价格协调
export function runH(inst, { iters = 40 } = {}) {
  const { S, T } = inst;
  const steps = [];
  let mu = Array.from({ length: S }, () => new Array(T).fill(0));
  const cands = candidates(inst);
  const recoverAt = new Set([0, 10, 20, 30, iters - 1]);
  let bestUb = Infinity; let bestLb = -Infinity; let bestMu = mu; let theta = 1; let stall = 0;
  const series = [];

  const recover = (price, onStep) => {
    const st = createState(inst);
    const cost = cands.map(({ w, m }) => {
      const win = inst.windows[w];
      let best = Infinity;
      for (let a = win.k0; a + m <= win.k1; a += 1) best = Math.min(best, cellCost(price[win.s], a, m));
      return best;
    });
    const v1 = cands.map(({ w, m }, i) => inst.vc + taskValue(inst, inst.windows[w].t, m) - cost[i]);
    runGreedy(st, inst, cands, v1, { mode: "price", price, cutoff: 0, onStep: (e) => onStep?.(e, "price") });
    const v2 = cands.map(({ w, m }) => inst.vc + taskValue(inst, inst.windows[w].t, m));
    runGreedy(st, inst, cands, v2, { mode: "price", price, onStep: (e) => onStep?.(e, "value") });
    return st;
  };

  const shown = new Set([0, 1, 2, 3, 4, 5, 7, 10, 14, 19, 25, 32, iters - 1]);
  for (let it = 0; it < iters; it += 1) {
    if (recoverAt.has(it)) {
      const st = recover(mu);
      const lb = metrics(inst, st.task).combined;
      if (lb > bestLb) { bestLb = lb; bestMu = mu.map((r) => r.slice()); }
    }
    // 子问题：每颗目标各自挑"价值 − 价格"最高的一次观测（不划算就不出价）
    const bids = [];
    let L = mu.flat().reduce((x, y) => x + y, 0);
    for (const tg of inst.targets) {
      let best = null;
      for (const w of tg.windows) {
        const win = inst.windows[w];
        for (let m = M_MIN; m <= M_MAX; m += 1) {
          for (let a = win.k0; a + m <= win.k1; a += 1) {
            const r = inst.vc + taskValue(inst, tg.id, m) - cellCost(mu[win.s], a, m);
            if (!best || r > best.r) best = { t: tg.id, w, s: win.s, a, m, r };
          }
        }
      }
      if (best && best.r > 0) { bids.push(best); L += best.r; }
    }
    if (L < bestUb - 1e-12) { bestUb = L; stall = 0; } else { stall += 1; if (stall >= 8) { theta = Math.max(theta / 2, 1e-3); stall = 0; } }
    const demand = Array.from({ length: S }, () => new Array(T).fill(0));
    bids.forEach((b) => { for (let c = b.a; c <= b.a + b.m; c += 1) demand[b.s][c] += 1; });
    const conflicts = demand.flat().filter((x) => x > 1).length;
    series.push({ it, ub: bestUb, lb: bestLb, conflicts });
    const g = demand.map((row, s) => row.map((d, c) => ((mu[s][c] <= 0 && d - 1 < 0) ? 0 : d - 1)));
    const norm = g.flat().reduce((x, y) => x + y * y, 0);
    if (shown.has(it) || norm === 0) {
      const hot = [];
      demand.forEach((row, s) => row.forEach((d, c) => { if (d > 1) hot.push([s, c]); }));
      steps.push({
        phase: "bid",
        title: `第 ${it + 1} 轮出价`,
        caption: it === 0
          ? `初始价格为零。${conflicts ? `本轮有 ${conflicts} 个时间格被重复选择，图中以红框标出。` : "各目标选择的时段没有重叠。"}`
          : conflicts
            ? `本轮仍有 ${conflicts} 个时间格被重复选择。下一轮提高这些时段的价格。`
            : "本轮出价没有重叠时段。",
        tasks: [],
        ghosts: bids.map((b) => ({ t: b.t, s: b.s, a: b.a, m: b.m, start: b.a * 30, dur: b.m * 30 })),
        prices: mu.map((r) => r.slice()),
        hot,
        metrics: { covered: 0, score: 0, combined: 0, ub: bestUb, lb: bestLb, conflicts },
        series: series.slice(),
        iteration: it + 1,
      });
    }
    if (norm === 0) break;
    mu = mu.map((row, s) => row.map((x, c) => Math.max(0, x + theta * (L - bestLb) / norm * g[s][c])));
  }
  const last = steps[steps.length - 1];
  last.caption += ` 网格上界 ${bestUb.toFixed(3)}，最好可行解 ${bestLb.toFixed(3)}，相差 ${((bestUb - bestLb) / bestUb * 100).toFixed(1)}%。`;

  // 恢复可行计划：按"价值 − 价格"从高到低放，放在窗口里最便宜的位置
  const st = createState(inst);
  const placed = [];
  const recovered = recover(bestMu, (e, pass) => { if (e.placed) placed.push({ ...e, pass }); });
  const replay = createState(inst);
  placed.forEach((e, i) => {
    const win = inst.windows[e.cand.w];
    place(replay, win.t, win.id, win.s, e.a, e.cand.m);
    steps.push(frame(inst, replay, {
      phase: "recover",
      title: `恢复可行计划 · ${i + 1}/${placed.length}`,
      caption: e.pass === "price"
        ? `按观测价值减去时段价格排序。${name(inst, win.t)} 排入${stn(win.s)}，时长 ${secs(e.cand.m)}。`
        : `按观测价值补排剩余任务。${stn(win.s)} 观测 ${name(inst, win.t)}，时长 ${secs(e.cand.m)}。`,
      marks: { [win.t]: { status: "new" } },
      prices: bestMu,
      focus: [win.t],
    }));
  });
  void st;
  // 局部搜索
  const work = cloneState(recovered);
  steps.push(...localSteps(inst, work).map((x) => ({ ...x, prices: bestMu })));
  const grid = metrics(inst, work.task).combined;
  const fin = refineStep(inst, work);
  steps.push(fin);
  steps.push({
    ...fin,
    phase: "done",
    title: "完成",
    caption: `30 秒网格上，计划的综合指标为 ${grid.toFixed(3)}，上界为 ${bestUb.toFixed(3)}。按秒精修后的指标为 ${fin.metrics.combined.toFixed(3)}。`,
  });
  return { steps, final: fin, ub: bestUb, grid };
}

// ------------------------------------------------------------------ E 进化权重贪心 + 局部搜索
export const FEATURES = ["优先级", "首次覆盖", "任务得分", "机会稀缺度", "窗口紧迫度", "单位资源收益", "冲突代价", "资源占用"];
export const MANUAL_WEIGHTS = [1.0, 1.0, 0.5, 0.3, 0.2, 0.5, 0.2, 0.2];

function features(inst, cands) {
  // window_features 的玩具版：稀缺度 = 1/(1+之后还剩的窗口数)；紧迫度 = 1/(1+之后 12 格内开始的窗口数)；冲突 = 窗口内平均"有几颗目标可见"
  const load = Array.from({ length: inst.S }, () => new Array(inst.T).fill(0));
  inst.windows.forEach((w) => { for (let c = w.k0; c <= w.k1; c += 1) load[w.s][c] += 1; });
  const mean = inst.windows.map((w) => { let x = 0; for (let c = w.k0; c <= w.k1; c += 1) x += load[w.s][c]; return x / (w.k1 - w.k0 + 1); });
  const maxMean = Math.max(...mean);
  return cands.map(({ w, m }) => {
    const win = inst.windows[w];
    const tg = inst.targets[win.t];
    const others = tg.windows.map((id) => inst.windows[id]);
    const after = others.filter((o) => o.k0 > win.k1).length;
    const soon = others.filter((o) => o.k0 > win.k1 && o.k0 <= win.k1 + 12).length;
    const sc = tg.P * frac(m);
    return [tg.P / 5, 1, sc / 5, 1 / (1 + after), 1 / (1 + soon),
      (sc / (m + 1)) / (5 * frac(M_MIN) / (M_MIN + 1)), mean[w] / maxMean, (m + 1) / (M_MAX + 1)];
  });
}

const SIGN = [1, 1, 1, 1, 1, 1, -1, -1];
const aiValues = (F, wts) => F.map((f) => f.reduce((acc, x, j) => acc + SIGN[j] * wts[j] * x, 0));

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function runE(inst, { pop = 12, gens = 6, seed = 99 } = {}) {
  const steps = [];
  const cands = candidates(inst);
  const F = features(inst, cands);
  const greedyScore = (wts) => metrics(inst, runGreedy(createState(inst), inst, cands, aiValues(F, wts), { mode: "fit" }).task).combined;
  // ga.train 的简化版：精英保留 + 锦标赛选择 + BLX 交叉 + 变异，适应度 = 贪心计划的综合指标
  const rnd = mulberry32(seed);
  const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd());
  let P = [MANUAL_WEIGHTS.slice(), ...Array.from({ length: pop - 1 }, () => MANUAL_WEIGHTS.map(() => rnd() * 2))];
  let fit = P.map(greedyScore);
  const history = [];
  const record = (g) => {
    const bi = fit.indexOf(Math.max(...fit));
    history.push({ g, best: fit[bi], mean: fit.reduce((x, y) => x + y, 0) / fit.length });
    steps.push({
      phase: "evolve",
      title: g === 0 ? "第 0 代初始权重" : `演化第 ${g} 代`,
      caption: g === 0
        ? `一组人工权重、${pop - 1} 组随机权重分别生成计划，按综合指标选出本代最佳权重。`
        : `保留上一代最好的两组权重，其余通过交叉和变异生成。本代最佳适应度为 ${fit[bi].toFixed(3)}。`,
      tasks: [],
      weights: P[bi].slice(),
      history: history.slice(),
      metrics: { covered: 0, score: 0, combined: fit[bi] },
    });
  };
  record(0);
  for (let g = 1; g <= gens; g += 1) {
    const order = fit.map((f, i) => i).sort((i, j) => fit[j] - fit[i]);
    const next = [P[order[0]].slice(), P[order[1]].slice()];
    const pick = () => { const c = [0, 1, 2].map(() => Math.floor(rnd() * pop)); return P[c.reduce((b, i) => (fit[i] > fit[b] ? i : b), c[0])]; };
    while (next.length < pop) {
      const p1 = pick(); const p2 = pick();
      next.push(p1.map((x, j) => {
        const alpha = -0.25 + 1.5 * rnd();
        let v = x + alpha * (p2[j] - x);
        if (rnd() < 0.3) v += 0.15 * gauss();
        return Math.min(2, Math.max(0, v));
      }));
    }
    P = next;
    fit = P.map(greedyScore);
    record(g);
  }
  const wBest = P[fit.indexOf(Math.max(...fit))];
  const values = aiValues(F, wBest);
  const order = cands.map((c, i) => i).sort((i, j) => values[j] - values[i]);
  const queue = [];
  const seenT = new Set();
  for (const i of order) { const t = inst.windows[cands[i].w].t; if (!seenT.has(t)) { seenT.add(t); queue.push({ t, m: cands[i].m, s: inst.windows[cands[i].w].s, v: values[i] }); } }
  steps.push({
    phase: "sort",
    title: "按候选得分排序",
    caption: `每个目标取最高分的候选观测，按得分从高到低排列。`,
    tasks: [], queue, weights: wBest, history: history.slice(),
    metrics: { covered: 0, score: 0, combined: 0 },
  });
  const st = createState(inst);
  const replay = createState(inst);
  let n = 0;
  runGreedy(st, inst, cands, values, {
    mode: "fit",
    onStep: (e) => {
      if (!e.placed) return;
      const win = inst.windows[e.cand.w];
      place(replay, win.t, win.id, win.s, e.a, e.cand.m);
      n += 1;
      steps.push(frame(inst, replay, {
        phase: "insert",
        title: `排入 ${name(inst, win.t)}`,
        caption: `${name(inst, win.t)} 的候选得分为 ${e.value.toFixed(2)}。${stn(win.s)} 为它安排 ${secs(e.cand.m)}，优先利用紧凑的空档。`,
        marks: { [win.t]: { status: "new" } },
        focus: [win.t], queue, queueDone: n,
      }));
    },
  });
  const miss = inst.targets.filter((x) => !st.task[x.id]).map((x) => x.name);
  if (miss.length) {
    steps.push(frame(inst, st, { phase: "insert", title: "贪心结束", caption: `仍有 ${miss.length} 个目标待排：${miss.join("、")}。`, focus: [], queue, queueDone: n }));
  }
  steps.push(...localSteps(inst, st));
  const fin = refineStep(inst, st);
  steps.push(fin);
  steps.push({ ...fin, phase: "done", title: "完成", caption: `覆盖 ${fin.metrics.covered}/${inst.targets.length}，得分 ${fin.metrics.score.toFixed(1)}，综合指标 ${fin.metrics.combined.toFixed(3)}。` });
  return { steps, final: fin, weights: wBest };
}

// ------------------------------------------------------------------ B 固定优先级贪心
export function runB(inst) {
  const steps = [];
  const cands = candidates(inst);
  const values = cands.map(({ w, m }) => inst.targets[inst.windows[w].t].P * 10 + frac(m));
  const order = cands.map((c, i) => i).sort((i, j) => values[j] - values[i]);
  const queue = [];
  const seenT = new Set();
  for (const i of order) { const t = inst.windows[cands[i].w].t; if (!seenT.has(t)) { seenT.add(t); queue.push({ t, m: cands[i].m, s: inst.windows[cands[i].w].s, v: values[i] }); } }
  steps.push({
    phase: "sort", title: "按优先级排序",
    caption: "同一优先级内，计划观测时间较长的候选在前。",
    tasks: [], queue, metrics: { covered: 0, score: 0, combined: 0 },
  });
  const st = createState(inst);
  let n = 0;
  const failed = new Map();
  runGreedy(st, inst, cands, values, {
    mode: "first",
    onStep: (e) => {
      const win = inst.windows[e.cand.w];
      if (!e.placed) { if (!st.task[win.t]) failed.set(win.t, true); return; }
      n += 1;
      steps.push(frame(inst, st, {
        phase: "insert",
        title: `排入 ${name(inst, win.t)}`,
        caption: `${name(inst, win.t)} 占用${stn(win.s)}最早的可用时段，时长 ${secs(e.cand.m)}。`,
        marks: { [win.t]: { status: "new" } }, focus: [win.t], queue, queueDone: n,
      }));
    },
  });
  // 卡住的情形：没排上的目标，找出挡住它窗口的任务
  const blocked = inst.targets.filter((x) => !st.task[x.id]);
  const blame = new Map();
  for (const x of blocked) {
    for (const w of x.windows) {
      const win = inst.windows[w];
      for (let c = win.k0; c <= win.k1; c += 1) {
        const o = st.owner[win.s][c];
        if (o >= 0) { if (!blame.has(o)) blame.set(o, new Set()); blame.get(o).add(x.id); }
      }
    }
  }
  const worst = [...blame.entries()].sort((a, b) => b[1].size - a[1].size || inst.targets[b[0]].P - inst.targets[a[0]].P)[0];
  if (worst) {
    const [b, victims] = worst;
    const vs = [...victims].map((t) => `${name(inst, t)}（${pr(inst, t)}）`);
    const k = st.task[b];
    const alt = inst.targets[b].windows.map((id) => inst.windows[id]).filter((w) => w.s !== k.s);
    steps.push(frame(inst, st, {
      phase: "trap",
      title: "窗口冲突",
      caption: `${stn(k.s)} 已为 ${name(inst, b)} 安排 ${secs(k.m)}，与 ${vs.join("、")} 的窗口重叠。${alt.length ? `${name(inst, b)} 也可由${stn(alt[0].s)}观测。` : ""}`,
      marks: { [b]: { status: "blocker" } },
      focus: [...victims],
      blockedTargets: [...victims],
      blocker: b,
      queue, queueDone: n,
    }));
  }
  const fin = refineStep(inst, st);
  steps.push(fin);
  steps.push({ ...fin, phase: "done", title: "完成", caption: `覆盖 ${fin.metrics.covered}/${inst.targets.length}，得分 ${fin.metrics.score.toFixed(1)}，综合指标 ${fin.metrics.combined.toFixed(3)}。` });
  return { steps, final: fin };
}

export function runAll(inst) {
  return { H: runH(inst), E: runE(inst), B: runB(inst) };
}

export { findStart };
