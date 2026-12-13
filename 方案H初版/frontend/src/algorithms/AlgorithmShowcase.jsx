import { useCallback, useEffect, useId, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";
import {
  ArrowCounterClockwiseIcon, ArrowUpRightIcon, ColumnsIcon, CaretLeftIcon, CaretRightIcon, PauseIcon, PlayIcon, XIcon,
} from "@phosphor-icons/react";
import { CELL_S, STATIONS, T_CELLS, buildInstance } from "./toyInstance.js";
import { FEATURES, runAll } from "./algorithms.js";
import { ALGORITHMS, PHASES } from "./content.js";
import { useMotionDialog } from "../InterfaceMotion";
import { SoundToggle } from "../OrbitScene";
import { FullscreenToggle } from "../FullscreenToggle";
import { AuxiliaryDialog } from "../AuxiliaryDialog";
import { AlgorithmMark } from "../AlgorithmMark";
import { Compare } from "./AlgorithmCompare";
import { RelayDiagram } from "./RelayDiagram";
import "./AlgorithmShowcase.css";

const SPAN = T_CELLS * CELL_S;
const pct = (sec) => `${(sec / SPAN) * 100}%`;
const TONE = { 5: "high", 3: "mid", 2: "low" };
const PLABEL = { 5: "高", 3: "中", 2: "低" };

let cache = null;
function getRuns() {
  if (!cache) {
    const inst = buildInstance();
    cache = { inst, runs: runAll(inst) };
  }
  return cache;
}

function useReducedMotion() {
  const [reduced, setReduced] = useState(() => typeof window !== "undefined" && window.matchMedia?.("(prefers-reduced-motion: reduce)").matches);
  useEffect(() => {
    const mq = window.matchMedia?.("(prefers-reduced-motion: reduce)");
    if (!mq) return undefined;
    const on = () => setReduced(mq.matches);
    mq.addEventListener("change", on);
    return () => mq.removeEventListener("change", on);
  }, []);
  return reduced;
}

/** 窗口按站点分车道，重叠的窗口不同车道。 */
function windowLanes(inst) {
  const lanes = {};
  for (let s = 0; s < inst.S; s += 1) {
    const ends = [];
    inst.windows.filter((w) => w.s === s).sort((x, y) => x.k0 - y.k0 || x.t - y.t).forEach((w) => {
      let lane = ends.findIndex((e) => e < w.k0);
      if (lane < 0) { lane = ends.length; ends.push(0); }
      ends[lane] = w.k1;
      lanes[w.id] = lane;
    });
  }
  return lanes;
}

function ghostLanes(ghosts) {
  const out = new Map();
  for (let s = 0; s < STATIONS.length; s += 1) {
    const ends = [];
    ghosts.filter((g) => g.s === s).sort((x, y) => x.a - y.a || x.t - y.t).forEach((g) => {
      let lane = ends.findIndex((e) => e < g.a);
      if (lane < 0) { lane = ends.length; ends.push(0); }
      ends[lane] = g.a + g.m;
      out.set(g.t, lane);
    });
  }
  return out;
}

function Gantt({ inst, step, compact = false, showWindows = true, selected = null }) {
  const lanes = useMemo(() => windowLanes(inst), [inst]);
  const nLanes = useMemo(() => {
    const n = new Array(inst.S).fill(0);
    inst.windows.forEach((w) => { n[w.s] = Math.max(n[w.s], lanes[w.id] + 1); });
    return n;
  }, [inst, lanes]);
  const focus = new Set(step.focus || []);
  const ghosts = step.ghosts || [];
  const gl = ghostLanes(ghosts);
  const maxPrice = step.prices ? Math.max(1e-9, ...step.prices.flat()) : 1;
  const hot = new Set((step.hot || []).map(([s, c]) => `${s}:${c}`));
  const blocked = new Set(step.blockedTargets || []);
  return (
    <div className={`algo-gantt${compact ? " algo-gantt--compact" : ""}`} role="img"
      aria-label={`甘特图：${(step.tasks || []).map((k) => `${inst.targets[k.t].name} 在站点 0${k.s + 1}`).join("，") || "还没有任务"}`}>
      {STATIONS.map((station, s) => (
        <div className="algo-gantt__row" data-muted={selected!=null && selected!==s} key={station.id} style={{ "--lanes": showWindows ? nLanes[s] : 0 }}>
          <div className="algo-gantt__label">
            {!compact && <span>站点</span>}
            <span>{station.short}</span>
          </div>
          <div className="algo-gantt__track">
            <div className="algo-gantt__grid" aria-hidden="true">
              {Array.from({ length: T_CELLS }, (_, c) => <i key={c} />)}
            </div>
            {inst.windows.filter((w) => w.s === s && focus.has(w.t)).map((w) => (
              <div key={`f${w.id}`} className={`algo-gantt__spot algo-tone--${TONE[inst.targets[w.t].P]}${blocked.has(w.t) ? " is-blocked" : ""}`}
                style={{ left: pct(w.k0 * CELL_S), width: pct((w.k1 - w.k0) * CELL_S) }} />
            ))}
            <div className="algo-gantt__lane">
              {ghosts.filter((g) => g.s === s).map((g) => (
                <div key={`g${g.t}`} className={`algo-ghost algo-tone--${TONE[inst.targets[g.t].P]}`}
                  style={{ left: pct(g.start), width: pct(g.dur), "--glane": gl.get(g.t) }}>
                  <span>{inst.targets[g.t].name}</span>
                </div>
              ))}
              {(step.tasks || []).filter((k) => k.s === s).map((k) => (
                <div key={`k${k.t}`}
                  className={`algo-task algo-tone--${TONE[inst.targets[k.t].P]}${k.status ? ` is-${k.status}` : ""}${focus.has(k.t) ? " is-focus" : ""}`}
                  style={{ left: pct(k.start), width: pct(k.dur) }}
                  title={`${inst.targets[k.t].name} · ${PLABEL[inst.targets[k.t].P]}优先级 · ${k.dur} 秒`}>
                  <span className="algo-task__name">{inst.targets[k.t].name}</span>
                  {!compact && <span className="algo-task__dur">{k.dur}s</span>}
                  <i className="algo-task__turn" aria-hidden="true" style={{ width: `${Math.max(0, Math.min(CELL_S, SPAN - k.start - k.dur)) * 100 / k.dur}%` }} />
                </div>
              ))}
            </div>
            {step.prices && (
              <div className="algo-gantt__price" aria-hidden="true">
                {step.prices[s].slice(0, T_CELLS).map((p, c) => (
                  <i key={c} className={hot.has(`${s}:${c}`) ? "is-hot" : undefined} style={{ "--heat": Math.min(1, p / maxPrice) }} />
                ))}
              </div>
            )}
            {showWindows && (
              <div className="algo-gantt__windows" aria-hidden="true">
                {inst.windows.filter((w) => w.s === s).map((w) => (
                  <div key={w.id}
                    className={`algo-window algo-tone--${TONE[inst.targets[w.t].P]}${focus.has(w.t) ? " is-focus" : ""}${blocked.has(w.t) ? " is-blocked" : ""}`}
                    style={{ left: pct(w.k0 * CELL_S), width: pct((w.k1 - w.k0) * CELL_S), "--wlane": lanes[w.id] }}>
                    <span>{inst.targets[w.t].name}</span>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      ))}
      {!compact && (
        <div className="algo-gantt__axis" aria-hidden="true">
          <span />
          <div>
            {[0, 4, 8, 12, 16, 20, 24].map((c) => (
              <b key={c} style={{ left: pct(c * CELL_S) }}>{`${Math.floor((c * 30) / 60)}:${String((c * 30) % 60).padStart(2, "0")}`}</b>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

function LineChart({ series, keys, labels, max, min = 0, height = 96, area }) {
  const W = 260;
  const n = Math.max(2, series.length);
  const y = (v) => height - 6 - ((v - min) / Math.max(1e-9, max - min)) * (height - 14);
  const x = (i) => 4 + (i / (n - 1)) * (W - 8);
  const path = (k) => series.map((d, i) => (Number.isFinite(d[k]) ? `${i ? "L" : "M"}${x(i).toFixed(1)},${y(d[k]).toFixed(1)}` : "")).join(" ");
  let shade = null;
  if (area && series.length > 1) {
    const [a, b] = area;
    const top = series.map((d, i) => `${x(i).toFixed(1)},${y(Math.min(d[a], max)).toFixed(1)}`);
    const bottom = series.map((d, i) => `${x(i).toFixed(1)},${y(Math.max(d[b], min)).toFixed(1)}`).reverse();
    shade = <polygon points={[...top, ...bottom].join(" ")} className="algo-chart__gap" />;
  }
  return (
    <svg className="algo-chart" viewBox={`0 0 ${W} ${height}`} role="img" aria-label={labels.join("、")}>
      {[.25,.5,.75].map(h=><path key={h} d={`M0 ${h*height}h260`} stroke="#bce2ff22" />)}
      {shade}
      {keys.map((k,i)=><circle key={k} cx={x(series.length-1)} cy={y(series.at(-1)[k])} r="3" fill={i ? "#a9d7ff" : "#ffbc8f"} />)}
      {keys.map((k, i) => <path key={k} d={path(k)} className={`algo-chart__line algo-chart__line--${i}`} />)}
    </svg>
  );
}

function StepMetrics({ inst, step }) {
  const m = step.metrics || {};
  const bidding = step.phase === "bid";
  return (
    <dl className="algo-metrics">
      {bidding ? (
        <>
          <div><dt>上界</dt><dd>{Number.isFinite(m.ub) ? m.ub.toFixed(3) : "—"}</dd></div>
          <div><dt>最好可行解</dt><dd>{Number.isFinite(m.lb) ? m.lb.toFixed(3) : "—"}</dd></div>
          <div><dt>冲突格</dt><dd className={m.conflicts ? "is-warn" : "is-ok"}>{m.conflicts}</dd></div>
        </>
      ) : step.phase === "evolve" ? (
        <>
          <div><dt>演化代数</dt><dd>{step.history.at(-1).g}</dd></div>
          <div><dt>最好适应度</dt><dd>{step.history.at(-1).best.toFixed(3)}</dd></div>
          <div><dt>平均适应度</dt><dd>{step.history.at(-1).mean.toFixed(3)}</dd></div>
        </>
      ) : (
        <>
          <div><dt>覆盖</dt><dd>{m.covered ?? 0}<small>/{inst.targets.length}</small></dd></div>
          <div><dt>得分</dt><dd>{(m.score ?? 0).toFixed(1)}</dd></div>
          <div><dt>综合指标</dt><dd>{(m.combined ?? 0).toFixed(3)}</dd></div>
        </>
      )}
    </dl>
  );
}

function WeightChart({ weights }) {
  return <ul className="algo-weights" aria-label="本代最佳权重">
    {FEATURES.map((feature, i) => <li key={feature}>
      <span>{feature}</span>
      <b aria-hidden="true" style={{ "--w": weights[i] / 2 }} />
      <em>{i >= 6 ? "−" : ""}{weights[i].toFixed(2)}</em>
    </li>)}
  </ul>;
}

function RankedTargets({ inst, algo, step }) {
  return <ol className="algo-order" aria-label="候选目标顺序">
    {step.queue.map((q, i) => {
      const target = inst.targets[q.t];
      return <li key={q.t}>
        <span className="algo-order__rank">{i + 1}</span>
        <i className={`algo-dot algo-tone--${TONE[target.P]}`} aria-hidden="true" />
        <strong>{target.name}</strong><span>{PLABEL[target.P]}优先级</span>
        <b>{algo === "B" ? `${q.m * CELL_S} 秒` : q.v.toFixed(2)}</b>
      </li>;
    })}
  </ol>;
}

function StepTelemetry({ inst, algo, step, steps }) {
  return (
    <>
      {step.series?.length === 1 && <StepMetrics step={step} inst={inst} />}
      {step.series?.length > 1 && (
        <section className="algo-widget">
          <h4>价格迭代　第 1 至 {step.iteration} 轮</h4>
          <LineChart series={step.series} keys={["ub", "lb"]} labels={["上界", "最好可行解"]}
            max={Math.max(...steps.filter((x) => x.series).flatMap((x) => x.series.map((d) => d.ub)).filter(Number.isFinite)) * 1.01}
            min={Math.min(...step.series.map((d) => d.lb).filter(Number.isFinite)) * 0.97} area={["ub", "lb"]} />
          <p className="algo-legend"><i className="l0" />上界<i className="l1" />可行计划</p>
          <h4>冲突格数　{step.series[0].conflicts} → {step.series.at(-1).conflicts}</h4>
          <div className="algo-bars">
            {step.series.map((d) => <i key={d.it} style={{ "--h": Math.min(1, d.conflicts / 30) }} title={`第 ${d.it + 1} 轮 ${d.conflicts}`} />)}
          </div>
        </section>
      )}
      {step.weights && step.phase !== "evolve" && <section className="algo-widget">
        <h4>候选打分权重</h4><WeightChart weights={step.weights} />
      </section>}
      {step.history?.length === 1 && <StepMetrics step={step} inst={inst} />}
      {step.history?.length > 1 && <section className="algo-widget">
        <h4>各代适应度　第 0 至 {step.history.at(-1).g} 代</h4>
        <LineChart series={step.history} keys={["best", "mean"]} labels={["最好", "平均"]} max={Math.max(...step.history.map(r=>r.best))+.01} min={Math.min(...step.history.map(r=>r.mean))-.01} height={70} />
        <p className="algo-legend"><i className="l0" />最好<i className="l1" />平均</p>
      </section>}
      {step.queue && step.phase !== "sort" && (
        <section className="algo-widget">
          <h4>{algo === "B" ? "排队顺序（优先级 → 时长）" : "打分排序"}</h4>
          <ol className="algo-queue">
            {step.queue.map((q, i) => {
              const placed = step.tasks?.some((k) => k.t === q.t);
              const blocked = step.blockedTargets?.includes(q.t);
              return (
                <li key={q.t} className={`${placed ? "is-done" : ""}${(step.focus || []).includes(q.t) ? " is-focus" : ""}${blocked ? " is-blocked" : ""}`}>
                  <span className={`algo-dot algo-tone--${TONE[inst.targets[q.t].P]}`} />
                  <b>{inst.targets[q.t].name}</b>
                  <span>{PLABEL[inst.targets[q.t].P]}</span>
                  <em>{algo === "B" ? `${q.m * 30}s` : q.v.toFixed(2)}</em>
                  <small>{placed ? "已排" : step.phase === "sort" ? `#${i + 1}` : blocked ? "被挡" : ["trap", "refine", "done"].includes(step.phase) ? "没排上" : "等待"}</small>
                </li>
              );
            })}
          </ol>
        </section>
      )}
    </>
  );
}

function Player({ inst, algo, steps, reduced, active, startAt }) {
  const [detailsOpen, setDetailsOpen] = useState(false);
  const pinned = Number.isInteger(startAt);
  const [index, setIndex] = useState(pinned ? Math.max(0, Math.min(startAt, steps.length - 1)) : 0);
  const [playing, setPlaying] = useState(!reduced && !pinned);
  const [speed, setSpeed] = useState(1);
  const step = steps[Math.min(index, steps.length - 1)];
  useEffect(() => { if (!pinned) { setIndex(0); setPlaying(!reduced); } }, [algo, reduced, pinned]);
  useEffect(() => {
    if (!playing || !active) return undefined;
    if (index >= steps.length - 1) { setPlaying(false); return undefined; }
    const base = step.phase === "bid" ? 1500 : 1900;
    const id = setTimeout(() => setIndex((i) => Math.min(i + 1, steps.length - 1)), (reduced ? base * 1.6 : base) / speed);
    return () => clearTimeout(id);
  }, [playing, index, speed, steps.length, active, reduced, step.phase]);
  const go = useCallback((d) => { setPlaying(false); setIndex((i) => Math.max(0, Math.min(steps.length - 1, i + d))); }, [steps.length]);
  const onKey = (e) => {
    if (detailsOpen || e.target.closest("input, select") || (e.key === " " && e.target.closest("button"))) return;
    if (e.key === "ArrowRight") { e.preventDefault(); go(1); }
    else if (e.key === "ArrowLeft") { e.preventDefault(); go(-1); }
    else if (e.key === " ") { e.preventDefault(); toggle(); }
  };
  const evolving = step.phase === "evolve";
  const sorting = step.phase === "sort";
  const phases = PHASES[algo];
  const currentPhase = phases.findIndex((p) => p.ids.includes(step.phase));
  const [selected, setSelected] = useState(null);
  const [windows, setWindows] = useState(() => matchMedia("(min-height:790px) and (min-width:920px)").matches);
  const method = ALGORITHMS[algo];
  const last = index >= steps.length - 1;
  function toggle() {
    if (last) setIndex(0);
    setPlaying(last || !playing);
  }
  return (
    <div className="algo-layout algo-player motion-content" onKeyDown={onKey}>
      <aside className="algo-intro">
        <h3>{algo==="E" ? <>进化权重贪心<br/>&amp; 局部搜索</> : method.title}</h3>
        <p>{method.idea}</p>
        <RelayDiagram inst={inst} step={step} selected={selected} onSelect={setSelected} playing={playing && active} />
        <p className="algo-context">演示实例 <span>3 站</span><span>10 个目标</span><span>12 分钟</span></p>
      </aside>
      <section className="algo-console">
        <ol className="algo-phases" aria-label="算法阶段">
          {phases.map((p, i) => {
            const first = steps.findIndex((x) => p.ids.includes(x.phase));
            return (
              <li key={p.label} className={i === currentPhase ? "is-current" : i < currentPhase ? "is-past" : undefined}>
                <button type="button" disabled={first < 0} aria-current={i === currentPhase ? "step" : undefined} onClick={() => { setPlaying(false); setIndex(first); }}>
                  <i aria-hidden="true" />{p.label}
                </button>
              </li>
            );
          })}
        </ol>
        <div className="algo-overview">
          <div>
            <h3>{evolving ? "本代最佳权重" : sorting ? "候选任务排序" : "站点观测时序"}</h3>
            {!evolving && !sorting && <button className="window-toggle" role="switch" aria-checked={windows}
              onClick={()=>setWindows(!windows)} type="button"><i/>可见窗口</button>}
          </div>
          {sorting ? <span>{algo === "B" ? "按优先级和可观测时长排序" : "按候选得分排序"}</span> : <StepMetrics inst={inst} step={step} />}
        </div>
        <div className="algo-stage__main">
          {evolving ? <div className="algo-stage-plot motion-content" key="weights">
            <WeightChart weights={step.weights} />
          </div> : sorting ? <div className="algo-stage-plot motion-content" key="ranking">
            <RankedTargets inst={inst} algo={algo} step={step} />
          </div> : <div className="motion-content algo-schedule" key="schedule">
            <Gantt inst={inst} step={step} selected={selected} showWindows={windows}/>
            <div className="algo-legend algo-legend--key" aria-label="图例">
              <span><i className="algo-dot algo-tone--high" />高优先级</span>
              <span><i className="algo-dot algo-tone--mid" />中优先级</span>
              <span><i className="algo-dot algo-tone--low" />低优先级</span>
              {step.ghosts ? <>
                <span><i className="algo-key-ghost" />候选出价</span>
                <span><i className="algo-key-heat" />时间格价格</span>
              </> : <span><i className="algo-key-turn" />转向</span>}
              {windows && <span><i className="algo-key-window" />可见窗口</span>}
            </div>
          </div>}
        </div>
        <div className="algo-step">
          <div key={index} className="motion-content">
            <strong>{step.title}</strong>
            <p>{step.caption}</p>
          </div>
          <button type="button" aria-haspopup="dialog" className="algo-explain" onClick={()=>{setPlaying(false);setDetailsOpen(true);}}>
            步骤详解 <ArrowUpRightIcon aria-hidden="true"/>
          </button>
        </div>
        <div className="algo-controls">
          <button type="button" onClick={() => { setPlaying(false); setIndex(0); }} aria-label="重置"><ArrowCounterClockwiseIcon size={20} /></button>
          <button type="button" onClick={() => go(-1)} disabled={index === 0} aria-label="上一步"><CaretLeftIcon size={20} /></button>
          <button type="button" className="algo-controls__play" aria-label={playing ? "暂停" : last ? "重播" : "播放"}
            onClick={toggle}>
            {playing ? <PauseIcon size={18} weight="fill" /> : <PlayIcon size={18} weight="fill" />}
            <span>{playing ? "暂停" : last ? "重播" : "播放"}</span>
          </button>
          <button type="button" onClick={() => go(1)} disabled={last} aria-label="下一步"><CaretRightIcon size={20} /></button>
          <input type="range" min={0} max={steps.length - 1} value={index} aria-label="跳到第几步"
            style={{"--done": index*100/(steps.length-1)+"%"}}
            onChange={(e) => { setPlaying(false); setIndex(Number(e.target.value)); }} />
          <span className="algo-controls__counter">{index + 1} / {steps.length}</span>
          <select aria-label="播放速度" value={speed} onChange={(e) => setSpeed(Number(e.target.value))}>
            {[.5,1,2,4].map(velocity=><option key={velocity} value={velocity}>{velocity}×</option>)}
          </select>
        </div>
      </section>
      {detailsOpen && <AuxiliaryDialog title="步骤详解" subtitle={method.title + " · " + step.title}
        onClose={()=>setDetailsOpen(false)}>
        <div className="algo-explainer">
          <p>{step.caption}</p>
          <StepTelemetry inst={inst} algo={algo} step={step} steps={steps} />
          <dl className="algo-rules">
            <div><dt>单次观测</dt><dd>120–240 秒</dd></div>
            <div><dt>转向间隔</dt><dd>30 秒</dd></div>
            <div><dt>高 / 中 / 低优先级满分</dt><dd>5 / 3 / 2 分</dd></div>
          </dl>
        </div>
      </AuxiliaryDialog>}
    </div>
  );
}

const TABS = ["H","E","B","compare"];

export function AlgorithmShowcase({ open, onClose, initial = "H", startAt, audio }) {
  return open ? <ShowcaseDialog onClose={onClose} initial={initial} startAt={startAt} audio={audio} /> : null;
}

function ShowcaseDialog({ onClose, initial, startAt, audio }) {
  const frame = useRef(null);
  const { ref, closing, dismiss } = useMotionDialog(onClose, undefined, frame);
  const [tab, setTab] = useState(TABS.includes(initial) ? initial : "H");
  const scope = useId();
  const reduced = useReducedMotion();
  const { inst, runs } = getRuns();
  const stop = (e) => e.stopPropagation();
  function switchTab(id) {
    setTab(id);
    ref.current.scrollTop = 0;
  }
  return createPortal(
    <dialog ref={ref} className="algo-showcase motion-dialog" data-closing={closing || undefined} aria-labelledby="algo-showcase-title"
      onCancel={(e) => { e.preventDefault(); e.stopPropagation(); if(e.target === e.currentTarget) dismiss(); }}
      onClick={stop} onPointerDown={stop} onKeyDown={stop}>
      <div ref={frame} className="algo-showcase__frame" tabIndex={-1}>
        <header className="algo-showcase__head">
          <h2 id="algo-showcase-title"><img src="/orbit/mark.svg" alt="" width="43" height="38"/>算法介绍</h2>
          <nav className="algo-tabs" role="tablist" aria-label="选择算法">
            {TABS.map((id,i) => {
              const method = ALGORITHMS[id];
              return (
                <button key={id} type="button" role="tab" id={`${scope}-${id}`}
                  aria-selected={tab === id} aria-controls={tab === id ? `${scope}-panel` : undefined}
                  aria-label={method?.name ?? "三者对比"} tabIndex={tab === id ? 0 : -1}
                  onClick={() => switchTab(id)} onKeyDown={(event) => {
                    const delta = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 }[event.key];
                    if (!delta && event.key !== "Home" && event.key !== "End") return;
                    event.preventDefault();
                    const next = event.key === "Home" ? 0 : event.key === "End" ? TABS.length - 1 : (i + delta + TABS.length) % TABS.length;
                    switchTab(TABS[next]);
                    event.currentTarget.parentElement.children[next].focus();
                  }}>
                  {method ? <AlgorithmMark algorithm={id} /> : <ColumnsIcon size={21}/>}
                  <span>{id === "E" ? <>进化权重<span>贪心 &amp; 局部搜索</span></> : id === "B" ? <>固定优先<span>级贪心</span></> : method?.title ?? "三者对比"}</span>
                </button>
              );
            })}
          </nav>
          {audio && <SoundToggle audio={audio}/>}
          <FullscreenToggle />
          <button type="button" className="algo-showcase__close" onClick={() => dismiss()} aria-label="关闭算法介绍">
            <XIcon size={24} weight="light" />
          </button>
        </header>
        <div role="tabpanel" id={`${scope}-panel`} aria-labelledby={`${scope}-${tab}`} className="algo-panel">
          {tab === "compare" ? <Compare inst={inst} runs={runs} Gantt={Gantt} revisit={id=>{
            switchTab(id);
            document.getElementById(`${scope}-${id}`)?.focus({preventScroll:true});
          }}/> : (
            <Player key={tab} inst={inst} algo={tab} steps={runs[tab].steps} reduced={reduced} active={!closing}
              startAt={tab === initial ? startAt : undefined} />
          )}
        </div>
      </div>
    </dialog>,
    document.body,
  );
}

/** 挂载入口：一个按钮 + 全屏演示。放在"规划算法"标题旁即可。 */
export function AlgorithmShowcaseButton({ initial = "H", label = "算法介绍", audio }) {
  const [open, setOpen] = useState(false);
  const content = <><PlayIcon size={14} weight="fill" aria-hidden="true" />{label}</>;
  return (
    <>
      <button type="button" className="algo-showcase-trigger" aria-haspopup="dialog" onClick={(e) => { e.preventDefault(); setOpen(true); }}>
        <span>{content}</span>
        <span className="algo-showcase-trigger__light" aria-hidden="true">{content}</span>
      </button>
      <AlgorithmShowcase open={open} onClose={() => setOpen(false)} initial={initial} audio={audio} />
    </>
  );
}

export default AlgorithmShowcaseButton;
