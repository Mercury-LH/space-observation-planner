import { useEffect, useId, useMemo, useState } from "react";
import { ArrowRightIcon, CaretLeftIcon, CaretRightIcon, MinusIcon, XIcon } from "@phosphor-icons/react";
import { createPortal } from "react-dom";
import { AuxiliaryDialog } from "./AuxiliaryDialog";
import { ResultTiming } from "./ResultTiming";
import { ChartBarIcon, ChartDonutIcon, CloudMoonIcon, RowsIcon, SealCheckIcon } from "@phosphor-icons/react";
import { WorkspaceAction } from "./WorkspaceAction";
import { WorkspaceDownloadIcon, animateWorkspaceDownload } from "./WorkspaceDownloadIcon";
import { MotionReveal } from "./InterfaceMotion";
import { algorithmName, api } from "./plannerApi";
import "./ResultsPanel.css";

const pageSize = 50;
const timeOfDay = (utc) => utc.slice(11, 19);
const stationNumber = (id) => String(id).padStart(2, "0");
const statusLabel = { normal: "正常", soft: "软错误", hard: "硬错误", unresolved: "待确认" };
const fmt = (value, digits = 1) => (value == null || Number.isNaN(Number(value)) ? "—"
  : Number(value).toLocaleString("zh-CN", { minimumFractionDigits: digits, maximumFractionDigits: digits }));
const tierLabel = { fast: "快速档", recommended: "推荐档", ten: "十分钟档", polished: "长跑打磨" };

function durationLabel(value) {
  const seconds = Number(value);
  const minutes = Math.floor(seconds / 60);
  const remainder = seconds % 60;
  if (!minutes) return `${seconds} 秒`;
  return remainder ? `${minutes} 分 ${remainder} 秒` : `${minutes} 分钟`;
}

const factorNames = { weather_replay: "天气数据", weather_aware: "天气感知规划", moon: "月光影响", brightness: "目标亮度" };

// 环境因素：标准结果 vs 考虑环境之后的结果（数据来自 result.environment，env_report.report 的输出）
function EnvironmentCompare({ environment, algorithm }) {
  if (!environment) return null;
  const { options, planning, report } = environment;
  const used = Object.keys(factorNames).filter((key) => options[key]).map((key) => factorNames[key]).join("、");
  const rows = report?.summary?.rows ?? [];
  const affected = report?.affected_tasks;
  const peak = Math.max(1, ...rows.map(row => Number(row.score) || 0));
  return (
    <section className="result-environment" aria-labelledby="result-environment-title">
      <h3 id="result-environment-title"><CloudMoonIcon aria-hidden="true" />环境因素对比</h3>
      <p className="form-hint">本次启用{used || "的环境选项为空"}。
        {planning.moon_avoidance_deg ? ` 规划时已避开距月亮不到 ${planning.moon_avoidance_deg}° 的目标。` : ""}
        {planning.weather_aware ? " 规划时按晴空概率调整了任务价值。" : ""}
        {planning.note ? ` ${planning.note.replace(/^算法 \S+ 不支持天气感知规划.*$/, algorithm + "不支持天气感知规划")}。` : ""}</p>
      {rows.length > 0 && <table className="result-environment__table">
        <caption>同一份计划在不同环境下的估算结果</caption>
        <thead><tr><th>情景</th><th>任务数</th><th>覆盖目标</th><th>情景得分</th><th>综合指标</th></tr></thead>
        <tbody>{rows.map((row) => <tr key={row.label}>
          <td>{row.label}</td><td>{row.tasks ?? "—"}</td><td>{fmt(row.covered, row.tasks == null ? 1 : 0)}</td>
          <td className="scenario-score" style={{"--ratio": (Number(row.score) || 0) / peak}}>{fmt(row.score)}</td><td>{fmt(row.combined, 4)}</td>
        </tr>)}</tbody>
      </table>}
      {affected && <>
        <dl className="environment-effects">
          <div><dt>受月光影响</dt><dd>{fmt(affected.moon,0)} 项</dd></div>
          <div><dt>目标过暗</dt><dd>{fmt(affected.dim,0)} 项</dd></div>
        </dl>
        <p className="form-hint">受影响的任务按失败计。
        {report.assumptions?.weather_years ? ` 天气为过去 ${report.assumptions.weather_years} 年同期真实云量（≤ ${report.assumptions.cloud_threshold_pct}% 算晴）回放的平均。` : ""}</p></>}
    </section>
  );
}

function TaskObservation({ task, onClose }) {
  const name = task.target_name || task.target_id;
  const times = [
    ["开始观测", task.observation_start_utc],
    ["观测结束", task.observation_end_utc],
    ["可切换至下一任务", task.switch_release_time_utc],
  ].filter(([,time]) => time);
  const fields = [
    ["目标编号", task.target_id], ["优先级", task.priority],
    ["最低仰角", task.elevation_min, "°"], ["最高仰角", task.elevation_max, "°"],
    ["太阳最高仰角", task.sun_elevation_max, "°"], ["任务得分", task.task_score == null || task.task_score === "" ? null : fmt(task.task_score, 2)],
    ["校验状态", statusLabel[task.validation_status] ?? "未校验"], ["本地复算得分", task.v3_score == null ? null : fmt(task.v3_score, 2)],
  ];
  return <AuxiliaryDialog title={name} onClose={onClose}
    subtitle={`站点 ${stationNumber(task.station_id)} · 任务 ${task.task_id} · ${durationLabel(task.duration_seconds)}`}>
    <section className="task-observation">
      <ol aria-label="观测时序">
        {times.map(([label, time]) =>
          <li key={label}><span>{label}</span>
            <time dateTime={time}>{time.slice(0,10)} <b>{timeOfDay(time)}</b> UTC</time>
          </li>)}
      </ol>
      <dl>
        {fields.map(([label, value, unit]) => value != null && value !== "" &&
          <div key={label}><dt>{label}</dt><dd>{unit ? fmt(value,2) + unit : value}</dd></div>)}
      </dl>
      {task.validation_reasons?.length > 0 && <p>{task.validation_reasons.join("、")}</p>}
    </section>
  </AuxiliaryDialog>;
}

function TaskDetails({ tasks, stationIds }) {
  const [detail, setDetail] = useState(null);
  const [{ page, direction }, setPagination] = useState({ page: 0, direction: null });
  const [query, setQuery] = useState("");
  const [station, setStation] = useState("");
  const [status, setStatus] = useState("");
  const [priority, setPriority] = useState("");
  const priorities = useMemo(() => [...new Set(tasks.map((task) => task.priority).filter(Boolean))], [tasks]);
  const filtered = useMemo(() => {
    const text = query.trim().toLowerCase();
    return tasks.filter((task) => (!station || task.station_id === station)
      && (!priority || task.priority === priority)
      && (!status || (task.validation_status ?? "unchecked") === status)
      && (!text || String(task.target_id).includes(text) || (task.target_name ?? "").toLowerCase().includes(text)));
  }, [tasks, query, station, status, priority]);
  const offset = page * pageSize;
  const rows = filtered.slice(offset, offset + pageSize);
  const lastPage = Math.max(0, Math.ceil(filtered.length / pageSize) - 1);
  const reset = (setter) => (event) => { setter(event.target.value); setPagination({ page: 0, direction: null }); };

  function turnPage(step) {
    setPagination((current) => {
      const next = current.page + step;
      if (next < 0 || next > lastPage) return current;
      return { page: next, direction: step > 0 ? "next" : "previous" };
    });
  }

  return (
    <section className="result-details" aria-labelledby="result-details-title">
      <div className="result-details__head">
        <h3 id="result-details-title">观测任务明细</h3>
        <span aria-live="polite">共 {fmt(filtered.length, 0)} 项</span>
        {lastPage > 0 && <div className="result-jump">
          <label>第 <select aria-label="跳转至任务页" value={page} onChange={event => {
            const next = Number(event.target.value);
            setPagination({ page: next, direction: next > page ? "next" : "previous" });
          }}>{Array.from({length: lastPage + 1}, (_, n) => <option value={n} key={n}>{n+1}</option>)}</select> / {lastPage + 1} 页</label>
        </div>}
      </div>
      <div className="result-filters result-filters--tasks">
        <label>搜索目标<input type="search" value={query} onChange={reset(setQuery)}
          placeholder="编号或名称" aria-label="按目标编号或名称搜索" /></label>
        <label>站点<select value={station} onChange={reset(setStation)} aria-label="按站点筛选">
          <option value="">全部</option>
          {stationIds.map((id) => <option key={id} value={id}>站点 {stationNumber(id)}</option>)}
        </select></label>
        {priorities.length > 1 && <label>优先级<select value={priority} onChange={reset(setPriority)} aria-label="按优先级筛选">
          <option value="">全部</option>
          {priorities.map((value) => <option key={value} value={value}>{value}</option>)}
        </select></label>}
        <label>校验状态<select value={status} onChange={reset(setStatus)} aria-label="按校验状态筛选">
          <option value="">全部</option>
          {Object.entries(statusLabel).map(([value, label]) => <option key={value} value={value}>{label}</option>)}
          <option value="unchecked">未校验</option>
        </select></label>
      </div>
      <table className="result-table" aria-labelledby="result-details-title">
        <thead><tr>
          <th scope="col">目标名称</th><th scope="col">站点</th>
          <th scope="col">观测时段 <span>UTC</span></th><th scope="col">时长</th>
        </tr></thead>
        <tbody key={JSON.stringify([page, station, status, priority, query])} data-turn={direction} className={query ? undefined : "motion-content"}>
          {rows.map((task) => (
            <tr key={task.task_id}>
              <td>
                <button type="button" className="result-table__name" aria-haspopup="dialog"
                  onClick={() => setDetail(task)}>{task.target_name || task.target_id} <CaretRightIcon aria-hidden="true" /></button>
                {task.target_name && <small className="result-table__id" aria-label={`目标编号 ${task.target_id}`}>{task.target_id}{task.priority ? ` · ${task.priority}` : ""}</small>}
              </td>
              <td>{stationNumber(task.station_id)}</td>
              <td>
                <small>
                  {task.observation_start_utc.slice(5, 10)}
                  {task.observation_start_utc.slice(0, 10) !== task.observation_end_utc.slice(0, 10)
                    && <> → {task.observation_end_utc.slice(5, 10)}</>}
                </small>
                <span className="result-table__times">
                  <time dateTime={task.observation_start_utc}>{timeOfDay(task.observation_start_utc)}</time>
                  <span className="result-table__dash">–</span>
                  <time dateTime={task.observation_end_utc}>{timeOfDay(task.observation_end_utc)}</time>
                </span>
              </td>
              <td><span className="result-table__duration">{durationLabel(task.duration_seconds)}</span>
                <small>{task.validation_status ? statusLabel[task.validation_status] : "未校验"}</small>
                {task.validation_reasons?.length > 0 && <small>{task.validation_reasons.join("；")}</small>}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      {detail && createPortal(<TaskObservation task={detail} onClose={() => setDetail(null)} />, document.body)}
      {filtered.length === 0 && <div className="task-empty">
        <p>没有符合条件的任务。</p>
        {(station || priority || status || query) && <button className="inline-control" type="button" onClick={() => {
          setQuery(""); setStation(""); setPriority(""); setStatus(""); setPagination({page:0,direction:null});
        }}>清除筛选</button>}
      </div>}
      {filtered.length > 0 && (
        <div className="result-pages">
          <span aria-live="polite">{offset + 1}–{offset + rows.length} / {filtered.length} 项{filtered.length !== tasks.length ? `（共 ${tasks.length} 项）` : ""}</span>
          {filtered.length > pageSize && <div>
            <WorkspaceAction type="button" aria-label="上一页任务"
              aria-disabled={page === 0} tabIndex={page === 0 ? -1 : 0}
              data-turn="previous" onClick={() => turnPage(-1)}>
              <CaretLeftIcon aria-hidden="true" />
            </WorkspaceAction>
            <WorkspaceAction type="button" aria-label="下一页任务"
              aria-disabled={page === lastPage} tabIndex={page === lastPage ? -1 : 0}
              data-turn="next" onClick={() => turnPage(1)}>
              <CaretRightIcon aria-hidden="true" />
            </WorkspaceAction>
          </div>}
        </div>
      )}
    </section>
  );
}

/** 按规范 v3.0 复算的得分、余量敏感性、编号口径；没校验时显示内部指标。 */
function ScoreSummary({ summary }) {
  const [expanded, setExpanded] = useState(false);
  const optionsId = useId();
  const v3 = summary.v3;
  const metrics = summary.metrics ?? {};
  if (!v3) return (
    <section className="result-metrics" aria-label="内部指标">
      <dl className="result-metrics__grid">
        <div><dt>覆盖目标</dt><dd>{fmt(metrics.covered, 0)}</dd></div>
        <div><dt>观测任务</dt><dd>{fmt(metrics.tasks, 0)}</dd></div>
        <div className="result-metrics__lead"><dt>内部得分</dt><dd>{fmt(metrics.score)}</dd></div>
      </dl>
      <p className="form-hint">完成独立校验后，这里显示按主办方规范 v3.0 复算的得分与错误数。</p>
    </section>
  );
  const base = v3.final_score;
  const drop = value => base && value != null ? `${fmt((value/base-1)*100,2)}%` : "—";
  const five = v3.five_digit_only;
  return (
    <section className="result-metrics" aria-label="按规范 v3.0 复算">
      <dl className="result-metrics__grid">
        <div className="result-metrics__lead"><dt>本地复算得分<small>全期</small></dt><dd>{fmt(v3.final_score)}</dd></div>
        <div><dt>覆盖目标</dt><dd>{fmt(v3.covered, 0)}<small> / {fmt(v3.n_targets, 0)}</small></dd></div>
        <div><dt>观测记录</dt><dd>{fmt(v3.tasks, 0)}</dd></div>
        <div><dt>综合指标</dt><dd>{fmt(v3.combined, 4)}</dd></div>
        <div><dt>错误率系数</dt><dd>{fmt(v3.penalty_factor, 4)}</dd></div>
        <div><dt>硬错误</dt><dd>{v3.hard_errors}</dd></div>
        <div><dt>软错误</dt><dd>{v3.soft_errors}</dd></div>
      </dl>
      {(v3.shrink?.length > 1 || five?.records_affected > 0) && <div className="result-metrics__assumptions">
        <button type="button" aria-expanded={expanded} aria-controls={optionsId} onClick={() => setExpanded(value => !value)}>
          <CaretRightIcon aria-hidden="true" />查看窗口收紧与编号口径测试
        </button>
        <MotionReveal open={expanded} id={optionsId} revealOnOpen>
          {v3.shrink?.length > 1 && <div className="result-metrics__list">
            <h4>预报窗口收紧 · 本地试算</h4>
            <table>
              <thead><tr><th scope="col">每端收紧</th><th scope="col">得分</th><th scope="col">变化</th><th scope="col">硬错误</th><th scope="col">软错误</th></tr></thead>
              <tbody>{v3.shrink.map(row =>
                <tr key={row.shrink_s}><th scope="row">{row.shrink_s} 秒</th>
                  <td>{fmt(row.final_score)}</td><td>{row.shrink_s ? drop(row.final_score) : "基准"}</td>
                  <td>{fmt(row.hard,0)}</td><td>{fmt(row.soft,0)}</td></tr>)}</tbody>
            </table>
          </div>}
          {five?.records_affected > 0 && <div className="result-metrics__list">
            <h4>仅接受五位编号 · 本地试算</h4>
            <p>按此假设，{fmt(five.records_affected,0)} 条记录会计为硬错误，覆盖 {fmt(five.covered,0)} 个目标。实际结果以官方评测为准。</p>
            <strong>{fmt(five.final_score)} 分 <small>{drop(five.final_score)}</small></strong>
          </div>}
        </MotionReveal>
      </div>}
    </section>
  );
}

function PlanStats({ stats }) {
  const [metric, setMetric] = useState("hours");
  if (!stats) return null;
  const maximum = Math.max(1, ...stats.stations.map(row => row[metric]));
  return (
    <section className="plan-stats" aria-label="计划统计">
      <div>
        <h4>各优先级目标的观测次数</h4>
        {stats.by_priority.map(row => (
          <section className="priority-band" key={row.priority}>
            <h5>{row.label}优先级 <span>{fmt(row.targets, 0)} 个目标</span></h5>
            <div className="priority-band__rail" aria-hidden="true">
              {Object.entries(row.observations).map(([times, count]) =>
                <i key={times} data-times={times} style={{flexGrow: count}} />)}
            </div>
            <div className="priority-band__legend">
              {Object.entries(row.observations).map(([times, count]) =>
                <span key={times}><i data-times={times} />{times} 次 <b>{fmt(count,0)} 个</b></span>)}
            </div>
          </section>
        ))}
      </div>
      <div>
        <div className="stats-heading">
          <h4>各站观测分布</h4>
          <div role="group" aria-label="切换条形图指标">
            {[["hours", "观测时长"], ["tasks", "任务数"]].map(([key,label]) =>
              <button type="button" key={key} aria-pressed={metric === key} onClick={() => setMetric(key)}>{label}</button>)}
          </div>
        </div>
        <ul className="plan-stats__bars">{stats.stations.map((row) => (
          <li key={row.station}>
            <span>站点 {stationNumber(row.station)}</span>
            <i style={{ "--share": row[metric] / maximum }} aria-hidden="true" />
            <span>{metric === "tasks" ? `${fmt(row.tasks,0)} 项` : `${fmt(row.hours)} 小时`}</span>
          </li>
        ))}</ul>
      </div>
    </section>
  );
}

export default function Results({ algorithms, planner, onRun, source = "preset", onSource = () => {} }) {
  const [loaded, setLoaded] = useState(null);
  const [presetError, setPresetError] = useState("");
  const [retry, setRetry] = useState(0);
  const [view, setView] = useState("overview");
  const [presets, setPresets] = useState(null);
  const { run, history } = planner;
  useEffect(() => {
    const controller = new AbortController();
    api("/presets", { signal: controller.signal }).then(
      ({ presets: list }) => { if (!controller.signal.aborted) { setPresets(list); setPresetError(""); } },
      error => { if (!controller.signal.aborted) { setPresets([]); setPresetError(error.message); } },
    );
    return () => controller.abort();
  }, [retry]);
  const preset = source.startsWith("preset") ? (presets ?? []).find((item) => `preset:${item.id}` === source)
    ?? (source === "preset" ? presets?.[0] : null) : null;
  const showPreset = source.startsWith("preset");
  const path = preset ? `/presets/${preset.id}/result` : !showPreset && run?.revision ? `/runs/${run.id}/result` : null;
  const revision = showPreset ? null : run?.revision;
  const current = loaded?.path === path && loaded.revision === revision && loaded.retry === retry ? loaded : null;
  const result = current?.data;
  const failed = showPreset && presetError ? presetError : current?.error;
  useEffect(() => {
    if (!path) return;
    const controller = new AbortController();
    api(path, { signal: controller.signal }).then(
      (data) => { if (!controller.signal.aborted) { setLoaded({ path, revision, retry, data });  } },
      error => { if (!controller.signal.aborted) setLoaded({ path, revision, retry, error: error.message }); },
    );
    return () => controller.abort();
  }, [path, revision, retry]);

  const selected = showPreset ? (preset ? `preset:${preset.id}` : "") : run?.id ?? "";
  const historyControl = <div className="result-filters result-history">
    <div className="result-history__source">
      <label>
        <select aria-label="选择结果" value={selected} onChange={event => {
          setView("overview");
          const value = event.target.value;
          if (value.startsWith("preset:")) { onSource(value); return; }
          onSource("run");
          planner.select(history.find(item => item.id === value));
        }}>
          {(presets ?? []).map(item => <option key={item.id} value={`preset:${item.id}`}>{item.title}（预置）</option>)}
          {showPreset && !preset && <option value="" disabled>{presets === null ? "正在读取正式结果…" : "正式结果暂不可用"}</option>}
          {!showPreset && !run && <option value="" disabled>尚无运行记录</option>}
          {history.map(item => <option key={item.id} value={item.id}>
            {algorithmName(algorithms, item.request.algo)} · {tierLabel[item.request.tier] ?? ""} · {item.request.days} 天 {item.request.stations.length} 站 · {new Date(item.created * 1000).toLocaleString()} · {item.state === "ready" ? "已完成" : item.stage}
          </option>)}
        </select>
      </label>
      {result && <span>{algorithmName(algorithms, result.summary.request.algo).split("（")[0]} · {result.summary.request.days} 天 · {result.stationIds.length} 站</span>}
    </div>
    {!result && <WorkspaceAction type="button" onClick={onRun}>前往运行 <ArrowRightIcon aria-hidden="true" /></WorkspaceAction>}
  </div>;
  if (failed) return <>{historyControl}<p role="alert">{failed}</p><WorkspaceAction type="button" onClick={() => setRetry(value => value + 1)}>重新读取</WorkspaceAction></>;
  if (showPreset && presets && !preset) return <>{historyControl}<p role="status">暂无正式提交文件。</p></>;
  if (!showPreset && !run?.revision) return <>{historyControl}<p role="status">{run ? run.error || run.stage : "尚无观测计划。保存配置后即可开始规划。"}</p>{planner.error && <p role="alert">{planner.error}</p>}</>;
  if (!result) return <>{historyControl}<p role="status">正在读取观测计划…</p></>;
  const { summary, tasks, stationIds } = result;
  const views = [
    ["overview", "结果总览", ChartDonutIcon],
    ...(summary.stats ? [["stats", "计划统计", ChartBarIcon]] : []),
    ["tasks", "任务明细", RowsIcon],
    ...(result.environment ? [["environment", "环境对比", CloudMoonIcon]] : []),
  ];
  const active = views.some(([key]) => key === view) ? view : "overview";
  const valid = preset ? Boolean(summary.validation?.legal && summary.v3?.clean) : run.validation_state === "passed";
  const validating = !preset && ["queued", "running"].includes(run.validation_state);
  const issues = preset ? !valid : run.validation_state === "issues";
  const ValidationIcon = valid ? SealCheckIcon : issues ? XIcon : MinusIcon;
  const notes = summary.notes ?? {};
  const files = result.files;
  return (
    <div className="plan-results motion-content" key={path}>
      <header className="result-route">
        {historyControl}
        <nav className="result-views" aria-label="结果视图" style={{"--view":views.findIndex(([id]) => id === active), "--views":views.length}}>
          {views.map(([key, title, Icon]) =>
            <button type="button" key={key} aria-pressed={key === active} onClick={event => {
              if (key !== active) {
                event.currentTarget.closest(".workspace-drawer__body")?.scrollTo(0, 0);
                setView(key);
              }
            }}>
              <Icon aria-hidden="true" />{title}
            </button>)}
        </nav>
      </header>
      <section hidden={active !== "overview"} className="result-section result-general" aria-label="结果总览">
        <ResultTiming result={result}>
        <div className="result-score">
          {!preset && <strong>本次结果 · {run.id.slice(0, 8)}</strong>}
          <div className="result-verdict">
            <span data-valid={valid} data-issues={issues}><ValidationIcon aria-hidden="true" />{valid ? "本地独立校验通过" : validating ? "独立校验进行中" : issues ? "校验发现问题" : "待独立校验"}</span>
          </div>
          <ScoreSummary summary={summary} />
        </div>
        </ResultTiming>
      </section>
      {summary.stats && <section hidden={active !== "stats"} className="result-section">
        <PlanStats stats={summary.stats} />
      </section>}
      <section hidden={active !== "tasks"} className="result-section">
        <TaskDetails key={preset?.id ?? run.id} tasks={tasks} stationIds={stationIds} />
      </section>
      {result.environment && <section hidden={active !== "environment"} className="result-section">
        <EnvironmentCompare environment={result.environment} algorithm={algorithmName(algorithms, summary.request.algo)} />
      </section>}
      <div className="result-downloads">
        {files.submission && <WorkspaceAction as="a" className="result-downloads__plan" href={files.submission}
          download onClick={animateWorkspaceDownload}>
          <WorkspaceDownloadIcon />提交计划 JSON
        </WorkspaceAction>}
        {files.csv && <WorkspaceAction as="a" className="result-downloads__summary" href={files.csv}
          download onClick={animateWorkspaceDownload}>
          <WorkspaceDownloadIcon />计划 CSV
        </WorkspaceAction>}
        {files.summary && <WorkspaceAction as="a" className="result-downloads__summary" href={files.summary}
          download onClick={animateWorkspaceDownload}>
          <WorkspaceDownloadIcon />摘要 JSON
        </WorkspaceAction>}
        {files.validation && <WorkspaceAction as="a" href={files.validation} download onClick={animateWorkspaceDownload}>
          <WorkspaceDownloadIcon />逐任务校验报告
        </WorkspaceAction>}
        <button type="button" className="inline-control" onClick={onRun}>前往运行 <ArrowRightIcon aria-hidden="true" /></button>
      </div>
      {preset && <p className="result-preset-note">提交 JSON 的 SHA-256 <code title={summary.submission_sha256}>{summary.submission_sha256?.slice(0, 12)}…</code></p>}
      {(!preset || planner.error) && <div className="result-validation">
        {!preset && <WorkspaceAction type="button" disabled={validating || valid || run.validation_state === "issues"} onClick={planner.validate}>
          {validating ? "正在独立校验" : valid || run.validation_state === "issues" ? "校验已完成" : "运行独立校验"}
        </WorkspaceAction>}
        {!summary.forecast_source && <p className="form-hint">独立校验完成后可下载逐任务报告。</p>}
        {notes.norad_policy === "five_digit_only" && <p className="form-hint">本次只排了编号为 5 位数的目标（{notes.eligible_targets} 个）。</p>}
        {!preset && run.validation_error && <p role="alert">{run.validation_error}</p>}
        {planner.error && <p role="alert">{planner.error}</p>}
      </div>}
    </div>
  );
}
