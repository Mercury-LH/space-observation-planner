import { useEffect, useMemo, useState } from "react";
import { CaretLeftIcon, CaretRightIcon, CheckIcon, XIcon } from "@phosphor-icons/react";
import ObservationClock from "./ObservationClock";
import { WorkspaceAction } from "./WorkspaceAction";
import { WorkspaceDownloadIcon, animateWorkspaceDownload } from "./WorkspaceDownloadIcon";
import { api } from "./plannerApi";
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

function TaskDetails({ tasks, files, stationIds }) {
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
        </div>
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
        <tbody key={`${page}-${filtered.length}`} data-turn={direction}>
          {rows.map((task) => (
            <tr key={task.task_id}>
              <td>
                <span className="result-table__name">{task.target_name || task.target_id}</span>
                {task.target_name && <small className="result-table__id" aria-label={`目标编号 ${task.target_id}`}>{task.target_id}{task.priority ? ` · ${task.priority}` : ""}</small>}
              </td>
              <td>{stationNumber(task.station_id)}</td>
              <td>
                <small>{task.observation_start_utc.slice(5, 10)} → {task.observation_end_utc.slice(5, 10)}</small>
                <span className="result-table__times">
                  <time dateTime={task.observation_start_utc}>{timeOfDay(task.observation_start_utc)}</time>
                  <span className="result-table__dash">–</span>
                  <time dateTime={task.observation_end_utc}>{timeOfDay(task.observation_end_utc)}</time>
                </span>
              </td>
              <td>{durationLabel(task.duration_seconds)}
                <small>{task.validation_status ? statusLabel[task.validation_status] : "未校验"}</small>
                {task.validation_reasons?.length > 0 && <small>{task.validation_reasons.join("；")}</small>}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      {filtered.length === 0 && <p className="form-hint">没有符合条件的任务。</p>}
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
  const v3 = summary.v3;
  const metrics = summary.metrics ?? {};
  if (!v3) return (
    <section className="result-metrics" aria-label="内部指标">
      <dl className="result-metrics__grid">
        <div><dt>覆盖目标</dt><dd>{fmt(metrics.covered, 0)}</dd></div>
        <div><dt>观测任务</dt><dd>{fmt(metrics.tasks, 0)}</dd></div>
        <div><dt>内部得分</dt><dd>{fmt(metrics.score)}</dd></div>
      </dl>
      <p className="form-hint">完成独立校验后，这里显示按主办方规范 v3.0 复算的得分与错误数。</p>
    </section>
  );
  const base = v3.final_score;
  const drop = (value) => (base ? ` · ${fmt((value / base - 1) * 100, 2)}%` : "");
  const five = v3.five_digit_only;
  return (
    <section className="result-metrics" aria-label="按规范 v3.0 复算">
      <dl className="result-metrics__grid">
        <div className="result-metrics__lead"><dt>最终得分</dt><dd>{fmt(v3.final_score)}</dd></div>
        <div><dt>综合指标</dt><dd>{fmt(v3.combined, 4)}</dd></div>
        <div><dt>覆盖目标</dt><dd>{fmt(v3.covered, 0)}<small> / {fmt(v3.n_targets, 0)}</small></dd></div>
        <div><dt>观测记录</dt><dd>{fmt(v3.tasks, 0)}</dd></div>
        <div><dt>硬错误 · 软错误</dt><dd>{v3.hard_errors} · {v3.soft_errors}</dd></div>
        <div><dt>错误率系数</dt><dd>{fmt(v3.penalty_factor, 4)}</dd></div>
      </dl>
      <p className="form-hint">综合指标 = 0.5 × 覆盖率 + 0.5 × 得分 ÷ 参考分。</p>
      {v3.shrink?.length > 1 && <div className="result-metrics__list">
        <h4>如果主办方的预报窗口比我们算的短</h4>
        <ul>{v3.shrink.filter((row) => row.shrink_s > 0).map((row) => (
          <li key={row.shrink_s}>每端短 {row.shrink_s} 秒：{fmt(row.final_score)} 分{drop(row.final_score)} · 硬错误 {row.hard} · 软错误 {row.soft}</li>
        ))}</ul>
      </div>}
      {five?.records_affected > 0 && <div className="result-metrics__list">
        <h4>如果主办方只认 5 位编号</h4>
        <p>有 {five.records_affected} 条记录的编号不是 5 位，会判硬错误：{fmt(five.final_score)} 分{drop(five.final_score)}，覆盖 {fmt(five.covered, 0)}。规范写的是"5 位数字"，以唯一一次官方评测为准。</p>
      </div>}
    </section>
  );
}

function PlanStats({ stats }) {
  if (!stats) return null;
  const maxHours = Math.max(1, ...stats.stations.map((row) => row.hours));
  return (
    <section className="plan-stats" aria-label="计划统计">
      <div>
        <h4>各优先级目标的观测次数</h4>
        <table className="plan-stats__table">
          <thead><tr><th scope="col">优先级</th><th scope="col">目标</th><th scope="col">观测次数分布</th></tr></thead>
          <tbody>{stats.by_priority.map((row) => (
            <tr key={row.priority}>
              <td>{row.label}</td><td>{row.targets}</td>
              <td>{Object.entries(row.observations).sort((a, b) => Number(b[0]) - Number(a[0]))
                .map(([times, count]) => `${times} 次 ${count}`).join(" · ")}</td>
            </tr>
          ))}</tbody>
        </table>
      </div>
      <div>
        <h4>各站任务与观测时长</h4>
        <ul className="plan-stats__bars">{stats.stations.map((row) => (
          <li key={row.station}>
            <span>站点 {stationNumber(row.station)}</span>
            <i style={{ "--share": row.hours / maxHours }} aria-hidden="true" />
            <span>{row.tasks} 项 · {fmt(row.hours)} 小时</span>
          </li>
        ))}</ul>
      </div>
    </section>
  );
}

export default function Results({ planner, onRun, source = "preset", onSource = () => {} }) {
  const [result, setResult] = useState(null);
  const [failed, setFailed] = useState("");
  const [retry, setRetry] = useState(0);
  const [day, setDay] = useState("");
  const [pair, setPair] = useState(0);
  const [presets, setPresets] = useState(null);
  const { run, history } = planner;
  useEffect(() => {
    const controller = new AbortController();
    api("/presets", { signal: controller.signal }).then(
      ({ presets: list }) => { if (!controller.signal.aborted) setPresets(list); },
      () => { if (!controller.signal.aborted) setPresets([]); },
    );
    return () => controller.abort();
  }, []);
  const preset = source.startsWith("preset") ? (presets ?? []).find((item) => `preset:${item.id}` === source)
    ?? (source === "preset" ? presets?.[0] : null) : null;
  const showPreset = Boolean(preset) || (source.startsWith("preset") && presets === null);
  useEffect(() => {
    setResult(null);
    setFailed("");
    const path = preset ? `/presets/${preset.id}/result` : !showPreset && run?.revision ? `/runs/${run.id}/result` : null;
    if (!path) return;
    const controller = new AbortController();
    api(path, { signal: controller.signal }).then(
      (data) => { if (!controller.signal.aborted) { setResult(data); setDay(data.startUtc.slice(0, 10)); setPair(0); } },
      error => { if (!controller.signal.aborted) setFailed(error.message); },
    );
    return () => controller.abort();
  }, [preset?.id, showPreset, run?.id, run?.revision, retry]);

  const selected = preset ? `preset:${preset.id}` : run?.id ?? "";
  const historyControl = <div className="result-filters"><label>查看哪一份结果
    <select aria-label="选择结果" value={selected} onChange={event => {
      const value = event.target.value;
      if (value.startsWith("preset:")) { onSource(value); return; }
      onSource("run");
      planner.select(history.find(item => item.id === value));
    }}>
      {(presets ?? []).map(item => <option key={item.id} value={`preset:${item.id}`}>{item.title}（预置）</option>)}
      {!run && !presets?.length && <option value="">尚无运行记录</option>}
      {history.map(item => <option key={item.id} value={item.id}>
        {item.request.algo} · {tierLabel[item.request.tier] ?? ""} · {item.request.days} 天 {item.request.stations.length} 站 · {new Date(item.created * 1000).toLocaleString()} · {item.state === "ready" ? "已完成" : item.stage}
      </option>)}
    </select>
  </label><WorkspaceAction type="button" onClick={onRun}>前往运行</WorkspaceAction></div>;
  if (failed) return <>{historyControl}<p role="alert">{failed}</p><WorkspaceAction type="button" onClick={() => setRetry(value => value + 1)}>重新读取</WorkspaceAction></>;
  if (!showPreset && !run?.revision) return <>{historyControl}<p role="status">{run ? run.error || run.stage : "尚无观测计划。保存配置后即可开始规划。"}</p>{planner.error && <p role="alert">{planner.error}</p>}</>;
  if (!result) return <>{historyControl}<p role="status">正在读取观测计划…</p></>;
  const { summary, tasks, stationIds, outages, startUtc } = result;
  const visibleStations = stationIds.slice(pair * 2, pair * 2 + 2);
  const dayStart = Date.parse(`${day}T00:00:00Z`);
  const visibleTasks = tasks.filter(task => Date.parse(task.observation_start_utc) < dayStart + 86400000
    && Date.parse(task.observation_end_utc) > dayStart);
  const counts = new Map();
  for (const task of visibleTasks) counts.set(task.station_id, (counts.get(task.station_id) || 0) + 1);
  const valid = preset ? Boolean(summary.validation?.legal && summary.v3?.clean) : run.validation_state === "passed";
  const validating = !preset && ["queued", "running"].includes(run.validation_state);
  const ValidationIcon = valid ? CheckIcon : XIcon;
  const notes = summary.notes ?? {};
  return (
    <div className="plan-results">
      {historyControl}
      <div className="results-edition">
        <strong>{preset ? result.preset?.title ?? preset.title : `本次结果 · ${run.id.slice(0, 8)}`}</strong>
        <time dateTime={startUtc}>{startUtc.slice(0, 10).replaceAll("-", ".")} 起 {summary.request.days} 天 {summary.request.stations.length} 站 UTC</time>
        <span>{summary.algo.replace(/（推荐）$/, "")}{tierLabel[notes.tier] ? ` · ${tierLabel[notes.tier]}` : ""}{notes.edge_margin_s != null ? ` · 余量 ${notes.edge_margin_s} 秒` : ""}</span>
      </div>
      {preset && <p className="form-hint result-preset-note">{result.preset?.description}。提交文件与仓库里的 <code>{result.preset?.source}</code> 逐字节相同（SHA-256 {result.preset?.submission_sha256?.slice(0, 12)}…）。</p>}
      <ScoreSummary summary={summary} />
      <div className="result-filters">
        <label>时序日期 <select aria-label="时序日期" value={day} onChange={event => setDay(event.target.value)}>
          {Array.from({ length: summary.request.days }, (_, index) => new Date(Date.parse(startUtc) + index * 86400000).toISOString().slice(0, 10))
            .map(date => <option key={date}>{date}</option>)}
        </select></label>
        <label>观测站 <select aria-label="时序站点" value={pair} onChange={event => setPair(Number(event.target.value))}>
          {Array.from({ length: Math.ceil(stationIds.length / 2) }, (_, index) => <option key={index} value={index}>
            {stationIds.slice(index * 2, index * 2 + 2).map(id => `站点 ${stationNumber(id)}`).join(" / ")}
          </option>)}
        </select></label>
      </div>
      <section className="result-figure" aria-labelledby="result-figure-title">
        <div className="result-figure__clock">
          <ObservationClock tasks={tasks} startUtc={`${day}T00:00:00Z`} stationIds={visibleStations} outages={outages} />
        </div>
        <div className="result-caption">
          <h3 id="result-figure-title">当日观测时序</h3>
          <dl className="result-legend">
            {visibleStations.map((id) => (
              <div key={id}>
                <dt><i className="result-legend__swatch" aria-hidden="true" />站点 {stationNumber(id)}</dt>
                <dd>{counts.get(id) ?? 0}<small> 项</small></dd>
              </div>
            ))}
          </dl>
          {outages.map((outage) => (
            <p className="result-outage" key={outage.stationId + outage.startUtc}>
              <i aria-hidden="true" /><span>站点 {stationNumber(outage.stationId)} 停机</span>
              <span>{timeOfDay(outage.startUtc).slice(0, 5)}–{timeOfDay(outage.endUtc).slice(0, 5)} UTC</span>
            </p>
          ))}
          <div className="result-verdict">
            <p>覆盖 <strong>{summary.v3?.covered ?? summary.metrics.covered}</strong> 个目标</p>
            <span data-valid={valid}><ValidationIcon aria-hidden="true" />{valid ? "本地独立校验通过" : validating ? "独立校验进行中" : (preset || run.validation_state === "issues") ? "校验发现问题" : "尚未通过独立校验"}</span>
          </div>
        </div>
      </section>
      <PlanStats stats={summary.stats} />
      <div className="result-validation">
        {!preset && <WorkspaceAction type="button" disabled={validating || valid || run.validation_state === "issues"} onClick={planner.validate}>
          {validating ? "正在独立校验" : valid || run.validation_state === "issues" ? "校验已完成" : "运行独立校验"}
        </WorkspaceAction>}
        {result.files.validation && <WorkspaceAction as="a" href={result.files.validation} download onClick={animateWorkspaceDownload}>
          <WorkspaceDownloadIcon />逐任务校验报告
        </WorkspaceAction>}
        {!summary.forecast_source && <p className="form-hint">计划已生成，独立校验尚未完成。</p>}
        {notes.norad_policy === "five_digit_only" && <p className="form-hint">本次只排了编号为 5 位数的目标（{notes.eligible_targets} 个）。</p>}
        {!preset && run.validation_error && <p role="alert">{run.validation_error}</p>}
        {planner.error && <p role="alert">{planner.error}</p>}
      </div>
      <TaskDetails key={preset?.id ?? run.id} tasks={tasks} files={result.files} stationIds={stationIds} />
    </div>
  );
}
