import { useEffect, useId, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import "./ConfigurationPanel.css";
import { WorkspaceAction } from "./WorkspaceAction";
import { WorkspaceDownloadIcon, animateWorkspaceDownload } from "./WorkspaceDownloadIcon";
import { OrbitScene } from "./OrbitScene";
import { useSound } from "./useSound";
import { ElevationMenu } from "./ElevationMenu";
import Results from "./ResultsPanel";
import { algorithmName, usePlanner, useAlgorithms } from "./plannerApi";
import { ALGORITHMS } from "./algorithms/content";
import { GitHubGuideButton } from "./GitHubGuideButton";
import { MotionReveal } from "./InterfaceMotion";
import { EnvironmentFactors } from "./EnvironmentFactors";
import { AlgorithmGuide } from "./AlgorithmGuide";
import { WorkspaceDrawer } from "./WorkspaceDrawer";
import { AuxiliaryDialog } from "./AuxiliaryDialog";
import { HelpGuide, TemplateMenu } from "./VisitorGuide";
import { captureWorkspacePill } from "./RunLaunchBadge";
import PlanningWindow from "./PlanningWindow";
import WindowEditor from "./WindowEditor";
import { remainingDays } from "./planCalendar";
import { stationIds } from "./stations";
import { AlgorithmMark } from "./AlgorithmMark";
import RunStationTable from "./RunStationTable";
import { AlgorithmShowcaseButton } from "./algorithms";
import "./RunPanel.css";
import {
  ArrowsClockwiseIcon, MapPinIcon, CaretDownIcon, FadersHorizontalIcon, TreeStructureIcon, GaugeIcon, TimerIcon, HashIcon, CloudMoonIcon,
  ArrowRightIcon,
  UploadSimpleIcon,
  QuestionIcon,
  FileTextIcon,
  CheckIcon,
  PlayIcon,
  SlidersHorizontalIcon,
  FileArrowDownIcon,
} from "@phosphor-icons/react";

const planningWorkbenchUrl = "#run-status";

const defaultAlgorithm = "H";
// 环境因素（加分项）：总开关 + 四个开关，字段名与 API 的 environment 对象一致（见 docs/算法接入模板.md）
export const defaultEnvironment = {
  enabled: false, weather_replay: false, weather_aware: false, moon: false, moon_sep_deg: 30,
  brightness: false, limiting_mag: 15,
};
// 档位控制符合条件的规划任务所用的弹射链时间预算。
export const tiers = {
  fast: { label: "快速" },
  recommended: { label: "推荐" },
  ten: { label: "十分钟" },
};
const edgeMargins = [5, 3, 0];
export const defaultConfiguration = {
  date: "2026-07-31",
  days: "7",
  stations: ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10"],
  algo: defaultAlgorithm,
  tier: "recommended",
  edgeMargin: 5,
  noradPolicy: "accept_all",
  environment: defaultEnvironment,
};
const overLimit = (configuration, limit) => limit != null
  && Number(configuration.days) * configuration.stations.length > limit;

const demoConfiguration = {
  ...defaultConfiguration,
  days: "1",
  stations: ["1", "2"],
  tier: "fast",
  environment: {
    ...defaultEnvironment,
    enabled: true, weather_replay: true, weather_aware: true, moon: true, brightness: true,
  },
};
const demoDescription = "7 月 31 日，站点 01 和 02，价格协调快速档，四项环境因素";

function LimitHelp({ limit, children }) {
  const trigger = useRef(null);
  const [open, setOpen] = useState(false);
  return (
    <div className="limit-help">
      <div className="limit-help__line">
        <p aria-live="polite">{children}</p>
        <button ref={trigger} type="button" className="limit-help__button" aria-label="在线计算上限说明"
          aria-haspopup="dialog" aria-expanded={open} onClick={() => setOpen(true)}>
          <QuestionIcon size={20} aria-hidden="true" />
        </button>
      </div>
      {open && createPortal(
        <AuxiliaryDialog title="在线计算上限" onClose={() => setOpen(false)} returnFocusRef={trigger}>
          <div className="limit-guide">
            <div className="limit-guide__summary"><strong>{limit}</strong> 站天<span>站点数 × 规划天数</span></div>
            {limit === 2 && <div className="limit-guide__cases">
              <span><MapPinIcon /><MapPinIcon />2 站 × 1 天</span>
              <span>或</span><span><MapPinIcon />1 站 × 2 天</span>
            </div>}
            <p>计算可见窗口时，站点越多、时间越长，占用的内存就越大。超过在线上限时，可以缩短规划时长、减少站点或在本机运行。</p>
            {limit >= 2 && <p>演示配置使用{demoDescription}。</p>}
            <GitHubGuideButton />
          </div>
        </AuxiliaryDialog>, document.body)}
    </div>
  );
}

const entries = [
  { id: "run", title: "运行观测规划", icon: PlayIcon },
  { id: "configure", title: "配置与调整", icon: SlidersHorizontalIcon },
  { id: "results", title: "查看与导出", icon: FileArrowDownIcon },
];
function downloadText(name, text, type = "text/plain;charset=utf-8") {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
function ConfigurePlan({ audio, configuration, saved, onSave, onRun, algorithms, limit }) {
  const [date, setDate] = useState(configuration.date);
  const [days, setDays] = useState(configuration.days);
  const [stations, setStations] = useState(configuration.stations);
  const savedAlgorithm = configuration.algo ?? defaultAlgorithm;
  const [algo, setAlgo] = useState(savedAlgorithm);
  const [tier, setTier] = useState(configuration.tier ?? "recommended");
  const [edgeMargin, setEdgeMargin] = useState(configuration.edgeMargin ?? 5);
  const [noradPolicy, setNoradPolicy] = useState(configuration.noradPolicy ?? "accept_all");
  const [environment, setEnvironment] = useState(configuration.environment ?? defaultEnvironment);
  const [advanced, setAdvanced] = useState(false);
  const advancedId = useId();
  const tooLarge = overLimit({ days, stations }, limit);
  const allSelected = stations.length === stationIds.length;
  function loadDemo() {
    setDate(demoConfiguration.date);
    setDays(demoConfiguration.days);
    setStations(demoConfiguration.stations);
    setAlgo(demoConfiguration.algo);
    setTier(demoConfiguration.tier);
    setEdgeMargin(demoConfiguration.edgeMargin);
    setNoradPolicy(demoConfiguration.noradPolicy);
    setEnvironment(demoConfiguration.environment);
  }
  const validRange = Number(days) > 0 && Number(days) <= remainingDays(date);
  const ready = saved && date === configuration.date && Number(days) === Number(configuration.days)
    && algo === savedAlgorithm && tier === configuration.tier && edgeMargin === configuration.edgeMargin
    && noradPolicy === configuration.noradPolicy
    && JSON.stringify(environment) === JSON.stringify(configuration.environment ?? defaultEnvironment) && stations.length === configuration.stations.length
    && stations.every((station) => configuration.stations.includes(station));
  const saveInteraction = useRef(null);
  const savedNotice = useRef(null);
  const nextAction = useRef(null);
  useLayoutEffect(() => {
    if (!ready || !saveInteraction.current) return;
    savedNotice.current.dataset.justSaved = "";
    if (saveInteraction.current.moveFocus) nextAction.current.focus({ preventScroll: true });
    nextAction.current.scrollIntoView({
      block: "nearest",
      inline: "nearest",
      behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth",
    });
    saveInteraction.current = null;
  }, [ready]);
  const config = {
    start_utc: `${date}T00:00:00Z`,
    days: Number(days),
    stations: stations.map(Number),
    algo,
    tier,
    edge_margin_s: edgeMargin,
    norad_policy: noradPolicy,
    ...(environment.enabled ? { environment } : {}),
    status: "configuration_only",
  };
  return (
    <form
      className="plan-config"
      onSubmit={(e) => {
        e.preventDefault();
        if (!validRange || !stations.length || ready) return;
        saveInteraction.current = { moveFocus: document.activeElement === e.nativeEvent.submitter };
        onSave({ date, days, stations, algo, tier, edgeMargin, noradPolicy, environment });
      }}
    >
      <fieldset>
        <legend><span className="plan-config__section-title">观测时间 <small>UTC</small></span></legend>
        <WindowEditor days={days} startDate={date} onDateChange={setDate} onDaysChange={setDays} />
      </fieldset>
      <fieldset>
        <legend>
          <span className="plan-config__section-title">
            参与站点 <small aria-live="polite">已选 {stations.length} / {stationIds.length}</small>
            <button type="button" className="inline-control" onClick={() => setStations(allSelected ? [] : stationIds)}>
              {allSelected ? "清空选择" : "全选站点"}
            </button>
          </span>
        </legend>
        <div className="plan-config__stations">
          {stationIds.map(id => (
            <label key={id}>
              <input type="checkbox" checked={stations.includes(id)} aria-label={`站点 ${id.padStart(2, "0")}`}
                onChange={event => {
                  const checked = event.target.checked;
                  setStations(previous => stationIds.filter(key => key === id ? checked : previous.includes(key)));
                }} />
              <span><span className="site-prefix">站点 </span>{id.padStart(2, "0")}</span>
            </label>
          ))}
        </div>
      </fieldset>
      <fieldset>
        <legend>
          <span className="plan-config__section-title">
            规划算法
            <span className="plan-config__references">
              <AlgorithmShowcaseButton initial={algo} audio={audio} />
              <AlgorithmGuide />
            </span>
          </span>
        </legend>
        <div className="plan-config__algorithms">
          {algorithms.map(({ id, name, description }) => (
            <label key={id} title={description || undefined}>
              <AlgorithmMark algorithm={id} />
              <input type="radio" name="planning-algorithm" value={id}
                checked={algo === id} onChange={() => setAlgo(id)} />
              <span>{ALGORITHMS[id]?.name === name
                ? <>{ALGORITHMS[id].title}<small>{ALGORITHMS[id].role}</small></>
                : name}</span>
            </label>
          ))}
        </div>
      </fieldset>
      <EnvironmentFactors value={environment} onChange={setEnvironment}
        supportsWeatherAware={algorithms.find(item => item.id === algo)?.supports?.weather_aware ?? (algo === "H")} />
      <section className="plan-advanced">
        <button type="button" className="advanced-toggle" aria-expanded={advanced}
          aria-controls={advancedId} onClick={() => setAdvanced(value => !value)}>
          <span className="plan-config__section-title"><FadersHorizontalIcon aria-hidden="true" />计算参数</span>
          <span className="advanced-summary">{tiers[tier].label}档 · {edgeMargin ? `余量 ${edgeMargin} 秒` : "无余量"} · {noradPolicy === "accept_all" ? "全部编号" : "五位编号"}</span>
          <CaretDownIcon aria-hidden="true" />
        </button>
        <MotionReveal open={advanced} id={advancedId} revealOnOpen>
          <div className="advanced-fields">
            <fieldset>
              <legend>计算档位</legend>
              <div className="settings-segment">
                {Object.entries(tiers).map(([id, item]) => (
                  <label key={id}><input type="radio" name="planning-tier" value={id}
                    checked={tier === id} onChange={() => setTier(id)} /><span>{item.label}</span></label>
                ))}
              </div>
            </fieldset>
            <fieldset>
              <legend>边界余量</legend>
              <div className="settings-segment">
                {edgeMargins.map(value => (
                  <label key={value}><input type="radio" name="planning-edge" value={value}
                    checked={edgeMargin === value} onChange={() => setEdgeMargin(value)} />
                    <span>{value ? `两端各留 ${value} 秒` : "不留余量"}</span>
                  </label>
                ))}
              </div>
            </fieldset>
            <div aria-hidden="true" className="margin-preview" style={{"--edge": edgeMargin * 3 + "%"}}>
              <i /><span>可排程时段</span><i />
            </div>
            <label className="plan-config__check">
              <input type="checkbox" checked={noradPolicy === "five_digit_only"}
                onChange={(event) => setNoradPolicy(event.target.checked ? "five_digit_only" : "accept_all")} />
              仅限五位编号
            </label>
          </div>
        </MotionReveal>
      </section>
      <div className="plan-config__footer" data-over={tooLarge}>
        {ready ? (
          <div className="notice motion-content" role="status" ref={savedNotice}>
            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" aria-hidden="true">
              <path className="plan-config__saved-check" d="m3 12 6 6L21 6" pathLength="1" stroke="currentColor" strokeWidth="2"
                strokeLinecap="round" strokeLinejoin="round" />
            </svg>
            <div>
              <strong>配置已保存</strong>
              <p>{days} 天，{stations.length} 个站点，{ALGORITHMS[algo]?.title ?? algorithmName(algorithms, algo)}{tooLarge ? "，超过在线上限" : ""}</p>
            </div>
          </div>
        ) : (!stations.length || !validRange) ? (
          <p className="form-hint">{!stations.length ? "请至少选择一个参与站点。" : "请选择 2026-07-31 至 2026-08-06 范围内的日期与天数。"}</p>
        ) : limit != null ? (
          <LimitHelp limit={limit}>
            {stations.length} 站 × {days} 天 = {stations.length * Number(days)} 站天，{tooLarge ? "超过" : ""}在线上限 {limit} 站天
          </LimitHelp>
        ) : null}
        <div className="form-actions">
          {ready ? (
            <>
              <WorkspaceAction className="primary" type="button" onClick={onRun} ref={nextAction}>
                前往运行 <ArrowRightIcon size={20} aria-hidden="true" />
              </WorkspaceAction>
              <WorkspaceAction
                className="secondary"
                type="button"
                onClick={(event) => {
                  animateWorkspaceDownload(event);
                  downloadText("observation-config.json", JSON.stringify(config, null, 2), "application/json");
                }}
              >
                下载配置 <WorkspaceDownloadIcon />
              </WorkspaceAction>
            </>
          ) : (
            <>
              {!overLimit(demoConfiguration, limit) &&
                <WorkspaceAction className="secondary" type="button" onClick={loadDemo} title={demoDescription}>载入演示配置</WorkspaceAction>}
              <WorkspaceAction className="primary" disabled={!stations.length || !validRange} type="submit">
                保存规划配置 <CheckIcon size={20} aria-hidden="true" />
              </WorkspaceAction>
            </>
          )}
        </div>
      </div>
    </form>
  );
}
function RunPlan({ configuration, saved, onConfigure, onDemo, planner, onResults, onPreset, algorithms }) {
  const algo = configuration.algo ?? defaultAlgorithm;
  const limit = planner.limits?.max_station_days;
  const tooLarge = overLimit(configuration, limit);
  const env = configuration.environment;
  const activeFactors = env?.enabled ? [
    env.weather_replay && "天气数据", env.weather_aware && "天气感知规划",
    env.moon && `月距 ≥ ${env.moon_sep_deg}°`, env.brightness && `极限星等 ${env.limiting_mag}`,
  ].filter(Boolean) : [];
  const review = useRef(null);
  const pickedDemo = useRef(false);
  useLayoutEffect(() => {
    if (!tooLarge && pickedDemo.current) {
      review.current.focus();
      pickedDemo.current = false;
    }
  }, [tooLarge]);
  return (
    <div className="plan-run">
      <section className="run-sheet" aria-labelledby="run-config-heading">
        <header className="run-sheet__head">
          <h3 id="run-config-heading" tabIndex={-1} ref={review}>{saved ? "已保存的规划配置" : "当前默认配置"}</h3>
          <button type="button" className="inline-control" onClick={onConfigure}>
            <SlidersHorizontalIcon aria-hidden="true" />修改参数
          </button>
        </header>
        <PlanningWindow days={configuration.days} startDate={configuration.date} />
      </section>
      <div className="run-columns">
        <RunStationTable key={configuration.stations.join()} stations={configuration.stations} />
        <section className="run-algorithm">
          <h4>规划参数</h4>
          <dl>
            <dt><TreeStructureIcon />规划算法</dt>
            <dd title={algorithmName(algorithms, algo)}>{ALGORITHMS[algo]?.title ?? algorithmName(algorithms, algo)}</dd>
            <dt><GaugeIcon />计算档位</dt><dd>{tiers[configuration.tier]?.label ?? "推荐"}档</dd>
            <dt><TimerIcon />边界余量</dt><dd>{configuration.edgeMargin ? `两端各 ${configuration.edgeMargin} 秒` : "不留余量"}</dd>
            <dt><HashIcon />目标编号</dt><dd>{configuration.noradPolicy === "five_digit_only" ? "仅五位" : "全部"}</dd>
            <dt><CloudMoonIcon />环境因素</dt><dd>{activeFactors.length ? `已启用 ${activeFactors.length} 项` : "未启用"}</dd>
          </dl>
          {activeFactors.length > 0 && <p className="run-factors">{activeFactors.join("、")}</p>}
        </section>
      </div>
      <div id="run-status" className="run-console">
      <div key={planner.run?.state}  className="run-status motion-content" data-state={planner.run?.state} aria-live="polite">
        {planner.run && <>
          <strong><i aria-hidden="true" />{planner.run.stage}
            {planner.running && Number.isFinite(planner.run.progress) && <span>{Math.round(planner.run.progress * 100)}%</span>}
          </strong>
          <p>{algorithmName(algorithms, planner.run.request.algo)} · {planner.run.request.date} 起 {planner.run.request.days} 天 · {planner.run.request.stations.length} 站</p>
          {["queued", "running"].includes(planner.run.state) && <progress max="1" value={planner.run.progress} aria-label="本次规划阶段" />}
          {planner.run.state === "running" && planner.run.stage.includes("可见窗口") &&
            <p className="form-hint">首次计算这一配置的可见窗口可能需要数分钟。</p>}
          {planner.run.worker_online === false && planner.running && <p>计算服务暂时离线，任务记录已保留。</p>}
          {planner.run.state === "failed" && <p role="alert">{planner.run.error}。可点击开始新规划重试。</p>}
          {planner.run.state === "ready" && <WorkspaceAction type="button" className="secondary" onClick={onResults}>
            查看本次结果 <ArrowRightIcon size={20} aria-hidden="true" />
          </WorkspaceAction>}
        </>}
        {planner.error && <p role="alert">{planner.error}</p>}
      </div>
        <div className="run-decisions">
          <div className="run-load" data-over={tooLarge}>
            <strong>{configuration.stations.length} 站 × {configuration.days} 天</strong>
            <span>{configuration.stations.length * Number(configuration.days)} 站天</span>
            {limit != null && <LimitHelp limit={limit}>{tooLarge ? `超过在线上限 ${limit} 站天，可载入演示配置` : `在线上限 ${limit} 站天`}</LimitHelp>}
          </div>
          <div className="form-actions">
            {tooLarge &&
              <WorkspaceAction type="button" className="secondary" onClick={onPreset}>查看正式结果</WorkspaceAction>}
            {tooLarge && !overLimit(demoConfiguration, limit) ?
              <WorkspaceAction type="button" className="primary" title={demoDescription} onClick={() => {
                pickedDemo.current = true;
                onDemo();
              }}><ArrowsClockwiseIcon aria-hidden="true" />载入演示配置</WorkspaceAction> :
              <WorkspaceAction className="primary" type="button" data-cue="run"
                disabled={planner.submitting || planner.running || tooLarge} onClick={() => planner.submit(configuration)}>
                <PlayIcon weight="fill" aria-hidden="true" />
                {planner.submitting ? "正在提交" : planner.running ? "计算进行中" : planner.run ? "开始新规划" : "开始规划"}
              </WorkspaceAction>}
          </div>
        </div>
      </div>
    </div>
  );
}
function UploadPanel() {
  const [files, setFiles] = useState([]),
    [preview, setPreview] = useState(""),
    [error, setError] = useState("");
  const readId = useRef(0);
  async function readFiles(event) {
    const id = ++readId.current,
      selected = [...event.target.files];
    setError("");
    setPreview("");
    setFiles(selected);
    if (!selected.length) return;
    if (selected.some((f) => f.size > 10 * 1024 * 1024)) {
      setError("请选择单个不超过 10 MB 的文本文件。");
      return;
    }
    try {
      const text = await selected[0].text();
      if (readId.current === id) setPreview(text.slice(0, 3500));
    } catch {
      if (readId.current === id) setError("文件读取失败，请重新选择。");
    }
  }
  return (
    <>
      <label className="upload-zone">
        <UploadSimpleIcon size={30} weight="light" />
        <strong>选择本地数据文件</strong>
        <span>TXT、TLE、CSV 或 JSON · 每个文件最多 10 MB</span>
        <input
          aria-label="选择本地数据文件"
          type="file"
          accept=".txt,.tle,.csv,.json"
          multiple
          onChange={readFiles}
        />
      </label>
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
      {files.length > 0 && (
        <ul className="file-list">
          {files.map((file, i) => (
            <li key={`${file.name}-${i}`}>
              <FileTextIcon size={19} />
              <span>{file.name}</span>
              <small>{Math.max(1, Math.round(file.size / 1024))} KB</small>
            </li>
          ))}
        </ul>
      )}
      {preview && (
        <>
          <p className="preview-label">{files[0].name} · 内容预览</p>
          <pre className="file-preview">{preview}</pre>
        </>
      )}
      <p className="form-hint">
        文件仅在当前浏览器中读取和预览，不会上传到服务器，也不会自动进入规划计算。
      </p>
    </>
  );
}
function DataNavButton({ label, direction, ...buttonProps }) {
  return (
    <button type="button" className="nav-button" data-direction={direction} {...buttonProps}>
      <svg className="nav-button__icon" width="18" height="18" viewBox="0 0 18 18"
        fill="none" stroke="currentColor" strokeWidth="1.25" strokeLinecap="round"
        strokeLinejoin="round" aria-hidden="true" focusable="false">
        <path d="M2.25 11.5v4h13.5v-4" />
        <path className="nav-button__arrow" d={direction === "down"
          ? "M9 2v8.5 M5.5 7 9 10.5 12.5 7"
          : "M9 12V4 M5.5 7.5 9 4 12.5 7.5"} />
      </svg>
      <span>{label}</span>
    </button>
  );
}

export function App() {
  const planner = usePlanner();
  const algorithmState = useAlgorithms();
  const [downloadOpen, setDownloadOpen] = useState(false);
  const [panel, setPanel] = useState(null);
  const [configuration, setConfiguration] = useState(defaultConfiguration);
  const [demoDraft, setDemoDraft] = useState(false);
  const [saved, setSaved] = useState(false);
  // 「查看与导出」看哪一份：默认预置的正式结果；从运行页点「查看本次结果」或在下拉框里选运行记录后看运行结果
  const [resultsSource, setResultsSource] = useState("preset");
  const audio = useSound();
  const downloadRef = useRef(null);
  const downloadTrigger = useRef(null);
  const workspaceTrigger = useRef(null);
  const runOrigin = useRef(null);
  const PanelContainer = entries.some((entry) => entry.id === panel) ? WorkspaceDrawer : AuxiliaryDialog;
  function downloadTemplate(name, contents) {
    downloadText(name, contents);
    downloadTrigger.current?.focus({ preventScroll: true });
    setDownloadOpen(false);
  }
  function openPanel(id, trigger, prefill = false) {
    setDemoDraft(prefill);
    if (trigger) {
      workspaceTrigger.current = trigger;
      runOrigin.current = captureWorkspacePill(trigger);
    }
    setDownloadOpen(false);
    setPanel(id);
  }
  useEffect(() => {
    if (!downloadOpen) return;
    const closeOutside = (event) => {
      if (!downloadRef.current?.contains(event.target)) setDownloadOpen(false);
    };
    const onEscape = (event) => {
      if (event.key === "Escape") {
        setDownloadOpen(false);
        downloadTrigger.current?.focus();
      }
    };
    document.addEventListener("pointerdown", closeOutside);
    document.addEventListener("focusin", closeOutside);
    document.addEventListener("keydown", onEscape);
    return () => {
      document.removeEventListener("pointerdown", closeOutside);
      document.removeEventListener("focusin", closeOutside);
      document.removeEventListener("keydown", onEscape);
    };
  }, [downloadOpen]);
  const titles = {
    run: "运行观测规划",
    configure: "配置与调整",
    results: "查看与导出",
    upload: "上传数据",
    help: "使用帮助",
  };
  function saveConfiguration(value) {
    setDemoDraft(false);
    setConfiguration(value);
    setSaved(true);
  }
  function renderWorkspacePage(page) {
    if (page === "run") return (
      <RunPlan
        algorithms={algorithmState.list}
        configuration={configuration}
        saved={saved}
        planner={planner}
        onResults={() => { setResultsSource("run"); openPanel("results"); }}
        onPreset={() => { setResultsSource("preset"); openPanel("results"); }}
        onConfigure={() => openPanel("configure")}
        onDemo={() => saveConfiguration(demoConfiguration)}
      />
    );
    if (page === "configure") return (
      <ConfigurePlan
        audio={audio}
        algorithms={algorithmState.list}
        configuration={demoDraft ? demoConfiguration : configuration}
        saved={saved && !demoDraft}
        limit={planner.limits?.max_station_days}
        onSave={saveConfiguration}
        onRun={() => openPanel("run")}
      />
    );
    return <Results algorithms={algorithmState.list} planner={planner} onRun={() => openPanel("run")}
      source={resultsSource} onSource={setResultsSource} />;
  }
  const subtitles = {
    upload: "选择文件，先检查数据内容。",
  };
  return (
    <main className="homepage" onClickCapture={audio.onClickCapture} onPointerOverCapture={audio.onPointerOverCapture}>
      <a className="skip-link" href="#main-entries">
        跳到功能入口
      </a>
      <header className="topbar">
        <a className="brand" href="/" aria-label="观测规划首页">
          <img src="/orbit/mark.svg" alt="" width="46" height="42" />
          <span>观测规划</span>
        </a>
        <nav className="navigation" aria-label="数据操作">
          <div ref={downloadRef} className="nav-item">
            <DataNavButton
              ref={downloadTrigger}
              label="下载模板"
              direction="down"
              aria-expanded={downloadOpen}
              aria-controls="download-menu"
              onClick={() => setDownloadOpen((open) => !open)}
            />
            <TemplateMenu open={downloadOpen} onDownload={downloadTemplate}
              onResults={() => openPanel("results", downloadTrigger.current)} />
          </div>
          {/* 「上传数据」原来只在浏览器里预览文件、不进入计算，容易让人误以为已接入规划，先不显示（UploadPanel 保留） */}
        </nav>
        <div className="header-actions">
          <button
            className="icon-button help-button"
            aria-label="使用帮助"
            aria-haspopup="dialog"
            onClick={(event) => openPanel("help", event.currentTarget)}
          >
            <QuestionIcon size={20} weight="regular" aria-hidden="true" />
            <span>使用帮助</span>
          </button>
        </div>
      </header>
      <section className="hero-content" aria-label="功能入口">
        <ElevationMenu entries={entries} onOpen={openPanel} />
      </section>
      <OrbitScene audio={audio} />
      {panel && (
        <PanelContainer
          audio={audio}
          runOrigin={runOrigin.current}
          workbenchUrl={planningWorkbenchUrl}
          workspacePage={panel}
          pageTitles={titles}
          renderPage={renderWorkspacePage}
          title={titles[panel]}
          variant={panel === "help" ? "guide" : undefined}
          subtitle={subtitles[panel]}
          onClose={() => setPanel(null)}
          returnFocusRef={workspaceTrigger}
        >
          {panel === "help" ? dismiss => (
            <HelpGuide limit={planner.limits?.max_station_days} titles={titles}
              onNavigate={(page, demo = false) => dismiss(() => openPanel(page, null, demo))} />
          ) : panel === "upload" ? <UploadPanel /> : null}
        </PanelContainer>
      )}
    </main>
  );
}
