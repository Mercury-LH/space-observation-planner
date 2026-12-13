import { useCallback, useEffect, useRef, useState } from "react";
import { ALGORITHMS } from "./algorithms/content";

const gatewayStatuses = new Set([502, 503, 504]);

async function requestJson(path, options = {}) {
  const canRetry = !options.method || options.method === "GET" || Boolean(options.headers?.["Idempotency-Key"]);
  const delays = canRetry ? [500, 1500] : [];
  for (let attempt = 0; ; attempt++) {
    options.signal?.throwIfAborted();
    let response;
    try {
      response = await fetch(`/api${path}`, {
        credentials: "same-origin", ...options,
        headers: { "Content-Type": "application/json", ...options.headers },
      });
    } catch (error) {
      if (error.name !== "TypeError" || options.signal?.aborted) throw error;
    }
    if (!response || gatewayStatuses.has(response.status)) {
      if (attempt < delays.length) {
        await new Promise(resolve => setTimeout(resolve, delays[attempt]));
        continue;
      }
      throw new Error(path === "/runs" && options.method === "POST"
        ? "暂未收到任务回执。连接恢复后，用相同配置再次提交即可确认。"
        : "暂时无法连接规划服务，请稍后重试。");
    }
    const payload = await response.json().catch(() => null);
    if (!response.ok) {
      const detail = payload?.detail;
      throw new Error(typeof detail === "string" ? detail : Array.isArray(detail)
        ? detail.map(item => item.msg).join("；") : `请求失败（${response.status}），请重试。`);
    }
    if (payload === null) throw new Error("规划服务返回了无法读取的数据，请重试。");
    return payload;
  }
}

// The server sets its session cookie on the first response. Finish that request
// before loading history or submitting a job so they share the same owner.
let sessionConfig;
export async function api(path, options = {}) {
  sessionConfig ??= requestJson("/config").catch(error => {
    sessionConfig = undefined;
    throw error;
  });
  if (path === "/config") return sessionConfig;
  await sessionConfig;
  return requestJson(path, options);
}

function stored(key) {
  try { return localStorage.getItem(key); } catch { return null; }
}
function remember(key, value) {
  try { if (value === null) localStorage.removeItem(key); else localStorage.setItem(key, value); } catch { /* session still works */ }
}

// 内置算法（/api/algorithms 读不到时的退路）
const fallbackAlgorithms = Object.entries(ALGORITHMS).map(([id, { name }]) => ({ id, name, builtin: true }));

export function algorithmName(list, id) {
  return list.find(item => item.id === id)?.name ?? id;
}

// 算法列表：来自注册表（内置 + 插件目录里的新算法）；接口失败时退回静态列表
export function useAlgorithms() {
  const [state, setState] = useState({ list: fallbackAlgorithms, skipped: [], dirs: [], fromApi: false });
  useEffect(() => {
    let active = true;
    api("/algorithms").then(value => {
      if (active && Array.isArray(value?.algorithms) && value.algorithms.length) {
        const list = value.algorithms.map(item => Object.hasOwn(ALGORITHMS, item.id)
          ? { ...item, name: ALGORITHMS[item.id].name } : item);
        setState({ list, skipped: value.skipped ?? [], dirs: value.plugin_dirs ?? [], fromApi: true });
      }
    }).catch(() => {});
    return () => { active = false; };
  }, []);
  return state;
}

export function usePlanner() {
  const [run, setRun] = useState(null);
  const [history, setHistory] = useState([]);
  const [error, setError] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [limits, setLimits] = useState(null);
  const busy = useRef(false);
  const initialization = useRef(null);
  const updateRun = useCallback(value => {
    setRun(value);
    setHistory(rows => [value, ...rows.filter(row => row.id !== value.id)]);
  }, []);
  const select = useCallback(value => {
    updateRun(value);
    remember("obsplan-run", value.id);
    setError("");
  }, [updateRun]);

  useEffect(() => {
    let active = true;
    api("/config").then(value => { if (active) setLimits(value); }).catch(() => {});
    initialization.current ??= api("/runs").catch(error => {
      initialization.current = null;
      throw error;
    });
    initialization.current.then(({ runs }) => {
      const last = runs.find(item => item.id === stored("obsplan-run")) ?? runs[0];
      if (active) {
        setHistory(runs);
        if (last && !busy.current) select(last);
      }
    }).catch(error => { if (active) setError(error.message); });
    return () => { active = false; };
  }, [select]);

  const running = run && (["queued", "running"].includes(run.state)
    || ["queued", "running"].includes(run.validation_state));
  useEffect(() => {
    if (!running) return;
    const controller = new AbortController();
    let timer;
    const poll = async () => {
      try {
        const value = await api(`/runs/${run.id}`, { signal: controller.signal });
        if (!controller.signal.aborted) {
          updateRun(value);
          setError("");
        }
      } catch (error) { if (!controller.signal.aborted) setError(`状态读取失败，正在重试。${error.message}`); }
      if (!controller.signal.aborted) timer = setTimeout(poll, 1500);
    };
    poll();
    return () => { controller.abort(); clearTimeout(timer); };
  }, [run?.id, running, updateRun]);

  async function submit(configuration) {
    if (busy.current || running) return;
    busy.current = true;
    setSubmitting(true);
    setError("");
    const request = { date: configuration.date, days: Number(configuration.days),
      stations: configuration.stations.map(Number).sort((a, b) => a - b), algo: configuration.algo,
      tier: configuration.tier ?? "recommended", edge_margin_s: Number(configuration.edgeMargin ?? 5),
      norad_policy: configuration.noradPolicy ?? "accept_all" };
    const env = configuration.environment;
    if (env?.enabled) request.environment = { enabled: true, weather_replay: env.weather_replay, weather_aware: env.weather_aware,
      moon: env.moon, moon_sep_deg: Number(env.moon_sep_deg), brightness: env.brightness, limiting_mag: Number(env.limiting_mag) };
    const encoded = JSON.stringify(request);
    let pending;
    try { pending = JSON.parse(stored("obsplan-pending")); } catch { /* ignore corrupt local state */ }
    const key = pending?.request === encoded ? pending.key
      : (globalThis.crypto?.randomUUID?.() ?? `request-${Date.now()}-${Math.random().toString(36).slice(2)}`);
    remember("obsplan-pending", JSON.stringify({ request: encoded, key }));
    try {
      await initialization.current?.catch(() => {});
      const value = await api("/runs", { method: "POST", body: encoded, headers: { "Idempotency-Key": key } });
      select(value);
      remember("obsplan-pending", null);
    } catch (error) { setError(error.message); }
    finally { busy.current = false; setSubmitting(false); }
  }

  async function validate() {
    if (!run || busy.current) return;
    busy.current = true;
    setError("");
    try { updateRun(await api(`/runs/${run.id}/validate`, { method: "POST" })); }
    catch (error) { setError(error.message); }
    finally { busy.current = false; }
  }
  return { run, history, error, submitting, running, limits, submit, validate, select };
}
