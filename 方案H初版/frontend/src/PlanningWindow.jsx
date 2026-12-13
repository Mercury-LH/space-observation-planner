import { useLayoutEffect, useRef } from "react";
import "./PlanningWindow.css";

const HOUR = 3_600_000;
const EDGE = 8;
const pad = (value) => String(value).padStart(2, "0");

function formatUTCDate(date) {
  if (!Number.isFinite(date.getTime())) return null;
  const year = String(date.getUTCFullYear()).padStart(4, "0");
  return `${year}-${pad(date.getUTCMonth() + 1)}-${pad(date.getUTCDate())}`;
}

function drawRuler(canvas, tracer, width, height, days) {
  if (width <= 2 * EDGE || height <= 16) return;
  const scale = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * scale);
  canvas.height = Math.round(height * scale);
  const pen = canvas.getContext("2d");
  if (!pen) return;
  pen.scale(canvas.width / width, canvas.height / height);

  const left = EDGE;
  const right = width - EDGE;
  const baseline = height - 8;
  const apex = 9;
  const divisions = days === 1 ? 24 : days * 4;
  const majorInterval = days === 1 ? 6 : 4;
  const ink = getComputedStyle(canvas);
  pen.beginPath();
  pen.moveTo(left, baseline);
  pen.quadraticCurveTo(width / 2, 2 * apex - baseline, right, baseline);
  const gleam = pen.createLinearGradient(left, 0, right, 0);
  gleam.addColorStop(0, "#83bcf7");
  gleam.addColorStop(.52, "#f1faff");
  gleam.addColorStop(1, "#90c1f3");
  pen.strokeStyle = gleam;
  pen.lineWidth = width > 600 ? 1.65 : 1.25;
  pen.shadowColor = "#6ab3ff";
  pen.shadowBlur = 7 * scale;
  pen.stroke();
  pen.shadowBlur = 0;
  const wash = pen.createLinearGradient(0, apex, 0, baseline);
  wash.addColorStop(0, "rgba(110, 186, 255, .30)");
  wash.addColorStop(.42, "rgba(61, 138, 241, .14)");
  wash.addColorStop(1, "rgba(42, 97, 166, .014)");
  pen.fillStyle = wash;
  pen.fill();
  // Project major dates from the illuminated arc down to the UTC scale.
  pen.lineWidth = .75;
  pen.strokeStyle = "#b4d7ff4a";
  pen.setLineDash([2,4]);
  for (let tick = majorInterval; tick < divisions; tick += majorInterval) {
    const t = tick / divisions;
    const x = left + (right-left)*t;
    const y = baseline - 4*t*(1-t)*(baseline-apex);
    pen.beginPath();
    pen.moveTo(x, y); pen.lineTo(x, baseline); pen.stroke();
    pen.beginPath();
    pen.arc(x,y,2,0,Math.PI*2);
    pen.fillStyle = "#d5ecff";
    pen.fill();
  }
  pen.setLineDash([]);
  pen.strokeStyle = ink.color;
  if (tracer) {
    tracer.style.offsetPath = `path("M${left} ${baseline} Q${width / 2} ${2 * apex - baseline} ${right} ${baseline}")`;
  }
  pen.globalAlpha = .7;
  pen.lineWidth = .85;
  pen.beginPath();
  pen.moveTo(left, baseline);
  pen.lineTo(right, baseline);
  for (let tick = 1; tick < divisions; tick++) {
    const x = left + (right - left) * tick / divisions;
    const major = tick % majorInterval === 0;
    pen.moveTo(x, baseline - (major ? 8 : 4));
    pen.lineTo(x, baseline + (major ? 5 : 0));
  }
  pen.stroke();
  pen.globalAlpha = 1;

  pen.fillStyle = ink.getPropertyValue("--ruler-endpoint").trim();
  for (const x of [left, right]) {
    pen.beginPath();
    pen.arc(x, baseline, Math.min(4.7, Math.max(3, width * .006)), 0, Math.PI * 2);
    pen.fill();
  }
}

function DateValue({ date, showArrow }) {
  if (!date) return "—";
  const [year, month, day] = date.split("-");
  return (
    <time dateTime={`${date}T00:00:00Z`} aria-label={`${date} 00:00 UTC`}>
      <span className="planning-window__numeral">
        {month}.{day}
        {showArrow && <span className="planning-window__arrow" aria-hidden="true">→</span>}
      </span>
      <small>{year} 年 · 00:00 UTC</small>
    </time>
  );
}

export default function PlanningWindow({ days, startDate }) {
  const canvasRef = useRef(null);
  const traceRef = useRef(null);
  const dayCount = Number(days);
  const totalHours = dayCount * 24;
  const [year, month, day] = startDate.split("-").map(Number);
  const start = new Date(0);
  // Setting the full year also preserves user-entered years from 0001 to 0099.
  start.setUTCFullYear(year, month - 1, day);
  const dateAtHour = (hour) => new Date(start.getTime() + hour * HOUR);
  const endDate = formatUTCDate(dateAtHour(totalHours));
  const labelEvery = dayCount === 1 ? 6 : Math.ceil(dayCount / 4) * 24;
  const labelHours = Array.from({ length: Math.ceil(totalHours / labelEvery) }, (_, i) => i * labelEvery);
  labelHours.push(totalHours);

  useLayoutEffect(() => {
    const canvas = canvasRef.current;
    const observer = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect;
      drawRuler(canvas, traceRef.current, width, height, dayCount);
    });
    observer.observe(canvas);
    return () => observer.disconnect();
  }, [dayCount]);

  useLayoutEffect(() => {
    if (!endDate || !CSS.supports("offset-path", 'path("M0 0 L1 1")')
      || window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    const sweep = traceRef.current.animate([
      { offsetDistance: "0%", opacity: 0 },
      { opacity: 1, offset: .1 },
      { opacity: 1, offset: .9 },
      { offsetDistance: "100%", opacity: 0 },
    ], { duration: 5900, iterations: Infinity, easing: "linear" });
    return () => sweep.cancel();
  }, [startDate, endDate]);

  const range = endDate
    ? `${startDate} 00:00 至 ${endDate} 00:00 UTC`
    : startDate ? `从 ${startDate} 00:00 UTC 起` : "待选择开始日期";
  return (
    <div className="planning-window">
        <dl className="planning-window__summary">
          {[[startDate, "开始时间"], [endDate, "结束时间（不含）"]].map(([date, label], i) => (
            <div className="planning-window__date" key={label}>
              <dt>{label}</dt>
              <dd><DateValue date={date} showArrow={i === 0} /></dd>
            </div>
          ))}
          <div className="planning-window__duration">
            <dt>规划时长</dt>
            <dd>{dayCount}<span> 天</span><small>{totalHours} 小时</small></dd>
          </div>
        </dl>
      <figure className="planning-window__chart" role="img" aria-label={`规划时间范围：${range}，共 ${dayCount} 天`}>
        <div className="planning-window__rail" aria-hidden="true">
          <canvas className="planning-window__plot" ref={canvasRef} />
          <span className="planning-window__trace" ref={traceRef} />
        </div>
        <div className="planning-window__labels" style={{ marginInline: EDGE }} aria-hidden="true">
          {labelHours.map((hour) => {
            const date = dateAtHour(hour);
            const dateLabel = Number.isFinite(date.getTime())
              ? `${pad(date.getUTCMonth() + 1)}/${pad(date.getUTCDate())}`
              : `+${hour / 24} 天`;
            return (
              <span key={hour} style={{ left: `${hour / totalHours * 100}%` }}>
                {dayCount === 1 ? `${pad(hour)}:00` : dateLabel}
              </span>
            );
          })}
        </div>
      </figure>
    </div>
  );
}
