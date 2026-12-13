import { CalendarBlankIcon, CaretDownIcon, ClockIcon } from "@phosphor-icons/react";
import { endOfWindow, planDates, remainingDays } from "./planCalendar";
import "./WindowEditor.css";

export default function WindowEditor({ days, startDate, onDateChange, onDaysChange }) {
  const remaining = remainingDays(startDate);
  const end = endOfWindow(startDate, days);
  const first = planDates.indexOf(startDate);
  function choose(date) {
    onDateChange(date);
    const available = remainingDays(date);
    if (available && Number(days) > available) onDaysChange(String(available));
  }
  return (
    <div className="window-editor">
      <div className="window-fields">
        <label>
          <span>开始日期</span>
          <span className="window-input">
            <CalendarBlankIcon aria-hidden="true" />
            <input type="date" min={planDates[0]} max={planDates.at(-1)} value={startDate}
              required aria-label="开始日期" onChange={event => choose(event.target.value)} />
          </span>
        </label>
        <label>
          <span>规划时长</span>
          <span className="window-input">
            <ClockIcon aria-hidden="true" />
            <select aria-label="规划时长" value={days} onChange={event => onDaysChange(event.target.value)}>
              {planDates.map((_, i) => <option key={i} value={i+1} disabled={!!remaining && i >= remaining}>{i+1} 天</option>)}
            </select>
            <CaretDownIcon aria-hidden="true" />
          </span>
        </label>
        <div className="window-end">
          <span>结束时间（不含）</span>
          <time aria-live="polite" dateTime={end ? end+"T00:00:00Z" : undefined}>{end ? end + " 00:00" : "—"}</time>
        </div>
      </div>
      <div className="date-band" role="group" aria-label="点选起始日，规划范围截至 8 月 6 日">
        {remaining > 0 && <span className="date-span" style={{"--start": first, "--length": days}} />}
        {planDates.map((date, index) => (
          <button key={date} type="button" aria-pressed={index === first} onClick={() => choose(date)}
            title={`从 ${date} 开始规划`}
            data-in-range={index >= first && !!remaining && index < first + Number(days)}>
            <span>{date.slice(5,7)}/</span>{date.slice(-2)}
          </button>
        ))}
      </div>
    </div>
  );
}
