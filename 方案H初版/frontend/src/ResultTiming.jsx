import { useMemo, useState } from "react";
import ObservationClock from "./ObservationClock";
import { observationDays, stationKey, utcTime } from "./observationDays";

const stationNumber = value => String(value).padStart(2, "0");
const time = value => value.slice(11, 16);

export function ResultTiming({ result, children }) {
  const { tasks, stationIds, summary, startUtc, outages = [] } = result;
  const [day, setDay] = useState(0);
  const [pair, setPair] = useState(0);
  const sites = useMemo(() => stationIds.slice(pair * 2, pair * 2 + 2), [stationIds, pair]);
  const week = useMemo(() => observationDays(tasks, startUtc, summary.request.days, sites),
    [tasks, startUtc, summary.request.days, sites]);
  const selected = week[day] ?? week[0];
  const midnight = selected.date + "T00:00:00Z";
  const dayStart = Date.parse(midnight);
  const closed = outages.filter(row => sites.some(id => stationKey(id) === stationKey(row.stationId))
    && utcTime(row.startUtc) < dayStart + 86400000 && utcTime(row.endUtc) > dayStart);

  return (
    <>
      <div className="result-overview">
        <section className="result-timing" aria-label="当日观测时序">
          <div className="result-dial motion-content" key={midnight + pair}>
            <div className="result-figure__clock">
              <ObservationClock tasks={selected.tasks} startUtc={midnight} stationIds={sites} outages={closed} />
            </div>
            <dl className="result-legend" aria-live="polite">
              {sites.map((id, i) => <div key={id}>
                <dt><i className="result-legend__swatch" aria-hidden="true" />站点 {stationNumber(id)}</dt>
                <dd>{selected.counts[i]}<small> 项</small></dd>
              </div>)}
            </dl>
            {closed.map(row => (
              <p className="result-outage" key={row.stationId + row.startUtc}>
                <i aria-hidden="true" /><span>站点 {stationNumber(row.stationId)} 停机</span>
                <span>{utcTime(row.startUtc) < dayStart ? "00:00" : time(row.startUtc)}–{utcTime(row.endUtc) >= dayStart + 86400000 ? "24:00" : time(row.endUtc)} UTC</span>
              </p>
            ))}
          </div>
        </section>
        {children}
      </div>
      <div className="result-timeline">
        <div className="result-filters result-period">
          <label>
            <span>逐小时观测时长</span>
            <select aria-label="时序站点" value={pair} onChange={event => setPair(Number(event.target.value))}>
              {Array.from({length: Math.ceil(stationIds.length/2)}, (_, i) =>
                <option key={i} value={i}>{stationIds.slice(i*2, i*2+2).map(id => "站点 " + stationNumber(id)).join(" / ")}</option>)}
            </select>
          </label>
        </div>
        <div role="group" aria-label="时序日期" className="result-days">
          {week.map(({ date, hours, tasks: onDay }, index) => {
            const info = `${date} UTC，${onDay.length} 项任务，合计 ${(hours.reduce((n, share) => n + share, 0) * sites.length).toFixed(1)} 站小时`;
            return <button type="button" key={date} title={info} aria-label={info} aria-pressed={index===day}
              onClick={() => setDay(index)}>
              <svg viewBox="0 0 96 24" preserveAspectRatio="none" aria-hidden="true">
                {hours.map((share, i) => <path key={i} d={`M${2 + i*4} 23v-${Math.max(.92, share*22)}`}
                  stroke="currentColor" strokeWidth="2.4" opacity={share ? 1 : .35} />)}
              </svg>
              <time dateTime={date}>{date.slice(5).replace("-", "/")}</time>
            </button>;
          })}
        </div>
      </div>
    </>
  );
}
