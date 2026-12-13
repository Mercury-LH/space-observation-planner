const hour = 3600000;
const day = 24 * hour;

export function utcTime(value) {
  if (typeof value !== "string") return NaN;
  return Date.parse(value.includes("T") && !/(?:Z|[+-]\d{2}:?\d{2})$/i.test(value) ? value + "Z" : value);
}
export const stationKey = value => String(value).replace(/^0+(?=\d)/, "");

// A task crossing midnight appears on both clock faces, but each hourly bar
// contains only the time inside its own UTC hour. Total scores use the API.
export function observationDays(tasks, startUtc, days, stations) {
  const start = utcTime(startUtc.slice(0, 10) + "T00:00:00Z");
  const stationIndex = new Map(stations.map((station, i) => [stationKey(station), i]));
  const series = Array.from({length: Number(days)}, (_, index) => ({
    date: new Date(start + day * index).toISOString().slice(0, 10),
    hours: Array(24).fill(0),
    counts: stations.map(() => 0),
    tasks: [],
  }));
  for (const task of tasks) {
    const track = stationIndex.get(stationKey(task.station_id));
    if (track === undefined) continue;
    const from = Math.max(start, utcTime(task.observation_start_utc));
    const to = Math.min(start + day * series.length, utcTime(task.observation_end_utc));
    if (!(to > from)) continue;
    for (let d = Math.floor((from - start) / day); d < (to - start) / day; d++) {
      const row = series[d];
      row.tasks.push(task);
      row.counts[track]++;
      const midnight = start + d * day;
      for (let i = Math.max(0, Math.floor((from - midnight) / hour)); i < 24 && midnight + i*hour < to; i++) {
        const left = midnight + i * hour;
        row.hours[i] += (Math.min(to, left + hour) - Math.max(from, left)) / (hour * stations.length);
      }
    }
  }
  return series;
}
