import assert from "node:assert/strict";
import test from "node:test";
import { observationDays } from "../src/observationDays.js";
import { planDates, endOfWindow, remainingDays } from "../src/planCalendar.js";
import { stationInfo, stationIds } from "../src/stations.js";

test("the 7 UTC start dates allow only windows inside the submission interval", () => {
  assert.equal(remainingDays("2026-07-30"), 0);
  assert.equal(remainingDays("2026-08-07"), 0);
  assert.equal(endOfWindow("", 1), "");
  assert.equal(planDates.length, 7);
  for (const [index, date] of planDates.entries()) {
    assert.equal(remainingDays(date), 7 - index);
    assert.equal(endOfWindow(date, 7 - index), "2026-08-07");
    assert.equal(endOfWindow(date, 1), planDates[index+1] ?? "2026-08-07");
  }
});

test("station table and atlas share signed coordinates", () => {
  assert.equal(stationIds.length, 10);
  assert.equal(stationInfo("8").lng, "69.54° W");
  assert.equal(stationInfo(2).lat, "2.47° S");
  assert.equal(stationInfo("10").name, "站点 10");
  assert.equal(stationInfo(10).altitude, "900 m");
  for (const site of stationIds.map(stationInfo)) {
    assert.ok(site.east >= -180 && site.east <= 180);
    assert.ok(site.north >= -68 && site.north <= 86);
  }
});

test("hourly use and dial counts agree for a single site, a pair, and a midnight crossing", () => {
  const task = (station_id, observation_start_utc, observation_end_utc) => ({station_id, observation_start_utc, observation_end_utc});
  const rows = [
    task("01","2026-07-31T23:59:00Z","2026-08-01T00:02:00Z"),
    task(2,"2026-07-31T23:58:00","2026-08-01T00:00:00"),
    task("3","2026-07-31T18:00:00Z","2026-07-31T18:04:00Z"),
    task("2","2026-08-01T01:58:00Z","2026-08-01T02:01:00Z"),
    task("2","2026-08-02T00:00:00Z","2026-08-02T00:01:00Z"),
  ];
  const pair = observationDays(rows, "2026-07-31T00:00:00Z", 2, ["1", "2"]);
  assert.deepEqual(pair.map(day => day.counts), [[1,1],[1,1]]);
  assert.equal(pair[0].hours[23], 180/7200);
  assert.equal(pair[1].hours[0], 120/7200);
  assert.equal(pair[1].hours[1], 120/7200);
  assert.equal(pair[1].hours[2], 60/7200);
  const one = observationDays(rows, "2026-07-31", 1, ["3"])[0];
  assert.deepEqual(one.counts, [1]);
  assert.equal(one.hours[18], 240/3600);
  assert.equal(one.hours[19], 0);
});
