const first = Date.UTC(2026, 6, 31);
const dayLength = 86400000;
export const planDates = Array.from({ length: 7 }, (_, i) =>
  new Date(first + i * dayLength).toISOString().slice(0, 10));

export function remainingDays(date) {
  const index = planDates.indexOf(date);
  return index < 0 ? 0 : planDates.length - index;
}

export function endOfWindow(date, days) {
  if (!remainingDays(date)) return "";
  return new Date(Date.parse(date + "T00:00:00Z") + Number(days)*dayLength).toISOString().slice(0, 10);
}
