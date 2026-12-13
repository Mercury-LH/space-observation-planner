// 演示用的玩具实例：3 个站 × 24 个时间格（每格 30 秒，共 12 分钟）× 10 颗目标。
// 与后端同一口径（obsplan/problem.py、greedy.py）：
// - 观测占用采样点 a..a+m（m = 4..8 个 30 秒，即 120..240 秒），下一次观测最早从 a+m+1 开始，
//   所以同站相邻观测天然隔 30 秒（画成色块后面那一格"转向"）；
// - 可见窗口是采样点区间 [k0, k1]，观测要满足 k0 ≤ a 且 a+m ≤ k1；
// - 得分 = 优先级 × 时长系数（120 秒 60%，240 秒 100%，线性）；
// - 综合指标 = 0.5 × 覆盖数 / 目标数 + 0.5 × 得分 / 优先级总和（config.py 的 w_cov、w_score，score_ref = sumP）。
// 玩具只截取一个晚上里的 12 分钟，同一目标两次观测要隔 48 小时，所以这里每颗目标最多排一次。
// 窗口的 dl / dr：真实可见边界比网格端点多出来的零头秒数（0–29 秒），按秒精修时用。

export const CELL_S = 30;
export const T_CELLS = 24;
export const M_MIN = 4;
export const M_MAX = 8;

export const STATIONS = [
  { id: 0, name: "站点 01", short: "01" },
  { id: 1, name: "站点 02", short: "02" },
  { id: 2, name: "站点 03", short: "03" },
];

export const PRIORITY = {
  5: { label: "高", tone: "high" },
  3: { label: "中", tone: "mid" },
  2: { label: "低", tone: "low" },
};

// windows: [站点, k0, k1, dl, dr]
const RAW = [
  { name: "T1", P: 5, windows: [[0, 0, 12, 18, 6], [1, 10, 22, 12, 21]] },
  { name: "T2", P: 5, windows: [[1, 0, 14, 25, 9], [2, 12, 23, 4, 0]] },
  { name: "T3", P: 5, windows: [[2, 0, 10, 7, 26], [0, 14, 23, 11, 0]] },
  { name: "T4", P: 3, windows: [[2, 4, 16, 16, 13]] },
  { name: "T5", P: 3, windows: [[0, 2, 10, 9, 24]] },
  { name: "T6", P: 3, windows: [[1, 12, 23, 20, 0], [0, 12, 22, 5, 17]] },
  { name: "T7", P: 2, windows: [[2, 14, 23, 28, 0]] },
  { name: "T8", P: 2, windows: [[0, 3, 11, 14, 8]] },
  { name: "T9", P: 2, windows: [[1, 0, 8, 0, 19]] },
  { name: "T10", P: 2, windows: [[0, 15, 23, 22, 0], [2, 8, 20, 10, 15]] },
];

export function buildInstance() {
  const windows = [];
  const targets = RAW.map((raw, t) => {
    const ids = raw.windows.map(([s, k0, k1, dl, dr]) => {
      const id = windows.length;
      windows.push({ id, t, s, k0, k1, dl, dr });
      return id;
    });
    return { id: t, name: raw.name, P: raw.P, windows: ids };
  });
  const sumP = targets.reduce((acc, x) => acc + x.P, 0);
  return {
    S: STATIONS.length,
    T: T_CELLS,
    targets,
    windows,
    sumP,
    vc: 0.5 / targets.length,       // 覆盖一颗目标在综合指标里的价值
    vs: 0.5 / sumP,                 // 1 分得分在综合指标里的价值
  };
}

export const frac = (m) => 0.6 + 0.4 * (m - M_MIN) / (M_MAX - M_MIN);
export const fracSeconds = (d) => 0.6 + 0.4 * (Math.min(240, d) - 120) / 120;
