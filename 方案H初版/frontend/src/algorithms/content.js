// 演示页的文字与全量实例上的关键数字。数字取自 方案H初版/README.md 的结果表
// （2026-10-21，10000 目标 × 10 站，规划期 6 天口径，Skyfield 逐秒校验 0 违规）与"离最优还有多远"一节。

function method(title, role, idea) {
  return { title, role, name: `${title}（${role}）`, idea };
}

export const ALGORITHMS = {
  H: method("价格协调", "正式推荐算法", "同一时段有多个目标出价时，提高该时段的价格。下一轮各目标重新选择观测窗口。"),
  E: method("进化权重贪心 & 局部搜索", "对比基线", "用演化得到的权重给候选任务打分，先排高分任务，再换位补空。"),
  B: method("固定优先级贪心", "对比基线", "高优先级目标先选时段，同级优先安排长观测，排定后保持位置。"),
};

export const PHASES = {
  H: [
    { label: "出价与调价", ids: ["bid"] },
    { label: "恢复可行计划", ids: ["recover"] },
    { label: "局部搜索", ids: ["local"] },
    { label: "按秒精修", ids: ["refine", "done"] },
  ],
  E: [
    { label: "演化权重", ids: ["evolve"] },
    { label: "打分排序", ids: ["sort"] },
    { label: "逐个插入", ids: ["insert"] },
    { label: "局部搜索", ids: ["local"] },
    { label: "按秒精修", ids: ["refine", "done"] },
  ],
  B: [
    { label: "优先级排序", ids: ["sort"] },
    { label: "依次排入", ids: ["insert"] },
    { label: "窗口冲突", ids: ["trap"] },
    { label: "按秒精修", ids: ["refine", "done"] },
  ],
};

export const REAL_RESULTS = {
  source: "历史六天实验 · 10 站 · 10,000 个目标 · Apple M1 Pro",
  rows: [
    [ALGORITHMS.H.title, "9994", "28538", "0.974", "116 秒"],
    [ALGORITHMS.E.title, "9999", "26986", "0.949", "77 秒"],
    [ALGORITHMS.B.title, "4183", "31233", "0.729", "0.3 秒"],
  ],
};
