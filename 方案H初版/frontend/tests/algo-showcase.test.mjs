// 算法介绍模块：玩具实例上三个算法的每一步快照都必须是合法计划，结果可复现，且讲的故事成立。
import test from "node:test";
import assert from "node:assert/strict";
import { buildInstance } from "../src/algorithms/toyInstance.js";
import { runAll } from "../src/algorithms/algorithms.js";
import { checkPlan, metrics } from "../src/algorithms/engine.js";

const inst = buildInstance();
const runs = runAll(inst);

test("每一步的计划都合法（窗口、120–240 秒、同站 30 秒切换、每颗目标至多一次）", () => {
  for (const [algo, run] of Object.entries(runs)) {
    run.steps.forEach((step, i) => {
      assert.deepEqual(checkPlan(inst, step.tasks || []), [], `${algo} 第 ${i} 步`);
      assert.ok(step.title && step.caption, `${algo} 第 ${i} 步缺说明`);
    });
  }
});

test("结果确定、可复现", () => {
  const again = runAll(buildInstance());
  for (const k of ["H", "E", "B"]) {
    assert.equal(JSON.stringify(again[k].steps), JSON.stringify(runs[k].steps), k);
  }
});

test("H 最好、B 最差；H 的上界不低于网格计划", () => {
  const [h, e, b] = ["H", "E", "B"].map((k) => runs[k].final.metrics.combined);
  assert.ok(h > e && e > b, `${h} ${e} ${b}`);
  assert.ok(runs.H.ub >= runs.H.grid - 1e-12, `上界 ${runs.H.ub} < 网格计划 ${runs.H.grid}`);
  const bids = runs.H.steps.filter((s) => s.phase === "bid");
  assert.ok(bids[0].metrics.conflicts > 0 && bids.at(-1).metrics.conflicts < bids[0].metrics.conflicts, "冲突应下降");
});

test("B 的卡住情形：一个高优先级任务挡住两颗目标", () => {
  const trap = runs.B.steps.find((s) => s.phase === "trap");
  assert.ok(trap, "缺少卡住的步骤");
  assert.equal(inst.targets[trap.blocker].P, 5);
  assert.ok(trap.blockedTargets.length >= 2);
});

test("按秒精修不降分，指标与快照一致", () => {
  for (const k of ["H", "E", "B"]) {
    const fin = runs[k].final;
    assert.ok(fin.tasks.every((x) => x.refined));
    assert.deepEqual(metrics(inst, fin.taskList), fin.metrics);
    const before = runs[k].steps.at(-3).metrics.combined;
    assert.ok(fin.metrics.combined >= before - 1e-12, `${k} 精修降分`);
  }
});
