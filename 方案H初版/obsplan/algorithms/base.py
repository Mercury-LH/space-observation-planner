"""算法接入约定。

一个算法 = id + 显示名 + 说明 + 一个函数
    solve(problem, options, tier, progress) -> Schedule | SolveResult

- problem：obsplan.problem.Problem（窗口、目标价值、时间网格都在里面；problem.cfg 是规则配置，problem.ds 是数据）
- options：SolveOptions，平台给的运行选项（迭代次数、快速模式、天气晴空概率……）
- tier：档位字符串 "fast" / "recommended" / "ten"（算法可以据此决定算多久；不关心就忽略）
- progress：progress(fraction, text) 进度回调，fraction 取 0~1；可以不调用
- 返回 Schedule（站点、目标、开始秒、时长秒四个等长数组），开始和时长必须是 cfg.cell_s（30 秒）的整数倍，
  用 Schedule.from_cells(cfg, station, target, a, m) 最方便；也可以返回 SolveResult 附带说明。

平台对任何算法的输出都照常做：结构约束检查（窗口、时长、站点冲突与切换、48 小时间隔）、按秒精修、
按规范 v3.0 评分和逐任务校验。违反约束的任务会被丢掉并记入结果说明；整份结果都不合法时本次运行失败并给出原因。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ..schedule import Schedule

ID_PATTERN = re.compile(r"[A-Z][A-Z0-9_]{0,15}")


class AlgorithmError(Exception):
    """算法运行或输出有问题。消息是给用户看的中文。"""


@dataclass(frozen=True)
class SolveOptions:
    """平台传给算法的运行选项（算法按需读取，不认识的可以忽略）。"""
    iters: int = 150                       # 迭代次数（内置 H 用）
    fast: bool = True                      # 快速模式
    refine_seconds: bool = True            # 算法之后平台会做按秒精修
    full_problem: bool = False             # 是否为完整问题（10 个站、不限编号）；子集上不跑弹射链
    chain_minutes: float = 0.0             # 档位对应的弹射链分钟数（平台在算法之后跑）
    evolved_rule: bool = True              # 内置 H：用伐谋演化的放置规则
    cell_weight: np.ndarray | None = None  # (站点数, 时间格数+2) 晴空概率；开了"天气感知规划"才有，算法可以用它给价值打折
    extra: dict = field(default_factory=dict)


@dataclass
class SolveResult:
    schedule: Schedule
    notes: dict = field(default_factory=dict)   # 写进结果说明（要能转成 JSON）
    mu: np.ndarray | None = None                # 可选：时间价格 (站点, 格)，结果页"为什么排在这里"会用


SolveFn = Callable[..., "Schedule | SolveResult"]


@dataclass(frozen=True)
class Algorithm:
    id: str
    name: str
    description: str
    solve: SolveFn
    builtin: bool = False
    supports_weather_aware: bool = False   # 是否会使用 options.cell_weight（不支持的算法开了天气感知规划会提示并忽略）
    source: str = ""                       # 来自哪个文件（插件）

    def validate(self):
        if not isinstance(self.id, str) or not ID_PATTERN.fullmatch(self.id):
            raise ValueError(f"算法 id「{self.id}」不合法：要以大写字母开头，只含大写字母、数字、下划线，最长 16 个字符")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("算法需要一个显示名 name")
        if not callable(self.solve):
            raise ValueError("算法需要一个可调用的 solve(problem, options, tier, progress)")

    def public(self) -> dict:
        return {"id": self.id, "name": self.name, "description": self.description, "builtin": self.builtin,
                "supports": {"weather_aware": self.supports_weather_aware}}
