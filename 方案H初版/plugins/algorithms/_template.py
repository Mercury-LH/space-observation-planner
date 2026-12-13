"""新算法模板：复制这个文件、去掉文件名开头的下划线、改下面三处，保存即生效（不用重启服务）。

    cp plugins/algorithms/_template.py plugins/algorithms/my_algo.py

文件名以下划线开头的不会被加载；写坏了的插件会被平台跳过并写日志，不会影响其他算法。
完整说明见 docs/算法接入模板.md。
"""
import numpy as np

from obsplan.schedule import Schedule

# ---- ① 改这里：算法身份 ------------------------------------------------------------------
# id：大写字母开头，只含大写字母、数字、下划线，最长 16 个字符，不能和已有算法重复
ALGORITHM_ID = "MY_ALGO"
ALGORITHM_NAME = "我的新算法"
ALGORITHM_DESCRIPTION = "一句话说明这个算法怎么排任务。"


# ---- ② 改这里：算法本体 ------------------------------------------------------------------
def solve(problem, options, tier, progress):
    """返回一份观测计划。

    problem  obsplan.problem.Problem
        problem.cfg                 规则配置：cell_s（时间格，30 秒）、switch_s（切换 30 秒）、obs_min_s/obs_max_s（120/240 秒）
        problem.n_targets / n_stations / n_samples   目标数、站点数、时间采样点数
        problem.P                   (N,) 每颗目标的优先级基础分（高 5 / 中 3 / 低 2）
        problem.m_min / m_max       最短 / 最长观测格数（4 / 8 格）
        problem.gap                 同一目标两次观测的最小间隔（48 小时，单位：格，从上次结束到下次开始）
        problem.k_max               每颗目标最多观测次数
        problem.t_ptr, problem.t_win   每颗目标的窗口：t_win[t_ptr[t]:t_ptr[t+1]] 是窗口编号
        problem.w_st[w], w_k0[w], w_k1[w]   窗口 w 属于哪个站点（0 起）、可开始的第一格、最后一个采样点
                                    一次观测 [a, a+m] 必须满足 w_k0 <= a 且 a+m <= w_k1
    options  SolveOptions：fast、iters、cell_weight（天气晴空概率，开了"天气感知规划"才有）……
    tier     "fast" / "recommended" / "ten"
    progress progress(0~1 的进度, "说明文字")，可以不调用

    约束（平台会检查，违反的任务会被丢掉并记入结果说明）：
      - 观测整段落在目标在该站的某个窗口里；时长 4~8 格；开始格和时长都是整数格
      - 同一站点相邻两次观测之间至少留 1 格（30 秒）切换时间，任务不能重叠
      - 同一目标相邻两次观测，从上次结束到下次开始至少 problem.gap 格（48 小时）
    """
    station, target, start_cell, n_cells = [], [], [], []
    # ... 在这里往四个列表里追加任务：站点编号（0 起）、目标编号（0 起）、开始格、占用格数 ...
    progress and progress(1.0, "完成")
    return Schedule.from_cells(problem.cfg, station, target, start_cell, n_cells)


# ---- ③ 一般不用改：把算法登记给平台 ---------------------------------------------------------
ALGORITHM = {
    "id": ALGORITHM_ID,
    "name": ALGORITHM_NAME,
    "description": ALGORITHM_DESCRIPTION,
    "solve": solve,
    # "supports_weather_aware": True,   # 算法会用 options.cell_weight（晴空概率）时打开
}
