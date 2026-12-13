# 在本机运行 311 队观测规划网站

[下载网站源码 ZIP](https://github.com/Mercury-LH/space-observation-planner/archive/refs/heads/web-311.zip) · [浏览网站分支](https://github.com/Mercury-LH/space-observation-planner/tree/web-311) · [打开在线演示](http://47.114.72.44:3389/)

本机版在一台电脑上运行网页、API 和计算进程。可选 2026 年 7 月 31 日至 8 月 6 日 UTC 范围内的任意连续日期，最多使用 10 个站点。第一次建议先跑 2 站 1 天，确认结果后再增加站点和天数。

## 1. 准备环境

使用 macOS、Linux，或在 Windows 中打开 WSL 的 Linux 终端。安装 [uv](https://docs.astral.sh/uv/getting-started/installation/) 和 [Node.js](https://nodejs.org/zh-cn/download)（22.12 或更高版本，含 npm）。WSL 用户请在同一 Linux 环境中安装和运行。

解压 ZIP，在解压目录里的 **方案H初版** 文件夹打开终端。当前目录应包含 `start_web.py`、`pyproject.toml` 和 `frontend`。保留上一级的 `data` 文件夹。

如已安装 Git，也可以用下面两行代替下载、解压和进入目录。

```sh
git clone --branch web-311 --depth 1 https://github.com/Mercury-LH/space-observation-planner.git
cd "space-observation-planner/方案H初版"
```

## 2. 启动网站

```sh
uv run --frozen --extra api python start_web.py
```

脚本使用 Python 3.12，首次运行会准备依赖和构建网页。终端出现本机地址后，在浏览器打开 [http://127.0.0.1:7311/](http://127.0.0.1:7311/)。使用期间请保持终端开启。退出时按 **Ctrl + C**。下次在相同目录执行同一条命令即可。

服务仅监听本机。首次使用月光、亮度或独立校验时需要联网下载约 17 MB 的 DE421 星历。站址、轨道、优先级及 2016 至 2025 年同期的逐小时云量样例随源码提供。云量来自 [Open-Meteo 历史天气](https://open-meteo.com/en/docs/historical-weather-api)，处理方法见 [fetch_weather_bundle.py](https://github.com/Mercury-LH/space-observation-planner/blob/web-311/方案H初版/scripts/fetch_weather_bundle.py)。

## 3. 验证第一次规划

1. 在「使用帮助 → 快速体验」点「载入演示配置」。也可以从首页「配置与调整」进入后载入。
2. 核对 7 月 31 日、站点 01 和 02、价格协调算法、快速档和四项环境因素。点「保存规划配置」，再点「前往运行」。
3. 点「开始规划」。首次计算可见窗口需要一些时间。完成后点「查看本次结果」。
4. 可以按编号查找目标、下载提交计划 JSON、计划 CSV 和摘要 JSON。点「运行独立校验」，完成后可下载逐任务报告。

首页「查看与导出」默认展示预置结果。在本机，预置的是仓库中已有的 12 月 1 日历史样例。要看刚算出的计划，请用「查看本次结果」或在下拉框中选择对应记录。公网预置与本地样例的版本不同。本地校验使用 Skyfield，不能替代主办方评测。

## 4. 扩大规模或接入自己的算法

公网按站点数乘天数限制每次请求，当前上限为 2 站天，可选 2 站 × 1 天或 1 站 × 2 天。本机默认没有这项在线限制。计算量和内存占用随规模增加，建议先从单天逐步增加。若终端继承了服务器的设置，可在启动前执行 `unset OBSPLAN_MAX_STATION_DAYS`。

在「配置与调整 → 接入新算法」下载 Python 模板，编写排程逻辑，保存为 `plugins/algorithms/my_algo.py`。刷新网页，在「规划算法」中选择它。插件会在本机执行，只载入可信代码。也可用以下命令启用随附的「最早结束优先」示例。

```sh
OBSPLAN_EXAMPLES=1 uv run --frozen --extra api python start_web.py
```

[算法模板和环境因素接口](https://github.com/Mercury-LH/space-observation-planner/blob/web-311/方案H初版/docs/算法接入模板.md) · [示例插件](https://github.com/Mercury-LH/space-observation-planner/blob/web-311/方案H初版/plugins/examples/earliest_finish.py)

## 常见问题

| 情况 | 处理方法 |
| --- | --- |
| 找不到 uv 或 npm | 重新打开终端，检查 `uv --version`、`node --version` 和 `npm --version` 是否可用。 |
| 提示端口占用 | 先关闭旧进程，或在启动命令末尾追加 `--port 7312` 并打开终端打印的新地址。同一个存储目录仅允许一个计算进程。 |
| 网页可打开但迟迟没有结果 | 查看[本地服务状态](http://127.0.0.1:7311/api/health)，确认 `worker_online` 为 `true`。若调整了端口，请相应修改地址。 |
| 无法下载星历 | 将 [JPL 的 de421.bsp](https://ssd.jpl.nasa.gov/ftp/eph/planets/bsp/de421.bsp) 放入 `方案H初版/cache/`。文件 SHA-256 应为 `a20a7139da04cbc462454634918e9a9ca69127044e2cc9d4f9c16e238d2deedc`。 |
| 再次打开网页找不到上次结果 | 使用原浏览器和同一地址。任务归属于浏览器会话，结果文件保存在 `方案H初版/outputs/service/runs/`。 |
