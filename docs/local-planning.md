# 本机运行观测规划

## 311 队网站

请先[下载网站 ZIP](https://github.com/Mercury-LH/space-observation-planner/archive/refs/heads/web-311.zip)，再按照 [web-311 分支的本地部署指南](https://github.com/Mercury-LH/space-observation-planner/blob/web-311/docs/local-planning.md)准备 uv 和 Node.js 22.12 以上版本。在解压后的 `方案H初版` 目录启动网页、API 和计算进程。

```sh
uv run --frozen --extra api python start_web.py
```

启动完成后打开 [本机网页](http://127.0.0.1:7311/)。使用当前网站只需这一个终端。

## 旧版命令行与网页

公开的 `feature/web-integration` 分支支持 2026 年 7 月 31 日至 8 月 6 日 UTC、最多 10 个站点的规划。它附带站址、轨道和优先级数据。决赛交付包另含校准后的可见窗口、环境因素和正式计划。复核决赛结果请使用交付包。

### 用命令行运行全部 10 站

准备 Git、uv 和 Python 3.12。在终端依次执行以下命令。

```sh
git clone --branch feature/web-integration --single-branch https://github.com/Mercury-LH/space-observation-planner.git
cd "space-observation-planner/方案H初版"
uv sync --frozen --extra api
uv run --no-sync python -m obsplan plan --days 1 --mode fast --chain 0 --edge-margin 5 --out outputs/local-demo
```

这条命令计算 7 月 31 日当天的 10 个站点。生成的观测记录在 `outputs/local-demo/plan.csv`，四字段 JSON 在 `outputs/local-demo/plan.json`。将 `--days 1` 改为 `--days 7` 即可覆盖完整规划期，另选一个 `--out` 目录即可保留两次结果。

### 用网页选择站点和日期

以下命令适用于 macOS、Linux 或 Windows 的 WSL。网页需要 Node.js 22.12 或更高版本。完成上一步的依赖安装后，在 `方案H初版` 目录分别打开三个终端。

**终端一 · API**

```sh
unset OBSPLAN_MAX_STATION_DAYS
uv run --no-sync uvicorn obsplan.api:app --host 127.0.0.1 --port 8000
```

**终端二 · 计算进程**

```sh
uv run --no-sync python -m obsplan.worker
```

**终端三 · 网页**

```sh
cd frontend
npm ci
npm run dev -- --host 127.0.0.1 --port 5173 --strictPort
```

打开 [本机网页](http://127.0.0.1:5173/)，进入「配置与调整」选择日期和站点，保存后前往「运行观测规划」。首次使用逐秒几何校验时，程序会下载并缓存 DE421 星历。

在线演示按「站点数 × 天数」限制单次任务，以控制可见窗口计算的内存占用。本机 API 未设置 `OBSPLAN_MAX_STATION_DAYS` 时，可在题目规定的 7 天、10 站范围内选择。

[公开网页版本源码](https://github.com/Mercury-LH/space-observation-planner/tree/feature/web-integration)
