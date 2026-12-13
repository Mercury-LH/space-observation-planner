"""取各站过去 10 年同期（规划期 7/31 起 7 天）逐小时云量，存成随发布包带的文件 results/weather/。

    uv run python scripts/fetch_weather_bundle.py

联网访问 Open-Meteo（只发送四舍五入到 0.5° 的站点经纬度）。生成的 cloud_07-31_168h_2016-2025.npz 随仓库提交后，
服务器不用联网就能用「天气数据 / 天气感知规划」；短于 7 天或晚于 7/31 开始的规划期从这个文件里裁出对应小时。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from obsplan.config import Config  # noqa: E402
from obsplan.data import load  # noqa: E402
from obsplan.env_options import BUNDLE_DIR, YEARS  # noqa: E402
from obsplan.environment import fetch_cloud_history  # noqa: E402


def main() -> int:
    cfg = Config(cache_dir=str(BUNDLE_DIR))
    ds = load(cfg)
    cloud = fetch_cloud_history(cfg, ds, years=range(YEARS[0], YEARS[1] + 1))
    print(f"云量 {cloud.shape}（年, 站点, 小时）已存到 {BUNDLE_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
