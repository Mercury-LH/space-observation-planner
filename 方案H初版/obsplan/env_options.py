"""环境因素（加分项）的请求选项与适配层：把网页/API 的 environment 对象接到规划和 env_report 上。

请求里的 environment（全部可省略，默认全关；全关时结果与不带这个字段完全相同）：
    enabled        总开关
    weather_replay 天气数据：用各站历史同期逐小时云量回放，给出"考虑天气之后"的期望结果
    weather_aware  天气感知规划：按晴空概率调整任务价值（只有 H 算法支持）
    moon           月光影响：月亮在地平线以上时，规划时避开距月亮不到 moon_sep_deg 的目标
    moon_sep_deg   月距门限，度，默认 30
    brightness     目标亮度：按统一的漫反射球模型估算视星等，暗于 limiting_mag 的观测按失败计
    limiting_mag   极限星等，默认 15

不改 environment.py / env_report.py 的内部，只调它们的公开函数。
"""
from __future__ import annotations

import logging
import os
import shutil
import socket
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .config import SCHEME_DIR, Config
from .errors import UserError

LOG = logging.getLogger("obsplan.env")
SWITCHES = ("weather_replay", "weather_aware", "moon", "brightness")
DEFAULTS = {"enabled": False, "weather_replay": False, "weather_aware": False, "moon": False,
            "moon_sep_deg": 30.0, "brightness": False, "limiting_mag": 15.0}
CLOUD_THRESHOLD = 30.0
YEARS = (2016, 2025)
BUNDLE_DIR = SCHEME_DIR / "results" / "weather"        # 随发布包带的云量文件（scripts/fetch_weather_bundle.py 生成）


def normalize(raw: dict | None) -> dict | None:
    """补全默认值；总开关关、或四个开关都没开 = 不考虑环境，返回 None。"""
    if not raw:
        return None
    env = {**DEFAULTS, **{k: raw[k] for k in DEFAULTS if k in raw}}
    if not env["enabled"] or not any(env[k] for k in SWITCHES):
        return None
    return env


def needs_cloud(env: dict | None) -> bool:
    return bool(env and (env["weather_replay"] or env["weather_aware"]))


def apply_config(cfg: Config, env: dict | None) -> Config:
    """月光影响 → Config.moon_sep_deg（窗口计算时排除月亮附近的目标）。"""
    if env and env["moon"]:
        return cfg.with_(moon_sep_deg=float(env["moon_sep_deg"]))
    return cfg


# ---------------------------------------------------------------- 云量数据
def _weather_dirs(cfg: Config) -> list[Path]:
    dirs = []
    if os.environ.get("OBSPLAN_WEATHER_DIR"):
        dirs += [Path(p) for p in os.environ["OBSPLAN_WEATHER_DIR"].split(os.pathsep) if p]
    dirs += [BUNDLE_DIR, Path(Config().cache_dir)]
    return dirs


def _cloud_name(start: datetime, hours: int) -> str:
    return f"cloud_{start:%m-%d}_{hours}h_{YEARS[0]}-{YEARS[1]}.npz"


def cloud_missing_message(cfg: Config) -> str:
    return (f"环境因素里的「天气数据 / 天气感知规划」需要各站历史同期逐小时云量，但服务器上没有 {cfg.start_utc[:10]} 起 "
            f"{cfg.days:g} 天对应的云量文件，也连不上外部气象数据源（Open-Meteo）。请在能上网的电脑上运行 "
            "`uv run python scripts/fetch_weather_bundle.py`，把生成的 results/weather/ 放到服务器的发布包里，"
            "或先关闭这两个开关。")


def _online(timeout=4.0) -> bool:
    if os.environ.get("OBSPLAN_WEATHER_OFFLINE", "") not in ("", "0"):
        return False
    try:
        socket.create_connection(("archive-api.open-meteo.com", 443), timeout=timeout).close()
        return True
    except OSError:
        return False


def _utc_dt(dt: datetime) -> datetime:
    return dt.astimezone(timezone.utc) if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def _valid_cloud_array(cloud: np.ndarray, n_stations: int, hours: int) -> bool:
    return (isinstance(cloud, np.ndarray) and cloud.ndim == 3
            and cloud.shape[0] >= 1 and cloud.shape[1] == n_stations and cloud.shape[2] == hours)


def _slice_from_bundle(cfg: Config, hours: int, n_stations: int) -> np.ndarray | None:
    """在随包文件里找覆盖本次规划期的云量（按"月-日"对齐、各年同期），裁出需要的小时。"""
    start = _utc_dt(cfg.start_dt).replace(year=2026)
    for folder in _weather_dirs(cfg):
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob(f"cloud_??-??_*h_{YEARS[0]}-{YEARS[1]}.npz")):
            try:
                _, mm, hh, _ = path.stem.split("_")
                h = int(hh.rstrip("h"))
                f_start = datetime(2026, int(mm[:2]), int(mm[3:5]), tzinfo=timezone.utc)
                offset = int(round((start - f_start).total_seconds() / 3600))
                if offset < 0 or offset + hours > h:
                    continue
                with np.load(path) as z:
                    cloud = z["cloud"]
                    if cloud.ndim != 3 or cloud.shape[1] != n_stations or cloud.shape[2] < offset + hours:
                        LOG.warning("云量文件 %s 形状不匹配：%s", path, getattr(cloud, "shape", None))
                        continue
                    return cloud[:, :, offset:offset + hours].copy()
            except (OSError, ValueError, KeyError, IndexError, zipfile.BadZipFile):
                LOG.warning("云量文件 %s 无法使用", path)
    return None


def load_cloud(cfg: Config, ds) -> np.ndarray:
    """(年数, 站点数, 小时数) 云量（%）。先用随包文件，没有再联网取（取到的会缓存），都不行抛 UserError。
    裁好的数据同时写到 cfg.cache_dir 下 environment.fetch_cloud_history 认的缓存文件，env_report.report 就不用再联网。"""
    hours = int(round(cfg.days * 24))
    n_stations = ds.n_stations
    target = Path(cfg.cache_dir) / _cloud_name(cfg.start_dt, hours)
    if target.exists():
        try:
            with np.load(target) as z:
                cloud = z["cloud"].copy()
            if _valid_cloud_array(cloud, n_stations, hours):
                return cloud
            LOG.warning("缓存云量文件 %s 形状异常 %s，将重建", target, getattr(cloud, "shape", None))
        except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
            LOG.warning("缓存云量文件 %s 损坏（%s），将重建", target, exc)
        target.unlink(missing_ok=True)
    cloud = _slice_from_bundle(cfg, hours, n_stations)
    if cloud is None:
        if not _online():
            raise UserError(cloud_missing_message(cfg))
        from .environment import fetch_cloud_history
        try:
            return fetch_cloud_history(cfg, ds, years=range(YEARS[0], YEARS[1] + 1), verbose=False)
        except Exception as exc:
            raise UserError(cloud_missing_message(cfg) + f"（联网获取失败：{type(exc).__name__}）") from exc
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=target.name + ".", suffix=".tmp", delete=False) as f:
            tmp_path = Path(f.name)
            np.savez_compressed(f, cloud=cloud, years=np.arange(YEARS[0], YEARS[1] + 1))
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
    return cloud


def cell_weight(cfg: Config, cloud: np.ndarray) -> np.ndarray:
    """天气感知规划：(站点, 时间格) 晴空概率（各年同一小时云量 ≤ 30% 的比例）。"""
    from .environment import clear_probability
    return clear_probability(cfg, cloud, CLOUD_THRESHOLD)


def _link_or_copy(src: Path, target: Path, min_bytes: int):
    src_abs = src.resolve()
    if target.resolve() == src_abs:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink() and not target.exists():
        target.unlink(missing_ok=True)
    if target.exists() and target.stat().st_size >= min_bytes:
        return
    try:
        target.symlink_to(src_abs)
        return
    except FileExistsError:
        if target.exists() and target.stat().st_size >= min_bytes:
            return
        target.unlink(missing_ok=True)
        try:
            target.symlink_to(src_abs)
            return
        except FileExistsError:
            if target.exists() and target.stat().st_size >= min_bytes:
                return
    except OSError:
        pass
    tmp_path = None
    try:
        with src_abs.open("rb") as rf, tempfile.NamedTemporaryFile(dir=target.parent, prefix="de421.", suffix=".tmp", delete=False) as wf:
            tmp_path = Path(wf.name)
            shutil.copyfileobj(rf, wf)
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def ensure_ephemeris(cfg: Config):
    """月光规避要用 DE421 星历。规划用的缓存目录是按数据和规则分的子目录，里面没有时从项目缓存里链接一份。"""
    from .validator import DE421_BYTES, _ephemeris_dir
    folder = Path(_ephemeris_dir(cfg)).resolve()
    cache_dir = Path(cfg.cache_dir).resolve()
    src = folder / "de421.bsp"
    target = cache_dir / "de421.bsp"
    if src.exists() and src.stat().st_size >= DE421_BYTES:
        if folder != cache_dir:
            _link_or_copy(src, target, DE421_BYTES)
        return
    try:
        from .ephemeris import ensure_de421
        try:
            folder.mkdir(parents=True, exist_ok=True)
            ensure_de421(folder)
            if folder != cache_dir:
                _link_or_copy(src, target, DE421_BYTES)
            return
        except OSError:
            ensure_de421(cache_dir)
    except Exception as exc:
        raise UserError("「月光影响」需要 DE421 星历文件（约 17 MB），服务器上没有，也下载不了。请把 de421.bsp 放到服务器的缓存目录 "
                        f"（{Path(Config().cache_dir)}），或先关闭「月光影响」。") from exc


# ---------------------------------------------------------------- 报告
def build_report(cfg: Config, ds, sch, env: dict) -> dict:
    """标准结果 vs 考虑环境之后的结果：env_report.report 的输出，加上本次选了哪些因素。
    月光影响没开时不按月光判失败（moon_sep_deg 传 0）；天气数据没开时不算天气（不需要云量）。"""
    from .env_report import report
    weather = bool(env["weather_replay"])
    ensure_ephemeris(cfg)                 # 任务几何（月亮位置）要用星历
    if weather:
        load_cloud(cfg, ds)
    res = report(cfg, ds, sch, moon_sep_deg=float(env["moon_sep_deg"]) if env["moon"] else 0.0,
                 limit_mag=float(env["limiting_mag"]) if env["brightness"] else 99.0, weather=weather)
    factors = {k: bool(env[k]) for k in SWITCHES}
    res["factors"] = factors
    res["options"] = {k: env[k] for k in DEFAULTS}
    res["summary"] = summarize(res, factors)
    return res


def summarize(res: dict, factors: dict) -> dict:
    """结果页直接显示的几行对比：名称、综合指标、覆盖、得分。"""
    nominal = res["nominal"]
    after = res["after_moon_dim"]
    rows = [{"label": "标准结果（不考虑环境）", "tasks": nominal["tasks"], "covered": nominal["covered"],
             "score": nominal["score"], "combined": nominal["combined"]}]
    if factors["moon"] or factors["brightness"]:
        rows.append({"label": "扣除月光 / 太暗目标之后", "tasks": after["tasks"], "covered": after["covered"],
                     "score": after["score"], "combined": after["combined"]})
    if factors["weather_replay"] and "weather_combined_mean" in after:
        rows.append({"label": f"再按 {res['assumptions'].get('weather_years') or 0} 年同期天气取期望",
                     "tasks": None, "covered": after["weather_covered_mean"], "score": after["weather_score_mean"],
                     "combined": after["weather_combined_mean"]})
    return {"rows": rows, "affected_tasks": res["affected_tasks"]}
