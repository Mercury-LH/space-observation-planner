"""加分项：环境因素（月光、目标亮度、天气）的合理性测试。云量读取缓存或随包数据，星历在首次使用时下载。

- 月光天空亮度模型与公开实现的已知值一致、各物理量单调；
- 月亮位置、月距、月相角与 Skyfield + DE421 独立计算一致；
- 晴空概率与各站已知气候一致（沙漠站高、赤道雨林站低）；
- 小子集端到端：规划时考虑物理判据后，被判"看不见"的任务明显减少。
"""
from pathlib import Path

import numpy as np
import pytest

from obsplan import env_report, lagrange
from obsplan.skybright import (SkyParams, airmass_ks, airmass_ky, dark_sky_nl, limiting_mag, mag_to_nl, moon_sky_nl,
                               nl_to_mag, sep_for_loss, target_mag)


# ---------------- 月光：Krisciunas & Schaefer (1991) ----------------

def test_ks_known_value():
    """与 specsim（DESI 光谱仿真包）文档里 krisciunas_schaefer 的示例一致（纯月光散射分量 B_moon，不含无月夜空）：
    观测天顶距 20°、月亮天顶距 70°、月距 50°、月相 0.25（月相角 45°）、消光 0.15 → 19.855 星等/角秒²。"""
    b = moon_sky_nl(20.0, 70.0, 50.0, 45.0, k=0.15)
    assert float(nl_to_mag(b)) == pytest.approx(19.855, abs=0.002)


def test_ks_monotonic():
    seps = np.linspace(10, 90, 50)
    b = moon_sky_nl(40.0, 40.0, seps, 30.0)
    assert np.all(np.diff(b) < 0)                                     # 离月亮越远越暗（10°–90°）
    alphas = np.linspace(0, 150, 30)
    assert np.all(np.diff(moon_sky_nl(40.0, 40.0, 40.0, alphas)) < 0)  # 月相越亏越暗
    zm = np.linspace(20, 85, 20)
    assert np.all(np.diff(moon_sky_nl(40.0, zm, 40.0, 30.0)) < 0)     # 月亮越低越暗（月光穿过更多大气）
    assert moon_sky_nl(40.0, 95.0, 40.0, 0.0) == 0.0                  # 月亮在地平线以下：没有月光


def test_full_moon_sky_order_of_magnitude():
    """满月时离月亮 30°–90° 的天空约 17–19 星等/角秒²，比无月夜空（约 21）亮 2–4 等，是常见的观测经验量级。"""
    p = SkyParams()
    for sep in (30.0, 60.0, 90.0):
        v = float(nl_to_mag(moon_sky_nl(30.0, 40.0, sep, 0.0, p.k_ext) + dark_sky_nl(30.0, p.v_dark, p.k_ext)))
        assert 16.5 < v < 19.5


def test_airmass_and_conversion():
    assert airmass_ks(0.0) == pytest.approx(1.0)
    assert airmass_ks(90.0) == pytest.approx(5.0)
    assert airmass_ky(0.0) == pytest.approx(1.0, abs=1e-3)              # Kasten & Young (1989)：天顶 1，
    assert airmass_ky(80.0) == pytest.approx(5.6, abs=0.1)              # 天顶距 80°（赛题仰角下限 10°）约 5.6，
    assert 37 < airmass_ky(90.0) < 39                                   # 地平线约 38
    assert float(nl_to_mag(mag_to_nl(21.3))) == pytest.approx(21.3)
    assert dark_sky_nl(60.0) > dark_sky_nl(0.0)                         # 无月夜空越靠近地平线越亮


def test_limiting_mag_definition_and_moon_loss():
    p = SkyParams()
    assert float(limiting_mag(0.0, 0.0, p)) == pytest.approx(p.m_lim0)   # 定义：天顶、无月 = m_lim0
    assert float(limiting_mag(60.0, 0.0, p)) < p.m_lim0                  # 低仰角背景更亮、消光更多
    # 背景亮 10 倍，极限星等损失 1.25 等（背景主导的点源）
    b10 = 9 * dark_sky_nl(0.0, p.v_dark, p.k_ext)
    assert float(limiting_mag(0.0, b10, p)) == pytest.approx(p.m_lim0 - 1.25, abs=1e-6)
    # 近满月（月相角 20°）时整个天空都亮了：30° 处损失 1–2 等，90° 处也有约 0.9 等，两者只差零点几等——
    # 损失随月距平滑变化，"30° 以内全不行、以外全行"没有物理上的分界
    loss = [float(limiting_mag(45.0, 0.0, p) - limiting_mag(45.0, moon_sky_nl(45.0, 45.0, s, 20.0, p.k_ext), p))
            for s in (30.0, 90.0)]
    assert 1.0 < loss[0] < 2.0 and 0.5 < loss[1] < loss[0] and loss[0] - loss[1] < 1.0
    assert sep_for_loss(2.0, 45.0, 45.0, 20.0, p) < 10.0                # 损失 2 等以上只在离月亮 10° 以内


def test_min_moon_separation_hard_limit():
    """离月亮 < min_moon_sep_deg（默认 10°）且月亮在地平线以上：无论目标多亮都判看不见；月亮落下后不受限。"""
    p = SkyParams()
    g = {"z_obs": np.array([40.0, 40.0, 40.0]), "range_km": np.array([600.0] * 3), "phase_deg": np.array([60.0] * 3),
         "z_moon": np.array([45.0, 45.0, 95.0]), "sep_deg": np.array([5.0, 15.0, 5.0]), "alpha_deg": np.array([20.0] * 3)}
    mg, mg0 = env_report._margin(g, p)
    assert mg[0] < 0 < mg[1] and mg[2] > 0 and (mg0 > 0).all()


def test_target_mag_model():
    m = target_mag(np.array([1000.0, 10000.0, 1000.0, 1000.0]), np.array([90.0, 90.0, 0.0, 150.0]), 6.0)
    assert m[0] == pytest.approx(6.0)
    assert m[1] == pytest.approx(11.0)
    assert m[2] < m[0] < m[3]
    assert m[2] == pytest.approx(6.0 - 2.5 * np.log10(np.pi))        # 满相比半相亮 2.5·lg π ≈ 1.24 等
    # 与原来 env_report.magnitude 完全一致
    assert np.allclose(m, env_report.magnitude(np.array([1000.0, 10000.0, 1000.0, 1000.0]),
                                               np.array([90.0, 90.0, 0.0, 150.0]), 6.0))


# ---------------- 几何量与 Skyfield + DE421 对照 ----------------

def test_geometry_matches_skyfield(cfg, ds):
    from skyfield import almanac
    from skyfield.api import EarthSatellite, wgs84
    from obsplan.validator import _ephemeris_dir, _sky
    ts, eph = _sky(_ephemeris_dir(cfg))
    rng = np.random.default_rng(3)
    n = 12
    tg = rng.integers(0, ds.n_targets, n)
    st = rng.integers(0, ds.n_stations, n)
    sec = rng.uniform(0, cfg.days * 86400, n).round()
    g = env_report.sample_geometry(cfg, ds, st, tg, sec)
    s0 = cfg.start_dt
    t = ts.utc(s0.year, s0.month, s0.day, 0, 0, sec)
    illum = almanac.fraction_illuminated(eph, "moon", t)
    assert np.allclose((1 + np.cos(np.radians(g["alpha_deg"]))) / 2, illum, atol=0.01)   # 月面照亮比例
    for i in range(n):
        site = wgs84.latlon(ds.st_lat[st[i]], ds.st_lon[st[i]], elevation_m=ds.st_alt_m[st[i]])
        moon = (eph["earth"] + site).at(t[i]).observe(eph["moon"]).apparent()
        assert g["z_moon"][i] == pytest.approx(90.0 - moon.altaz()[0].degrees, abs=0.05)   # 月亮天顶距
        sat = EarthSatellite(ds.line1[tg[i]], ds.line2[tg[i]], ts=ts)
        topo = (sat - site).at(t[i])
        assert g["range_km"][i] == pytest.approx(topo.distance().km, rel=2e-3)
        assert g["z_obs"][i] == pytest.approx(90.0 - topo.altaz()[0].degrees, abs=0.05)
        sep = topo.separation_from(moon).degrees
        assert g["sep_deg"][i] == pytest.approx(sep, abs=0.1)                               # 目标离月亮的角距
        # 卫星相位角（太阳—卫星—测站夹角）独立对照
        sun_from_sat = (eph["sun"] - (eph["earth"] + sat)).at(t[i])
        site_from_sat = ((eph["earth"] + site) - (eph["earth"] + sat)).at(t[i])
        phase_sf = sun_from_sat.separation_from(site_from_sat).degrees
        assert g["phase_deg"][i] == pytest.approx(phase_sf, abs=0.2)                        # 太阳平行光近似精度 < 0.2°


def test_planning_period_is_bright_moon(cfg):
    """规划期紧接满月（2026-07-29）：7/31 月面照亮 > 90%，8/6 降到 30%–60%。"""
    _, _, a = env_report._sun_moon(cfg, np.array([12 * 3600.0, 6.5 * 86400]))
    f = (1 + np.cos(np.radians(a))) / 2
    assert f[0] > 0.9 and 0.3 < f[1] < 0.6


# ---------------- 天气 ----------------

def _cloud_cache(cfg):
    p = Path(cfg.cache_dir) / f"cloud_{cfg.start_utc[5:10]}_{int(round(cfg.days * 24))}h_2016-2025.npz"
    if not p.exists():
        from obsplan.env_options import BUNDLE_DIR
        p = BUNDLE_DIR / p.name
    return np.load(p)["cloud"]


def test_clear_probability_matches_climate(cfg, ds):
    """各站晴空概率与已知气候一致：撒哈拉（1 号）、马达加斯加南部（3 号）8 月是旱季，晴空 > 60%；
    新几内亚（7 号，赤道雨林）与火地岛（8 号，南半球冬季的西风带）< 15%。"""
    from obsplan.environment import clear_probability
    cloud = _cloud_cache(cfg)
    assert cloud.shape == (10, ds.n_stations, int(cfg.days * 24)) and not np.isnan(cloud).any()
    q = clear_probability(cfg, cloud, 30.0).mean(axis=1)
    assert q[0] > 0.6 and q[2] > 0.6
    assert q[6] < 0.15 and q[7] < 0.15
    assert np.all(clear_probability(cfg, cloud, 50.0) >= clear_probability(cfg, cloud, 30.0))   # 阈值放宽，晴空只多不少


def test_evaluate_under_weather_hour_boundary(cfg, ds):
    """恰好在整点结束的任务（如 3480–3600s）只归属第 0 小时，不误算第 1 小时。"""
    from obsplan.environment import evaluate_under_weather
    from obsplan.schedule import Schedule
    hours = int(round(cfg.days * 24))
    cloud = np.full((1, ds.n_stations, hours), 100.0)
    cloud[0, 0, 0] = 10.0                                                                    # 仅第 0 小时晴，第 1 小时阴
    sch_exact = Schedule(np.array([0]), np.array([0]), np.array([3480]), np.array([120]))    # [3480, 3600)
    sch_cross = Schedule(np.array([0]), np.array([0]), np.array([3481]), np.array([120]))    # 跨到 3601s
    assert evaluate_under_weather(cfg, ds, sch_exact, cloud, 30.0)["coverage_mean"] == 1.0
    assert evaluate_under_weather(cfg, ds, sch_cross, cloud, 30.0)["coverage_mean"] == 0.0


def test_photometric_windows_boundaries(cfg, ds, monkeypatch):
    """验证 photometric_windows 连续段切分：端点均被检查、恰好 min_cells 保留、少一格丢弃、cut_lo/cut_hi 正确标记。"""
    from obsplan.visibility import Windows
    # 构造 2 个窗口：w0 长度 10 格（节点 0..10，11 个节点），w1 长度 5 格（节点 20..25，6 个节点）
    w = Windows(np.array([0, 0], np.int16), np.array([0, 1], np.int32),
                np.array([0, 20], np.int32), np.array([10, 25], np.int32),
                np.ones((30, ds.n_stations), bool), 30, 0)
    # w0: 节点 0..4 (5 节点 = 4 格 = min_cells，保留，cut_lo=False, cut_hi=True), 节点 5 坏, 节点 6..9 (4 节点 = 3 格 < 4，丢弃), 节点 10 坏
    # w1: 节点 20 坏, 节点 21..25 (5 节点 = 4 格 = min_cells，保留，cut_lo=True, cut_hi=False)
    fake_ok = np.array([1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 0,
                        0, 1, 1, 1, 1, 1], dtype=bool)
    monkeypatch.setattr(env_report, "_photometric_chunk", lambda args: fake_ok)
    monkeypatch.setattr(env_report, "_sun_moon", lambda c, g: (np.zeros((len(g), 3)), np.zeros((len(g), 3)), np.zeros(len(g))))
    w2 = env_report.photometric_windows(cfg, ds, w, SkyParams(), workers=1)
    assert len(w2.k0) == 2
    assert (w2.k0.tolist(), w2.k1.tolist()) == ([0, 21], [4, 25])
    assert (w2.cut_lo.tolist(), w2.cut_hi.tolist()) == ([False, True], [True, False])


# ---------------- 小子集端到端 ----------------

def test_end_to_end_photometric_planning(cfg, ds, sub):
    """10% 目标 × 3 个站：标准计划里有一部分任务按物理判据看不见；把看不见的格切掉后再规划，受影响任务大幅减少。"""
    from obsplan.problem import Problem
    p = SkyParams()
    sch0, _ = lagrange.solve(sub, iters=25, verbose=False, local_search=False)
    w2 = env_report.photometric_windows(cfg, ds, sub.win, p, workers=1)
    assert w2.stats["cells_bad"] > 0
    pb2 = Problem.build(cfg, ds, w2)
    sch1, _ = lagrange.solve(pb2, iters=25, verbose=False, local_search=False)
    a0 = env_report.task_photometry(cfg, ds, sch0, p)
    a1 = env_report.task_photometry(cfg, ds, sch1, p)
    bad0 = int((a0["fail_moon"] | a0["fail_dim"]).sum())
    bad1 = int((a1["fail_moon"] | a1["fail_dim"]).sum())
    assert bad0 > 0
    assert bad1 <= max(2, bad0 // 10)            # 30 秒格点与 10 秒采样的差别只留下极少数边界任务
