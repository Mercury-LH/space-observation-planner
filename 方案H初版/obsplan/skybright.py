"""加分项：有物理依据的月光与目标亮度判据（替代"离月亮 < 30° 就算失败"的固定阈值）。

思路：光学望远镜能不能看到一颗卫星，取决于"目标有多亮"和"天空背景有多亮"。
- 天空背景 = 无月夜空 + 月光散射。月光散射用 Krisciunas & Schaefer (1991, PASP 103, 1033) 的模型：
  B_moon = f(ρ) · I* · 10^(−0.4·k·X(Zm)) · [1 − 10^(−0.4·k·X(Z))]           （nL，纳朗伯）
  f(ρ) = 10^5.36·(1.06 + cos²ρ) + 10^(6.15 − ρ/40)                          （ρ：目标离月亮的角距，度）
  K&S 的实测覆盖 ρ ≥ 10°；ρ < 10° 处米氏散射项按 K&S eq. (20) 的 6.2×10⁷·ρ⁻² 给出，
  规划与评估同时对月亮在地平线以上且 ρ < min_moon_sep_deg（默认 10°）的区域设硬禁区（杂散光与月面遮挡）。
  I* = 10^(−0.4·(V_moon + 16.57))，V_moon = −12.73 + 0.026|α| + 4e−9·α⁴       （α：月相角，0 = 满月）
  X(Z) = (1 − 0.96·sin²Z)^(−1/2)                                              （散射路径的大气质量）
  无月夜空随天顶距变亮：B_dark(Z) = B_zen · 10^(−0.4·k·(X−1)) · X（同文 eq. 2）。
  nL 与 V 波段面亮度（星等/角秒²）互换：B = 34.08·exp(20.7233 − 0.92104·V)（Garstang 1986，K&S 文中所用）。
- 极限星等：背景主导时点源的信噪比 ∝ F/√B，背景变亮 ΔB 倍，同样信噪比能看到的极限星等变亮 1.25·log10(ΔB) 等
  （标准 CCD 方程的背景主导极限）。目标光还要穿过大气，消光 k·X 星等。
- 判据：目标在大气外的视星等 m 满足  m + k·(X(Z) − 1) ≤ m_lim0 − 1.25·log10(B_sky(Z) / B_dark(0))，
  m_lim0 是"天顶、无月"时的极限星等（默认 15 等）。月亮在地平线以下时 B_moon = 0。
  目标光的消光用标准的光学大气质量（Kasten & Young 1989，地平线约 38），不用 K&S 的散射大气质量（那是散射层的路径因子，地平线 5）。

所有函数都是 numpy 向量化的纯函数，不联网、不读文件，便于测试。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class SkyParams:
    """判据参数。默认值的依据见 docs/环境因素验证与改进.md。"""
    m_lim0: float = 15.0        # 天顶、无月时的极限星等（小口径光电望远镜的典型量级）
    m_std: float = 6.0          # 目标"标准星等"：1000 km、相位角 90° 时的视星等（漫反射球）
    k_ext: float = 0.172        # V 波段大气消光系数（星等/大气质量），K&S 1991 Mauna Kea 的值
    v_dark: float = 21.0        # 天顶无月夜空亮度（V 星等/角秒²）：好台址 21.5–22，一般乡村台址约 21
    margin_mag: float = 0.0     # 规划时多留的余量（星等）
    min_moon_sep_deg: float = 10.0   # 离月亮的最小角距（月亮在地平线以上时）：杂散光与月面遮挡，K&S 模型不适用的区域

    def to_dict(self) -> dict:
        return asdict(self)


def airmass_ks(z_deg) -> np.ndarray:
    """K&S eq. 3 的散射大气质量（天顶 1，地平线约 5）。"""
    s = np.sin(np.radians(np.clip(z_deg, 0.0, 90.0)))
    return 1.0 / np.sqrt(1.0 - 0.96 * s * s)


def airmass_ky(z_deg) -> np.ndarray:
    """Kasten & Young (1989) 光学大气质量（天顶 1，天顶距 80° 约 5.6，地平线约 38），用于目标光的消光。"""
    z = np.clip(np.asarray(z_deg, float), 0.0, 90.0)
    return 1.0 / (np.cos(np.radians(z)) + 0.50572 * (96.07995 - z) ** -1.6364)


def nl_to_mag(b_nl) -> np.ndarray:
    """纳朗伯 → V 波段面亮度（星等/角秒²）。"""
    return (20.7233 - np.log(np.maximum(b_nl, 1e-30) / 34.08)) / 0.92104


def mag_to_nl(v) -> np.ndarray:
    return 34.08 * np.exp(20.7233 - 0.92104 * np.asarray(v, float))


def moon_v_mag(alpha_deg) -> np.ndarray:
    """月亮的 V 星等随月相角的变化（K&S eq. 9；0° 为满月 −12.73 等）。"""
    a = np.abs(np.asarray(alpha_deg, float))
    return -12.73 + 0.026 * a + 4e-9 * a ** 4


def moon_sky_nl(z_obs_deg, z_moon_deg, sep_deg, alpha_deg, k: float = 0.172) -> np.ndarray:
    """月光散射造成的天空亮度（nL，K&S eq. 15/21）。月亮在地平线以下（Zm ≥ 90°）时为 0。"""
    z_obs = np.asarray(z_obs_deg, float)
    zm = np.asarray(z_moon_deg, float)
    rho = np.clip(np.asarray(sep_deg, float), 0.0, 180.0)
    istar = 10.0 ** (-0.4 * (moon_v_mag(alpha_deg) + 16.57))
    r = np.radians(rho)
    f_rayleigh = 10.0 ** 5.36 * (1.06 + np.cos(r) ** 2)
    f_mie = np.where(rho >= 10.0, 10.0 ** (6.15 - rho / 40.0), 6.2e7 / np.maximum(rho, 0.25) ** 2)   # K&S eq. 20/21
    f = f_rayleigh + f_mie
    b = f * istar * 10.0 ** (-0.4 * k * airmass_ks(zm)) * (1.0 - 10.0 ** (-0.4 * k * airmass_ks(z_obs)))
    return np.where(zm < 90.0, b, 0.0)


def dark_sky_nl(z_obs_deg, v_zenith: float = 21.0, k: float = 0.172) -> np.ndarray:
    """无月夜空亮度随天顶距的变化（K&S eq. 2）。"""
    x = airmass_ks(z_obs_deg)
    return mag_to_nl(v_zenith) * 10.0 ** (-0.4 * k * (x - 1.0)) * x


def limiting_mag(z_obs_deg, b_moon_nl, p: SkyParams = SkyParams()) -> np.ndarray:
    """该方向、该天空背景下，大气外视星等的极限（已扣除目标光的大气消光）。"""
    b_sky = dark_sky_nl(z_obs_deg, p.v_dark, p.k_ext) + np.asarray(b_moon_nl, float)
    loss_bg = 1.25 * np.log10(b_sky / mag_to_nl(p.v_dark))
    loss_ext = p.k_ext * (airmass_ky(z_obs_deg) - airmass_ky(0.0))
    return p.m_lim0 - loss_bg - loss_ext


def target_mag(range_km, phase_deg, m_std: float = 6.0) -> np.ndarray:
    """漫反射（朗伯）球的视星等：m_std 是 1000 km、相位角 90° 时的星等（卫星"标准星等"的通行定义）。
    朗伯球相位函数 ∝ sinφ + (π − φ)cosφ，在 90° 时为 1。与 env_report.magnitude 相同。
    注：179.9° 截断与 1e-6 通量下限仅为数值保护，避免近 180° 时取 log(0)，不代表物理亮度下限。"""
    ph = np.radians(np.clip(phase_deg, 0.0, 179.9))
    f = np.sin(ph) + (np.pi - ph) * np.cos(ph)
    return m_std + 5.0 * np.log10(np.maximum(range_km, 1.0) / 1000.0) - 2.5 * np.log10(np.maximum(f, 1e-6))


def visibility_margin(z_obs_deg, range_km, phase_deg, z_moon_deg, sep_deg, alpha_deg,
                      p: SkyParams = SkyParams()) -> np.ndarray:
    """极限星等 − 目标视星等（星等）。≥ margin_mag 表示看得见。"""
    b_moon = moon_sky_nl(z_obs_deg, z_moon_deg, sep_deg, alpha_deg, p.k_ext)
    return limiting_mag(z_obs_deg, b_moon, p) - target_mag(range_km, phase_deg, p.m_std)


def sep_for_loss(loss_mag: float, z_obs_deg: float, z_moon_deg: float, alpha_deg: float,
                 p: SkyParams = SkyParams()) -> float:
    """极限星等因月光损失 loss_mag 等时对应的月距（度，只在 0.5°–90° 内找：90° 以外瑞利散射又略有回升）。"""
    seps = np.linspace(0.5, 90.0, 1791)
    b = moon_sky_nl(z_obs_deg, z_moon_deg, seps, alpha_deg, p.k_ext)
    loss = limiting_mag(z_obs_deg, b, p) - limiting_mag(z_obs_deg, 0.0, p)
    ok = np.nonzero(-loss <= loss_mag)[0]
    return float(seps[ok[0]]) if len(ok) else float("nan")
