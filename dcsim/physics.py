"""物理模型层:处理器频率、温度(带惯性)、功耗与稳态降频解析解。

模型假设(同型号机器,参数差异通过散热能力/风扇退化体现):
  - 频率由三个上界共同决定:负载需求频率、温度降频上限、机柜/机房功耗预算上限。
  - 动态功耗 P_dyn ~= u * (f/f_ref)^3;温度为一阶惯性环节 T(s) = T_in + R*P,
    时间常数 tau = R*C(热容量),离散化为 T_{t+1} = T_ss + (T_t - T_ss)*exp(-dt/tau)。
  - 结温超过 T_JMAX 后线性降频,到 T_HOT 时降到最低保护频率。
"""

from dataclasses import dataclass

import numpy as np

# ---- 处理器频率(GHz) ----
F_TURBO = 3.6    # 睿频上限
F_NOM = 3.0      # 标称频率(服务时间标定基准)
F_MIN = 2.8      # 最低空闲频率(高负载段频率对负载不敏感,贴近真实服务器 DVFS)
F_REF = F_NOM

# ---- 结温阈值(摄氏度) ----
T_JMAX = 85.0    # 开始降频
T_HOT = 95.0     # 降频到底
F_THROT_FLOOR_FRAC = 0.55   # T_HOT 处的频率比例

# ---- 功耗(W) ----
P_IDLE = 70.0
C_DYN = 0.250    # 满载/标称频率下动态功耗系数(kW),动态功耗 = 1000*C_DYN*u*(f/F_REF)^3
                 # 睿频满载整机约 70+250*(3.6/3.0)^3 ≈ 430W,典型机架服务器量级

# ---- 热模型 ----
TAU = 480.0                 # 热时间常数(秒),约 8 分钟
R_BASE = 0.11               # 基准热阻 ℃/W(进风→结风的等效集总热阻)
                            # 满载 502W 时温升约 55℃:冷排稳态≈77℃,热排越过 85℃ 降频线

P99_SLO_MS = 5.0            # 请求 p99 延迟 SLO


@dataclass(frozen=True)
class LoadType:
    name: str
    st_cpu_ms: float     # 标称频率下每请求纯 CPU 处理耗时(ms)
    st_wait_ms: float    # 每请求 IO/等待耗时(ms),与频率无关
    max_density: float   # 非排队因素决定的最大请求密度(req/s)


LOAD_TYPES = {
    "compute": LoadType("compute", 0.320, 0.00, 3000.0),
    "mixed":   LoadType("mixed",   0.180, 0.08, 4000.0),
    "io":      LoadType("io",      0.070, 0.30, 6000.0),
}


# ---------------------------------------------------------------- 频率与功耗
def requested_frequency(util):
    """负载需求频率:占空比 util∈[0,1] 在 F_MIN..F_TURBO 之间线性调频。"""
    u = np.clip(util, 0.0, 1.0)
    return F_MIN + u * (F_TURBO - F_MIN)


def thermal_throttle_fraction(temp):
    """温度降频比例(相对睿频):<=T_JMAX 不降频,>=T_HOT 降到保护比例。"""
    t = np.asarray(temp, dtype=float)
    frac = 1.0 - (t - T_JMAX) / (T_HOT - T_JMAX) * (1.0 - F_THROT_FLOOR_FRAC)
    return np.clip(frac, F_THROT_FLOOR_FRAC, 1.0)


def thermal_freq_cap(temp):
    return thermal_throttle_fraction(temp) * F_TURBO


def power_w(freq_ghz, util):
    """整机功耗(W)= 空闲功耗 + 动态功耗(立方定律)。"""
    u = np.clip(util, 0.0, 1.0)
    return P_IDLE + 1000.0 * C_DYN * u * (freq_ghz / F_REF) ** 3


def power_at_frac(frac):
    """满载时频率比例 frac 对应的整机功耗,供功耗预算反推用。"""
    return power_w(F_TURBO * frac, 1.0)


# ---------------------------------------------------------------- 热惯性
def thermal_step(temp, inlet, power, r_thermal, dt=1.0, tau=TAU):
    """一阶热惯性离散更新。T_ss = 进风温度 + 热阻×功耗。"""
    t_ss = inlet + r_thermal * power
    alpha = float(np.exp(-dt / tau))
    return t_ss + (temp - t_ss) * alpha


def time_to_threshold(temp0, inlet, power, r_thermal, threshold=T_JMAX, tau=TAU):
    """恒定负载/频率下,从 temp0 升到 threshold 的时间(秒);达不到返回 +inf。"""
    t_ss = inlet + r_thermal * power
    if t_ss <= threshold + 1e-9:
        return np.inf
    return -tau * np.log((t_ss - threshold) / (t_ss - temp0))


# ---------------------------------------------------------------- 稳态解析解
def _solve_steady_scalar(inlet, r_thermal, cap_freq, util):
    """求单机热-频稳态的稳定固定点(二分法)。

    g(f) = 温度降频上界(f);稳态频率 f* = min(f_req, cap, g(f*))。
    先检查无降频点是否成立,否则在降频区间二分求稳定交点。
    """
    f_req = requested_frequency(util)
    f_cap = min(f_req, float(cap_freq))
    p_unc = power_w(f_cap, util)
    t_unc = inlet + r_thermal * p_unc
    if t_unc <= T_JMAX:
        return f_cap, t_unc, p_unc, False, cap_freq < f_req - 1e-9

    # 已进入降频区:在 [F_MIN, min(f_cap, f_at_TJMAX)] 内二分 g(f)=f
    f_hi = min(f_cap, float(thermal_freq_cap(T_JMAX)))
    f_lo = F_TURBO * F_THROT_FLOOR_FRAC
    for _ in range(40):
        f_mid = 0.5 * (f_lo + f_hi)
        t_mid = inlet + r_thermal * power_w(f_mid, util)
        g = float(thermal_freq_cap(t_mid))
        if g > f_mid:          # 交点在更高频处
            f_lo = f_mid
        else:
            f_hi = f_mid
    f_star = 0.5 * (f_lo + f_hi)
    f_star = min(f_star, f_cap)
    t_star = inlet + r_thermal * power_w(f_star, util)
    p_star = power_w(f_star, util)
    power_limited = cap_freq < f_req - 1e-9 and f_star >= f_cap - 1e-6
    return f_star, t_star, p_star, True, power_limited


def steady_state(inlet, r_thermal, cap_freq=np.inf, util=1.0):
    """求单台机器在恒定负载下的稳态。cap_freq 为功耗预算频率上界(GHz)。"""
    f, t, p, th_lim, pw_lim = _solve_steady_scalar(
        float(inlet), float(r_thermal), float(cap_freq), util)
    return {"f_ghz": f, "temp_c": t, "power_w": p,
            "thermal_limited": th_lim, "power_limited": bool(pw_lim)}


def steady_state_batch(inlet, r_thermal, cap_freq, util=1.0):
    """向量化稳态求解,入参均可为等长数组。"""
    inlet = np.asarray(inlet, dtype=float)
    r = np.asarray(r_thermal, dtype=float)
    cap = np.asarray(cap_freq, dtype=float)
    n = len(inlet)
    f_req = requested_frequency(util)
    f_cap = np.minimum(f_req, cap)
    p_unc = power_w(f_cap, util)
    t_unc = inlet + r * p_unc

    f_star = f_cap.copy()
    th_mask = t_unc > T_JMAX
    if th_mask.any():
        f_hi = np.minimum(f_cap[th_mask], thermal_freq_cap(T_JMAX))
        f_lo = np.full(f_hi.shape, F_TURBO * F_THROT_FLOOR_FRAC)
        ii = np.flatnonzero(th_mask)
        for _ in range(40):
            f_mid = 0.5 * (f_lo + f_hi)
            t_mid = inlet[ii] + r[ii] * power_w(f_mid, util)
            g = thermal_freq_cap(t_mid)
            up = g > f_mid
            f_lo = np.where(up, f_mid, f_lo)
            f_hi = np.where(up, f_hi, f_mid)
        f_star[ii] = np.minimum(0.5 * (f_lo + f_hi), f_cap[ii])

    t_star = inlet + r * power_w(f_star, util)
    p_star = power_w(f_star, util)
    thermal_limited = th_mask
    power_limited = (cap < f_req - 1e-9) & (f_star >= f_cap - 1e-6)
    return {"f_ghz": f_star, "temp_c": t_star, "power_w": p_star,
            "thermal_limited": thermal_limited, "power_limited": power_limited}


# ---------------------------------------------------------------- 容量
def service_time_ms(freq_ghz, load_type):
    """有效平均服务时间(ms)= CPU 部分(反比于频率)+ 等待部分(固定)。"""
    lt = LOAD_TYPES[load_type] if isinstance(load_type, str) else load_type
    return lt.st_cpu_ms * (F_REF / freq_ghz) + lt.st_wait_ms


def capacity_reqps(freq_ghz, load_type, slo_ms=P99_SLO_MS):
    """满足 p99 SLO 的单机容量(req/s)。

    M/M/1 系统中总耗时服从指数分布,p99 = st/(1-rho) => rho_max = 1 - st/slo,
    容量 = rho_max / st,再受最大请求密度约束。
    """
    st_s = service_time_ms(freq_ghz, load_type) / 1000.0
    slo_s = slo_ms / 1000.0
    if st_s >= slo_s:
        return 0.0
    rho_max = 1.0 - st_s / slo_s
    lt = LOAD_TYPES[load_type] if isinstance(load_type, str) else load_type
    return float(min(rho_max / st_s, lt.max_density))
