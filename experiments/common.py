"""实验公共工具。"""
import os

import numpy as np

from dcsim.physics import capacity_reqps, steady_state, time_to_threshold, power_w, F_TURBO
from dcsim.topology import build_datacenter, assign_load_types

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
os.makedirs(OUT, exist_ok=True)


def build_world(seed=42):
    dc = build_datacenter(seed=seed)
    lt = assign_load_types(dc)
    return dc, lt


def sim_capacity_from_freq(freq, load_types):
    """用模拟实测频率按 SLO 公式折算单机容量(与解析模型同口径)。"""
    return np.array([capacity_reqps(f, t) for f, t in zip(freq, load_types)])


def first_throttle_time(result, server_ids=None):
    """逐台首次进入降频的时间(秒),未降频为 nan。"""
    n = result.n_servers
    first = np.full(n, np.nan)
    for k, tm in enumerate(result.times):
        hit = np.isnan(first) & (result.reason[k] != 0)
        first[hit] = tm
    if server_ids is not None:
        first = first[server_ids]
    return first


def analytic_throttle_onset(dc, server_ids, cap_freq):
    """解析预测:满载下首次触及 85℃ 降频线的时间(秒);功耗限电为 0(立即)。"""
    out = np.full(len(server_ids), np.nan)
    for j, i in enumerate(server_ids):
        cf = cap_freq[i]
        if np.isfinite(cf) and cf < F_TURBO - 1e-6:
            out[j] = 0.0
            continue
        inlet = dc.inlet_base[i]
        # 热降频前机器可跑睿频,以睿频满载功率作为恒定加热功率(与模拟一致)
        p = power_w(F_TURBO, 1.0)
        t_ss = inlet + dc.r_thermal[i] * p
        if t_ss <= 85.0:
            out[j] = np.inf
        else:
            out[j] = time_to_threshold(inlet, inlet, p, dc.r_thermal[i])
    return out
