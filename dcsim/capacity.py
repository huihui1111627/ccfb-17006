"""校正后的单机容量模型、机器测算与流量加权分配(任务4)。

naive 模型:全机队按压测得到的同一个数(冷排睿频容量)计算。
校正模型:逐机解析稳态 —— 进风温度×热阻决定热降频,机柜功耗上限决定频率预算,
         二者取小后按负载类型换算为满足 p99 SLO 的容量。
"""

import numpy as np

from .physics import (C_DYN, F_REF, LOAD_TYPES, P_IDLE, capacity_reqps,
                      steady_state_batch)


def rack_power_freq_cap(dc):
    """满载时机柜功耗预算折算的单机频率上界(GHz)。同型号机器满载时均分机柜预算。"""
    n = dc.n_servers
    member_count = dc.rack_membership.sum(axis=1).astype(float)      # (R,)
    per_server_cap_w = dc.rack_caps / member_count                   # inf 机柜保持 inf
    cap_w = per_server_cap_w[dc.rack_of_server]
    # P = P_idle + 1000*C*u*(f/Fref)^3,满载 u=1
    dyn = np.maximum(cap_w - P_IDLE, 0.0)
    fcap = F_REF * (dyn / (1000.0 * C_DYN)) ** (1 / 3)
    fcap[~np.isfinite(cap_w)] = np.inf
    # 机房总功耗上限的额外约束(满载时按整机房均摊)
    dc_per = dc.dc_power_cap_w / n
    fcap_dc = F_REF * (max(dc_per - P_IDLE, 0.0) / (1000.0 * C_DYN)) ** (1 / 3)
    return np.minimum(fcap, fcap_dc)


def per_machine_capacity(dc, load_types, inlet=None):
    """逐机校正容量。返回 dict:频率/温度/功耗/容量/受限原因。"""
    if inlet is None:
        inlet = dc.inlet_base
    fcap = rack_power_freq_cap(dc)
    ss = steady_state_batch(inlet, dc.r_thermal, fcap, util=1.0)
    caps = np.array([
        capacity_reqps(f, lt) for f, lt in zip(ss["f_ghz"], load_types)])
    reason = np.full(dc.n_servers, "ok", dtype=object)
    reason[ss["thermal_limited"]] = "thermal"
    reason[ss["power_limited"]] = "power"
    both = ss["thermal_limited"] & ss["power_limited"]
    reason[both] = "thermal+power"
    return {
        "cap_reqps": caps,
        "freq_ghz": ss["f_ghz"],
        "temp_c": ss["temp_c"],
        "power_w": ss["power_w"],
        "reason": reason,
        "naive_cap_reqps": _naive_caps(load_types),
    }


def _naive_caps(load_types):
    """事故模型:所有机器按冷排睿频稳态(进风 22℃、基准热阻、无限电)的容量。"""
    from .physics import R_BASE, steady_state
    base = steady_state(22.0, R_BASE, np.inf)
    return np.array([capacity_reqps(base["f_ghz"], lt) for lt in load_types])


def fleet_size(total_traffic_reqps, caps, target_util=0.75):
    """按单机容量与目标利用率测算所需机器数;返回 (台数, 排序后的选用索引)。"""
    order = np.argsort(-caps)                  # 容量大的优先使用
    effective = caps[order] * target_util
    cum = np.cumsum(effective)
    need = int(np.searchsorted(cum, total_traffic_reqps) + 1)
    need = min(need, len(caps))
    return need, order[:need]


def traffic_weights(caps, target_util=0.75):
    """加权分流权重:容量越大权重越高,易降频机器少分;归一化后总和为 1。"""
    w = np.maximum(caps, 1.0) * target_util
    return w / w.sum()


def compare_models(dc, load_types, total_traffic_reqps, target_util=0.75):
    """naive 模型 vs 校正模型的机器测算与预期余量对比。"""
    m = per_machine_capacity(dc, load_types)
    naive_caps = m["naive_cap_reqps"]
    n_naive, _ = fleet_size(total_traffic_reqps, naive_caps, target_util)
    n_corr, picked = fleet_size(total_traffic_reqps, m["cap_reqps"], target_util)
    # 用 naive 台数在真实容量下会承担多少过载
    if n_naive <= len(m["cap_reqps"]):
        top = np.sort(m["cap_reqps"])[::-1][:n_naive]
        headroom = (top.sum() * target_util) / total_traffic_reqps
    else:
        headroom = np.nan
    return {
        "machines_naive": n_naive,
        "machines_corrected": n_corr,
        "naive_plan_headroom_ratio": round(float(headroom), 3),
        "cap_ratio_min": round(float(m["cap_reqps"].min() / naive_caps.min()), 3),
        "cap_ratio_median": round(float(np.median(m["cap_reqps"]) /
                                        np.median(naive_caps)), 3),
        "picked_idx": picked,
        "model": m,
    }
