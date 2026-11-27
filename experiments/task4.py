"""任务4:按位置与功耗上限给出逐机容量,重算大促机器数,加权分流并真实验证。

验证方式:同一总流量下对比两种分流
  naive   - 所有机器按同一个压测容量平均分(事故做法)
  weighted- 按校正容量加权,易降频机器少分
对比超时率、p99 达标率与热/功耗降频机器数。
"""
import json
import os

import numpy as np

from dcsim.capacity import (compare_models, fleet_size, per_machine_capacity,
                            traffic_weights)
from dcsim.engine import Engine

from .common import OUT, build_world

DURATION = 14400       # 4 小时,覆盖一次完整高峰与热惯性发展
TARGET_UTIL = 0.75


def _diurnal_profile(T, total_reqps_fraction):
    """归一化昼夜流量曲线(均值为 1)。"""
    t = np.arange(T)
    base = 0.75 + 0.25 * np.sin(2 * np.pi * (t - 5000) / 18000)
    peak = 0.9 * np.exp(-((t - T * 0.55) / 1800) ** 2)
    curve = base + peak
    return curve / curve.mean() * total_reqps_fraction


def run(total_traffic_reqps=360_000):
    dc, lt = build_world()
    n = dc.n_servers
    model = per_machine_capacity(dc, lt)
    comparison = compare_models(dc, lt, total_traffic_reqps, TARGET_UTIL)

    # ---- 逐机容量明细(按容量升序取最差 15 台) ----
    order_worst = np.argsort(model["cap_reqps"])
    worst = [{
        "server": dc.servers[i].name,
        "row": int(dc.row_of_server[i]) + 1,
        "inlet_c": round(float(dc.inlet_base[i]), 1),
        "rack_capped_w": (None if not np.isfinite(dc.rack_caps[dc.rack_of_server[i]])
                          else float(dc.rack_caps[dc.rack_of_server[i]])),
        "fan_degraded": bool(dc.servers[i].fan_degraded),
        "load_type": str(lt[i]),
        "cap_reqps": round(float(model["cap_reqps"][i])),
        "naive_cap_reqps": round(float(model["naive_cap_reqps"][i])),
        "cap_ratio": round(float(
            model["cap_reqps"][i] / model["naive_cap_reqps"][i]), 3),
        "limit_reason": str(model["reason"][i]),
        "steady_freq_ghz": round(float(model["freq_ghz"][i]), 2),
        "steady_temp_c": round(float(model["temp_c"][i]), 1),
    } for i in order_worst[:15]]

    # ---- 两种分流方案的真实模拟 ----
    curve = _diurnal_profile(DURATION, total_traffic_reqps)
    w_equal = np.full(n, 1.0 / n)
    w_weighted = traffic_weights(model["cap_reqps"], TARGET_UTIL)

    def simulate(weights, seed):
        arrivals = curve[:, None] * weights[None, :]
        return Engine(dc, lt, seed=seed).run(arrivals, log_every=120)

    res_equal = simulate(w_equal, 41)
    res_weighted = simulate(w_weighted, 41)

    def service_quality(res):
        # 只统计真正有流量的窗口/机器
        active = res.offered > 10
        return {
            "timeout_rate_mean": round(float(res.timeout_rate[active].mean()), 4),
            "timeout_rate_p95_window": round(float(
                np.percentile(res.timeout_rate.mean(axis=1), 95)), 4),
            "p99_ms_median": round(float(np.median(res.p99_ms[active])), 2),
            "p99_slo_violation_frac": round(float(
                (res.p99_ms[active] > 5.0).mean()), 4),
            "max_concurrent_throttled": int(max(
                (res.reason[k] != 0).sum() for k in range(len(res.times)))),
            "throttled_at_peak": int((res.reason[len(res.times) // 2] != 0).sum()),
        }

    validation = {
        "naive_equal_share": service_quality(res_equal),
        "corrected_weighted": service_quality(res_weighted),
    }

    # 加权方案下每台机器的峰值流量占其容量的比例
    peak_per_machine = (curve[:, None] * w_weighted[None, :]).max(axis=0)
    headroom = {
        "peak_load_over_cap_p50": round(float(
            np.median(peak_per_machine / model["cap_reqps"])), 3),
        "peak_load_over_cap_p95": round(float(
            np.percentile(peak_per_machine / model["cap_reqps"], 95)), 3),
    }
    validation["weighted_headroom"] = headroom

    report = {
        "task": 4,
        "total_traffic_reqps": total_traffic_reqps,
        "target_utilization": TARGET_UTIL,
        "fleet_sizing": {
            "machines_naive_model": comparison["machines_naive"],
            "machines_corrected_model": comparison["machines_corrected"],
            "extra_machines_required": (comparison["machines_corrected"]
                                        - comparison["machines_naive"]),
            "naive_plan_headroom_ratio": comparison["naive_plan_headroom_ratio"],
            "cap_ratio_vs_naive_median": comparison["cap_ratio_median"],
            "cap_ratio_vs_naive_worst": comparison["cap_ratio_min"],
        },
        "worst_15_machines": worst,
        "validation_4h": validation,
    }
    with open(os.path.join(OUT, "task4_capacity_plan.json"), "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return report, (res_equal, res_weighted), model


if __name__ == "__main__":
    report, _, _ = run()
    print(json.dumps(report["fleet_sizing"], indent=2, ensure_ascii=False))
    print(json.dumps(report["validation_4h"], indent=2, ensure_ascii=False))
