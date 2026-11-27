"""任务1:持续满载下每台机器的降频起点、降频幅度与单机容量,预测 vs 真跑。

分组输出(排 × 限电状态 × 散热退化),并给出与压测标定值(冷排睿频 3000 req/s)的差距。
"""
import json
import os

import numpy as np

from dcsim.capacity import per_machine_capacity, rack_power_freq_cap
from dcsim.engine import Engine
from dcsim.physics import F_TURBO, capacity_reqps

from .common import OUT, analytic_throttle_onset, build_world, first_throttle_time
from .common import sim_capacity_from_freq

DURATION = 10800          # 3 小时持续满载
NAIVE_CAP_COMPUTE = capacity_reqps(F_TURBO, "compute")


def run():
    dc, lt = build_world()
    n = dc.n_servers
    model = per_machine_capacity(dc, lt)
    fcap = rack_power_freq_cap(dc)

    # ---- 解析预测 ----
    pred_onset = analytic_throttle_onset(dc, np.arange(n), fcap)

    # ---- 真跑:持续满载 ----
    res = Engine(dc, lt, seed=21).run(
        np.zeros((DURATION, n)), log_every=60,
        sustained_servers=np.arange(n))
    sim_onset = first_throttle_time(res)
    sim_freq = res.freq[-1]
    sim_temp = res.temp[-1]
    sim_cap = sim_capacity_from_freq(sim_freq, lt)

    # ---- 分组汇总 ----
    capped = np.isfinite(dc.rack_caps[dc.rack_of_server])
    groups = []
    for r in range(5):
        for cap_flag in (False, True):
            mask = (dc.row_of_server == r) & (capped == cap_flag)
            if mask.sum() == 0:
                continue
            idxs = np.flatnonzero(mask)
            groups.append({
                "row": r + 1,
                "power_capped_rack": bool(cap_flag),
                "machines": int(mask.sum()),
                "inlet_c": round(float(dc.inlet_base[idxs].mean()), 1),
                "pred_onset_min_median": round(float(np.nanmedian(
                    np.where(np.isinf(pred_onset[idxs]), np.nan,
                             pred_onset[idxs])) / 60), 1)
                    if np.isfinite(pred_onset[idxs]).any() else None,
                "sim_onset_min_median": round(float(
                    np.nanmedian(sim_onset[idxs]) / 60), 1)
                    if np.isfinite(sim_onset[idxs]).any() else None,
                "pred_freq_ghz": round(float(model["freq_ghz"][idxs].mean()), 2),
                "sim_freq_ghz": round(float(sim_freq[idxs].mean()), 2),
                "freq_drop_pct_vs_turbo": round(float(
                    (1 - sim_freq[idxs].mean() / F_TURBO) * 100), 1),
                "pred_temp_c": round(float(model["temp_c"][idxs].mean()), 1),
                "sim_temp_c": round(float(sim_temp[idxs].mean()), 1),
                "pred_cap_reqps": round(float(model["cap_reqps"][idxs].mean()), 0),
                "sim_cap_reqps": round(float(sim_cap[idxs].mean()), 0),
                "cap_gap_vs_benchmark_pct": round(float(
                    (sim_cap[idxs].mean() / NAIVE_CAP_COMPUTE - 1) * 100), 1),
            })

    # 风扇退化机器专项
    degraded = np.array([s.fan_degraded for s in dc.servers])
    deg = np.flatnonzero(degraded)
    degraded_report = [{
        "server": dc.servers[i].name,
        "row": int(dc.row_of_server[i]) + 1,
        "inlet_c": round(float(dc.inlet_base[i]), 1),
        "r_thermal": round(float(dc.r_thermal[i]), 4),
        "pred_onset_min": (None if np.isinf(pred_onset[i])
                           else round(float(pred_onset[i]) / 60, 1)),
        "sim_onset_min": (None if np.isnan(sim_onset[i])
                          else round(float(sim_onset[i]) / 60, 1)),
        "sim_freq_ghz": round(float(sim_freq[i]), 2),
        "sim_cap_reqps": round(float(sim_cap[i]), 0),
        "cap_gap_pct": round(float(
            (sim_cap[i] / NAIVE_CAP_COMPUTE - 1) * 100), 1),
    } for i in deg]

    # 全机队预测精度
    err_f = np.abs(model["freq_ghz"] - sim_freq)
    err_t = np.abs(model["temp_c"] - sim_temp)
    err_c = np.abs(model["cap_reqps"] - sim_cap) / np.maximum(model["cap_reqps"], 1)
    accuracy = {
        "freq_abs_err_ghz": {"max": round(float(err_f.max()), 3),
                             "mean": round(float(err_f.mean()), 3)},
        "temp_abs_err_c": {"max": round(float(err_t.max()), 2),
                           "mean": round(float(err_t.mean()), 2)},
        "cap_rel_err_pct": {"max": round(float(err_c.max() * 100), 1),
                            "mean": round(float(err_c.mean() * 100), 1)},
        "benchmark_cap_reqps": NAIVE_CAP_COMPUTE,
        "worst_sim_cap_reqps": round(float(sim_cap.min()), 0),
        "worst_gap_pct": round(float(
            (sim_cap.min() / NAIVE_CAP_COMPUTE - 1) * 100), 1),
    }

    report = {"task": 1, "duration_s": DURATION,
              "groups": groups, "fan_degraded": degraded_report,
              "accuracy": accuracy}
    path = os.path.join(OUT, "task1_sustained_load.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return report, res, model


if __name__ == "__main__":
    report, _, _ = run()
    print(json.dumps(report["accuracy"], indent=2, ensure_ascii=False))
    for g in report["groups"]:
        print(g)
