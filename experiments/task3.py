"""任务3:压测方案偏差量化与新压测做法的模拟验证。

偏差来源拆解:
  1) 时长:10 分钟 < 热时间常数(8 分钟)的 3 倍,热降频尚未发展
  2) 选机:挑冷排空闲机柜,系统性排除高进风温度与限电机柜
  3) 爬升方式:固定高并发无爬升,拿不到"最高合规档",只能二值判断
真值参照:任务1校正模型给出的全机队单机容量分布(长时间满载验证过)。
"""
import json
import os
from dataclasses import replace

import numpy as np

from dcsim.physics import F_TURBO, capacity_reqps
from dcsim.stress import (NEW_PROTOCOL, OLD_PROTOCOL, measured_capacity,
                          run_stress, scan_ramp_capacity,
                          scan_ramp_capacity_per_machine)

from .common import OUT, build_world
from .task1 import NAIVE_CAP_COMPUTE


def _true_cap_distribution(dc, lt):
    from dcsim.capacity import per_machine_capacity
    return per_machine_capacity(dc, lt)["cap_reqps"]


def run():
    dc, lt = build_world()
    true_caps = _true_cap_distribution(dc, lt)
    fleet_p10 = float(np.percentile(true_caps, 10))
    fleet_median = float(np.median(true_caps))
    target = int(NAIVE_CAP_COMPUTE * 1.07)

    findings = {}

    # ---- 旧方案(事故复现):10 分钟、冷排空闲机柜、固定并发 ----
    res_old, sel_old = run_stress(dc, lt, OLD_PROTOCOL, target, n_sample=24)
    cap_old, _, health_old = measured_capacity(res_old, sel_old)
    findings["old_protocol"] = {
        "protocol": OLD_PROTOCOL.name,
        "duration_s": OLD_PROTOCOL.duration_s,
        "sampled_rows": [int(r) for r in sorted(set(dc.row_of_server[sel_old]))],
        "sampled_capped_racks": int(np.isfinite(
            dc.rack_caps[dc.rack_of_server[sel_old]]).sum()),
        "measured_cap_reqps": round(cap_old),
        "sample_healthy_frac": round(health_old, 2),
    }

    # ---- 单因素拆解:只改时长 ----
    long_flat = replace(OLD_PROTOCOL, name="long_flat_cool", duration_s=3600)
    res_t, sel_t = run_stress(dc, lt, long_flat, target, n_sample=24)
    cap_t, _, health_t = measured_capacity(res_t, sel_t)
    findings["factor_duration_only"] = {
        "change": "10min -> 60min, 仍只测冷排非限电机柜、固定并发",
        "measured_cap_reqps": round(cap_t),
        "healthy_frac": round(health_t, 2),
        "interpretation": "时长足够后冷排机器仍健康,说明仅延长时长无法暴露问题",
    }

    # ---- 单因素拆解:只改选机(分层抽样,但仍 10 分钟固定并发) ----
    short_strat = replace(OLD_PROTOCOL, name="short_stratified",
                          selector="stratified")
    res_s, sel_s = run_stress(dc, lt, short_strat, target, n_sample=24)
    cap_s, caps_s, health_s = measured_capacity(res_s, sel_s)
    findings["factor_selection_only"] = {
        "change": "冷排空闲机柜 -> 按排/限电分层抽样,仍 10 分钟固定并发",
        "measured_cap_reqps_median": round(cap_s),
        "sample_healthy_frac": round(health_s, 2),
        "worst_machine_cap_reqps": round(float(np.min(caps_s[caps_s > 0]))),
        "interpretation": "选到限电机柜后立即暴露功耗降频;但热降频因时间太短仍测不出",
    }

    # ---- 单因素拆解:只改爬升方式(冷排,10 分钟,台阶爬升) ----
    short_ramp = replace(OLD_PROTOCOL, name="short_ramp_cool",
                         ramp_steps=5, hold_s=120)
    res_r, sel_r = run_stress(dc, lt, short_ramp, target, n_sample=24)
    cap_r = scan_ramp_capacity(res_r, sel_r)
    findings["factor_ramp_only"] = {
        "change": "固定并发 -> 5 级台阶爬升,仍 10 分钟、冷排机柜",
        "measured_cap_reqps": round(cap_r),
        "interpretation": "爬升能给出量化容量点而非二值判断,但样本偏差依旧",
    }

    # ---- 新方案:长时 + 分层 + 爬升,三者齐备 ----
    # 容量判定双轨:爬升扫描给合规档(保守安全侧),末段稳态频率折算给物理容量口径
    # 样本量取机队 1/4,使限电机/退化机比例贴近全机队真实分布
    res_new, sel_new = run_stress(dc, lt, NEW_PROTOCOL, target, n_sample=80)
    per_machine_ramp = scan_ramp_capacity_per_machine(res_new, sel_new)
    cap_new_ramp = float(np.median(per_machine_ramp))
    cap_new_p10 = float(np.percentile(per_machine_ramp, 10))
    # 末段实测频率折算每台 SLO 容量(与校正容量模型同口径,精度验证用)
    indiv = np.array([capacity_reqps(res_new.freq[-1, i], lt[i])
                      for i in sel_new])
    cap_phys_p10 = float(np.percentile(indiv, 10))
    findings["new_protocol"] = {
        "protocol": NEW_PROTOCOL.name,
        "duration_s": NEW_PROTOCOL.duration_s,
        "ramp_steps": NEW_PROTOCOL.ramp_steps,
        "sampled_rows": [int(r) for r in sorted(set(dc.row_of_server[sel_new]))],
        "sampled_capped_rack_machines": int(np.isfinite(
            dc.rack_caps[dc.rack_of_server[sel_new]]).sum()),
        "ramp_capacity_median_reqps": round(cap_new_ramp),
        "ramp_capacity_p10_reqps": round(cap_new_p10),
        "ramp_capacity_min_reqps": round(float(per_machine_ramp.min())),
        "physical_capacity_p10_reqps": round(cap_phys_p10),
        "physical_capacity_min_reqps": round(float(indiv.min())),
    }

    # ---- 偏差汇总:旧方案相对真实机队容量的高估幅度 ----
    overest_vs_p10 = round((cap_old / fleet_p10 - 1) * 100, 1)
    overest_vs_min = round((cap_old / true_caps.min() - 1) * 100, 1)
    # 同口径对比:物理轨 vs 样本机器各自的模型真值(逐机误差,不受抽样构成影响)
    true_of_sample = true_caps[sel_new]
    phys_err = np.abs(indiv - true_of_sample) / true_of_sample
    new_phys_p10_error = round(abs(
        cap_phys_p10 / np.percentile(true_of_sample, 10) - 1) * 100, 1)
    # 爬升合规档对比同批样本真值,量化其保守程度
    new_ramp_error = round(abs(
        cap_new_p10 / np.percentile(true_of_sample, 10) - 1) * 100, 1)
    summary = {
        "true_fleet_cap_p10_reqps": round(fleet_p10),
        "true_fleet_cap_median_reqps": round(fleet_median),
        "true_fleet_cap_min_reqps": round(float(true_caps.min())),
        "old_overestimate_vs_fleet_p10_pct": overest_vs_p10,
        "old_overestimate_vs_fleet_min_pct": overest_vs_min,
        "sampled_machines": int(len(sel_new)),
        "sample_capped_frac": round(float(np.isfinite(
            dc.rack_caps[dc.rack_of_server[sel_new]]).mean()), 3),
        "fleet_capped_frac": round(float(np.isfinite(
            dc.rack_caps[dc.rack_of_server]).mean()), 3),
        "new_ramp_p10_reqps": round(cap_new_p10),
        "new_ramp_guard_band_pct": new_ramp_error,
        "new_physical_capacity_p10_reqps": round(cap_phys_p10),
        "new_physical_p10_error_pct": new_phys_p10_error,
        "new_physical_per_machine_median_err_pct": round(
            float(np.median(phys_err) * 100), 1),
        "new_physical_per_machine_p90_err_pct": round(
            float(np.percentile(phys_err, 90) * 100), 1),
        "recommended_protocol": {
            "duration_s": 3600,
            "ramp": "12 级细台阶爬升,每级保持 >= 240s(覆盖 3 个热时间常数)",
            "sampling": "按排×限电状态分层,强制纳入限电机柜与风扇退化机器",
            "capacity_rule": "以末段稳态实测频率按 SLO 公式折算单机容量、取样本 p10 规划;"
                             "爬升扫描作为合规性交叉验证(网格档天然偏保守,落在安全侧)",
        },
    }
    report = {"task": 3, "findings": findings, "summary": summary}
    with open(os.path.join(OUT, "task3_stress_bias.json"), "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return report, (res_old, res_new), (sel_old, sel_new)


if __name__ == "__main__":
    report, _, _ = run()
    print(json.dumps(report["summary"], indent=2, ensure_ascii=False))
    for k, v in report["findings"].items():
        print(k, v)
