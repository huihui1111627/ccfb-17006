"""任务2:仅凭上报采样(频率/温度/功耗/延迟)诊断降频,与模拟真值比对。

三个场景:
  A 持续高负载 4 小时 —— 热降频与限电都充分发展
  B 昼夜真实流量 4 小时(含一次高峰)—— 更贴近生产遥测
  C 压测式短窗 10 分钟 —— 检验短窗诊断的局限
输出:混淆矩阵、原因判定准确率、负载阈值与真值降频起点的对比。
"""
import json
import os

import numpy as np

from dcsim.detect import diagnose_fleet, evaluate
from dcsim.engine import Engine, REASON_NAMES

from .common import OUT, build_world


def _traffic_sustained(T, rate=2600.0, n=320):
    return np.full((T, n), rate)


def _traffic_diurnal(T, n):
    t = np.arange(T)
    base = 1100 + 700 * np.sin(2 * np.pi * (t - 4000) / 16000)
    peak = 800 * np.exp(-((t - T * 0.55) / 1500) ** 2)
    return (base + peak)[:, None] * np.ones((1, n))


def _threshold_truth(result):
    """真值降频起点占空比:首次 reason!=0 那一窗的 util。"""
    n = result.n_servers
    u_on = np.full(n, np.nan)
    for i in range(n):
        for k in range(len(result.times)):
            if result.reason[k, i] != 0:
                u_on[i] = result.util[k, i]
                break
    return u_on


def run():
    dc, lt = build_world()
    n = dc.n_servers
    scenarios = {}

    # 场景 A
    res_a = Engine(dc, lt, seed=31).run(
        _traffic_sustained(14400, n=n), log_every=60)
    diag_a = diagnose_fleet(res_a)
    scenarios["A_sustained_4h"] = {
        "metrics": evaluate(diag_a, res_a),
        "cause_counts": _cause_counts(diag_a),
        "threshold_validation": _threshold_report(diag_a, res_a),
    }

    # 场景 B
    res_b = Engine(dc, lt, seed=32).run(
        _traffic_diurnal(14400, n), log_every=60)
    diag_b = diagnose_fleet(res_b)
    scenarios["B_diurnal_4h"] = {
        "metrics": evaluate(diag_b, res_b),
        "cause_counts": _cause_counts(diag_b),
        "threshold_validation": _threshold_report(diag_b, res_b),
    }

    # 场景 C:10 分钟短窗(旧压测时长),高负载
    res_c = Engine(dc, lt, seed=33).run(
        _traffic_sustained(600, rate=2600.0, n=n), log_every=15)
    diag_c = diagnose_fleet(res_c)
    truth_c = res_c.reason.max(axis=0)
    scenarios["C_short_10min"] = {
        "metrics": evaluate(diag_c, res_c),
        "cause_counts": _cause_counts(diag_c),
        "note": ("10 分钟窗口内热惯性尚未把任何机器推过降频线,"
                 "诊断器只能识别立即生效的功耗限电;热降频在遥测中根本不存在"),
        "actual_throttled_in_window": int((truth_c != 0).sum()),
        "thermal_in_window": int((truth_c == 1).sum()),
    }

    # 典型案例(每类原因各取 3 台,含证据文本)
    examples = []
    seen = {}
    for d in diag_a:
        if d.throttled and seen.get(d.cause, 0) < 3:
            seen[d.cause] = seen.get(d.cause, 0) + 1
            srv = dc.servers[d.server_idx]
            examples.append({
                "server": srv.name, "row": srv.row_idx + 1,
                "fan_degraded": srv.fan_degraded,
                "rack_capped": bool(np.isfinite(dc.rack_caps[srv.rack_idx])),
                **d.to_dict(),
                "server_idx": d.server_idx,
            })
    report = {"task": 2, "scenarios": scenarios, "examples": examples}
    with open(os.path.join(OUT, "task2_detection.json"), "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return report, (res_a, res_b, res_c), (diag_a, diag_b, diag_c)


def _cause_counts(diags):
    out = {}
    for d in diags:
        key = d.cause if d.throttled else "none"
        out[key] = out.get(key, 0) + 1
    return out


def _threshold_report(diags, result):
    truth_u = _threshold_truth(result)
    pred_u = np.array([d.load_threshold if d.load_threshold is not None
                       else np.nan for d in diags])
    mask = ~np.isnan(truth_u) & ~np.isnan(pred_u)
    if mask.sum() == 0:
        return {"matched": 0}
    err = np.abs(pred_u[mask] - truth_u[mask])
    return {
        "matched": int(mask.sum()),
        "util_threshold_abs_err": {"mean": round(float(err.mean()), 3),
                                   "p90": round(float(np.percentile(err, 90)), 3)},
        "truth_util_median": round(float(np.nanmedian(truth_u[mask])), 3),
        "pred_util_median": round(float(np.nanmedian(pred_u[mask])), 3),
    }


if __name__ == "__main__":
    report, _, _ = run()
    for name, s in report["scenarios"].items():
        print(name, json.dumps(s["metrics"]), s["cause_counts"])
    for e in report["examples"]:
        print(e["server"], e["cause"], e["load_threshold"], e["evidence"][:90])
