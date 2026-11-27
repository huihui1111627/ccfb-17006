"""降频诊断:只使用机器上报的频率/温度/功耗/延迟采样做判断。

对每台机器输出:
  throttled        是否发生降频
  cause            thermal / power / thermal+power / unknown
  load_threshold   降频发生的负载阈值(占空比,未降频则为 None)
  freq_drop_pct    相对该机观测到的最大频率的降幅
  evidence         触发依据的可读说明
真值(模拟中的 reason)只在评估模块里用于比对,不参与诊断。
"""

from dataclasses import dataclass, asdict

import numpy as np

from .physics import F_TURBO, P_IDLE, T_JMAX


@dataclass
class Diagnosis:
    server_idx: int
    throttled: bool
    cause: str
    load_threshold: object
    freq_drop_pct: float
    temp_max_c: float
    power_max_w: float
    evidence: str

    def to_dict(self):
        return asdict(self)


def _ewma(x, alpha=0.25):
    out = np.empty_like(x)
    m = x[0]
    for i, v in enumerate(x):
        m = alpha * v + (1 - alpha) * m
        out[i] = m
    return out


def diagnose_server(i, freq, temp, power, util_proxy, p99, inlet=None,
                    design_peak=F_TURBO):
    """单台机器的遥测序列诊断。所有序列等长(采样点)。

    降频判定不依赖"该机自己出现过更高频率"——限电机器可能全程被钉在低频,
    因此以同型号设计睿频 design_peak 为基准,看高负载段的绝对频率水平。
    """
    f = _ewma(np.asarray(freq, float))
    t = _ewma(np.asarray(temp, float))
    p = _ewma(np.asarray(power, float))
    u = _ewma(np.asarray(util_proxy, float))
    f_peak = np.percentile(f, 95)
    t_crit = np.quantile(t, 0.90)
    drop_vs_design = (design_peak - np.percentile(f, 5)) / design_peak

    hi = u >= np.quantile(u, 0.60)
    if hi.sum() < 5:
        return Diagnosis(i, False, "none", None, 0.0,
                         round(float(t.max()), 1), round(float(p.max()), 1),
                         "高负载样本不足")

    # ---- 证据 A:功耗钉死在远低于睿频满载的平台(限电的核心指纹) ----
    # 健康机功耗随占空比变化;限电机整机功耗被压在低平台且频率显著低于睿频
    p_hi = p[hi]
    f_hi = f[hi]
    power_plateau = p_hi.std() < 0.08 * max(p_hi.mean(), 1.0)
    freq_deficit = f_hi.mean() < design_peak * 0.90
    cool_silicon = t[hi].mean() < T_JMAX - 8.0
    is_power = bool(power_plateau and freq_deficit and cool_silicon)

    # ---- 证据 B:结温到达降频线且伴随频率损失(热降频指纹) ----
    # 健康机即使高负载温度也在 80℃ 以下;越线即触发保护
    thermal_cross = t[hi].max() >= T_JMAX - 1.0
    df = np.diff(f)
    dt_ = np.diff(t)
    neg_corr = (np.sign(df) == -np.sign(dt_)).mean() > 0.5
    is_thermal = bool(thermal_cross and
                      (neg_corr or t[hi].mean() >= T_JMAX - 2.0))

    if not (is_power or is_thermal):
        # 正常 DVFS:高负载下频率随占空比变化、功耗不被钉死、温度不越线
        return Diagnosis(i, False, "none", None,
                         round(float((design_peak - f_hi.min()) /
                                     design_peak * 100), 1),
                         round(float(t.max()), 1), round(float(p.max()), 1),
                         f"高负载频率 {f_hi.mean():.2f}GHz、功耗 {p_hi.mean():.0f}W"
                         f"(std {p_hi.std():.0f})、温度峰值 {t.max():.1f}℃,均在正常范围")

    thr_mask = hi & (f < design_peak * 0.95)
    if thr_mask.sum() < 2:
        thr_mask = hi
    cause = ("thermal+power" if is_thermal and is_power else
             "thermal" if is_thermal else "power")
    drop_vs_design = float((design_peak - f_hi.mean()) / design_peak)
    u_on = float(np.min(u[thr_mask]))
    ev = (f"高负载频率 {f_hi.mean():.2f}GHz vs 睿频 {design_peak:.2f}GHz; "
          f"温度 {t[hi].mean():.1f}℃(峰值 {t.max():.1f}); 功耗 {p_hi.mean():.0f}W"
          f"(std {p_hi.std():.0f}); 温频负相关 {neg_corr:.2f}")
    return Diagnosis(i, True, cause, round(u_on, 2),
                     round(drop_vs_design * 100, 1),
                     round(float(t.max()), 1), round(float(p.max()), 1), ev)


def diagnose_fleet(result, util_proxy=None, inlet=True):
    """对整个 SimResult 做机队级诊断。util_proxy 缺省时用功耗占比反推负载。"""
    n = result.n_servers
    if util_proxy is None:
        # 只靠上报功耗反推占空比:u ~= (P-P_idle)/(P_peak-P_idle)
        p_peak = np.maximum(np.quantile(result.power, 0.95, axis=0), 1.0)
        util_proxy = np.clip((result.power - P_IDLE) / (p_peak - P_IDLE), 0, 1)
    inlet_arr = result.inlet if inlet else None
    out = []
    for i in range(n):
        kw = dict(inlet=(inlet_arr[:, i] if inlet_arr is not None else None))
        out.append(diagnose_server(
            i, result.freq[:, i], result.temp[:, i], result.power[:, i],
            util_proxy[:, i], result.p99_ms[:, i], **kw))
    return out


def evaluate(diagnoses, result, truth_window_s=None):
    """用模拟真值评估诊断准确率。返回混淆矩阵与阈值误差等指标。"""
    from .engine import REASON_NAMES, REASON_THERMAL, REASON_POWER, REASON_BOTH
    if truth_window_s is None:
        truth = result.reason.max(axis=0)
    else:
        i0 = np.searchsorted(result.times, result.times[-1] - truth_window_s)
        truth = result.reason[i0:].max(axis=0)

    tp = fp = tn = fn = 0
    cause_correct = 0
    for d in diagnoses:
        actual_thr = truth[d.server_idx] != 0
        if d.throttled and actual_thr:
            tp += 1
            actual_cause = REASON_NAMES[int(truth[d.server_idx])]
            if d.cause == actual_cause or (d.cause in actual_cause and
                                           actual_cause != "none"):
                cause_correct += 1
        elif d.throttled and not actual_thr:
            fp += 1
        elif not d.throttled and actual_thr:
            fn += 1
        else:
            tn += 1
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "precision": round(prec, 3), "recall": round(rec, 3),
            "cause_accuracy_on_tp": round(cause_correct / max(tp, 1), 3)}
