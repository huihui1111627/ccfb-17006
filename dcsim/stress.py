"""压测协议与容量判定。

旧方案(事故方案):只跑 10 分钟、固定高并发、挑空闲机柜(冷排、无限电)的机器。
新方案:长时阶梯爬升(跨越热时间常数的 3~4 倍)、按排/限电机柜分层抽样,
       以 p99 SLO 与超时率双门槛判定可持续容量。
"""

from dataclasses import dataclass

import numpy as np

from .engine import Engine
from .physics import P99_SLO_MS


@dataclass
class StressProtocol:
    name: str
    duration_s: int
    ramp_steps: int          # 并发爬升台阶数
    hold_s: int              # 每个台阶保持时长
    selector: str            # "cool_idle" | "stratified"
    slo_ms: float = P99_SLO_MS
    timeout_cutoff: float = 0.01

    def arrival_profile(self, target_per_server):
        """台阶式并发爬升,最后保持在 target。"""
        if self.ramp_steps <= 1:
            return np.full(self.duration_s, target_per_server, dtype=float)
        profile = []
        ramp_s = min(self.ramp_steps * self.hold_s, self.duration_s // 2)
        step_len = max(ramp_s // self.ramp_steps, 1)
        for k in range(self.ramp_steps):
            level = target_per_server * (k + 1) / self.ramp_steps
            profile += [level] * step_len
        profile += [target_per_server] * (self.duration_s - len(profile))
        return np.asarray(profile, dtype=float)


OLD_PROTOCOL = StressProtocol(
    name="old_10min_cool_rack", duration_s=600, ramp_steps=1, hold_s=600,
    selector="cool_idle")

NEW_PROTOCOL = StressProtocol(
    name="new_long_ramp_stratified", duration_s=3600, ramp_steps=12, hold_s=240,
    selector="stratified")


def select_servers(dc, load_types, selector, n_sample, seed=11):
    """选择压测机器。

    cool_idle : 旧方案,挑冷排非限电机柜的单机。
    stratified: 新方案,以机柜为抽样单位(选中机柜整柜打流)——否则同柜空载机器
                让出功耗预算,限电机的频率上界会被高估,测不出机柜限电。
    """
    rng = np.random.default_rng(seed)
    capped_rack = np.isfinite(dc.rack_caps)
    if selector == "cool_idle":
        cand = np.flatnonzero((dc.row_of_server <= 1) &
                              (~capped_rack[dc.rack_of_server]))
        return rng.choice(cand, size=min(n_sample, len(cand)), replace=False)

    rng2 = np.random.default_rng(seed + 100)
    members = dc.rack_membership.sum(axis=1)[0]
    n_racks_target = max(round(n_sample / members), 1)
    rows = np.unique(dc.row_of_server)
    rack_picks = []
    per_row = max(n_racks_target // len(rows), 1)
    rack_rows = np.array([rk.row_idx for rk in dc.racks])
    for r in rows:
        racks_in_row = np.flatnonzero(rack_rows == r)
        rack_picks += list(rng2.choice(
            racks_in_row, size=min(per_row, len(racks_in_row)), replace=False))
    target_capped = round(n_racks_target * capped_rack.mean())
    have = sum(capped_rack[r] for r in rack_picks)
    if have < target_capped:
        pool = [r for r in np.flatnonzero(capped_rack) if r not in rack_picks]
        rack_picks += list(rng2.choice(
            pool, size=min(target_capped - have, len(pool)), replace=False))
    server_ids = np.concatenate([
        np.flatnonzero(dc.rack_membership[r]) for r in sorted(set(rack_picks))])
    return server_ids.astype(int)


def run_stress(dc, load_types, protocol, target_per_server, n_sample=24, seed=11):
    """在选中的机器子集上跑压测。通过给未选中机器零流量实现隔离模拟。"""
    selected = select_servers(dc, load_types, protocol.selector, n_sample, seed)
    profile = protocol.arrival_profile(target_per_server)
    arrivals = np.zeros((protocol.duration_s, dc.n_servers))
    arrivals[:, selected] = profile[:, None]

    eng = Engine(dc, load_types, seed=seed)
    res = eng.run(arrivals, log_every=max(protocol.duration_s // 120, 1))
    return res, selected


def measured_capacity(result, server_ids, settle_s=120):
    """从压测结果反测容量:取稳态窗口内满足 SLO+超时门槛的机器的完成速率。

    返回 (单机测得容量 req/s, 逐机容量数组, 达标机器占比)。
    """
    i0 = np.searchsorted(result.times, result.times[-1] - settle_s)
    p99 = result.p99_ms[i0:].mean(axis=0)[server_ids]
    to = result.timeout_rate[i0:].mean(axis=0)[server_ids]
    done = result.achieved[i0:].mean(axis=0)[server_ids]
    offered = result.offered[i0:].mean(axis=0)[server_ids]
    healthy = (p99 <= P99_SLO_MS * 1.05) & (to <= 0.01)
    caps = np.where(healthy, offered, done)
    valid = caps[caps > 1]
    if len(valid) == 0:
        return 0.0, caps, 0.0
    return float(np.median(valid)), caps, float(healthy.mean())


def scan_ramp_capacity(result, server_ids, min_hold_frames=2):
    """对台阶爬升压测逐档判定:返回最高的"全程满足 SLO"的到达率(单机容量)。

    每个爬升档取其稳态(后半段),p99 合规且超时率<1% 即该档通过。
    """
    return float(np.median(scan_ramp_capacity_per_machine(
        result, server_ids, min_hold_frames)))


def scan_ramp_capacity_per_machine(result, server_ids, min_hold_frames=2):
    """逐机扫描:每台机器各自返回最高合规爬升档(req/s),用于机队 p10 规划。

    同时覆盖爬升台阶与末尾的满载保持段;每档取稳态后半段判定,
    p99 中位数<=SLO、p90<=1.2×SLO、超时率<1% 即通过。
    """
    offered = result.offered[:, server_ids]
    levels = np.median(offered, axis=1)
    edges = [0] + [k for k in range(1, len(levels))
                   if abs(levels[k] - levels[k - 1]) > max(1.0, 0.02 * levels[k])]
    edges.append(len(levels))
    best = np.zeros(len(server_ids))
    for a, b in zip(edges[:-1], edges[1:]):
        if b - a < min_hold_frames:
            continue
        mid = a + (b - a) // 2
        level = float(np.median(offered[mid:b]))
        p99 = result.p99_ms[mid:b][:, server_ids]
        to = result.timeout_rate[mid:b][:, server_ids]
        passed = (np.median(p99, axis=0) <= P99_SLO_MS) & \
                 (np.percentile(p99, 90, axis=0) <= P99_SLO_MS * 1.2) & \
                 (np.median(to, axis=0) < 0.01)
        best = np.where(passed, np.maximum(best, level), best)
    return best
