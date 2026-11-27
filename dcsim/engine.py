"""向量化时序模拟引擎。

每个时间步(dt 秒,默认 1s)对全部服务器并行执行:
  到达(泊松) -> 负载占空比 -> 需求频率 -> 温度降频上界
  -> 机柜/机房功耗预算注水分配 -> 实际频率 -> 服务速率/队列/p99/超时
  -> 功耗 -> 一阶热惯性更新温度 -> 记录降频原因真值
"""

from dataclasses import dataclass

import numpy as np

from .physics import (F_REF, LOAD_TYPES, P_IDLE, C_DYN, T_JMAX,
                      power_w, requested_frequency, thermal_freq_cap,
                      thermal_step)

REASON_NONE = 0
REASON_THERMAL = 1
REASON_POWER = 2
REASON_BOTH = 3
REASON_NAMES = {0: "none", 1: "thermal", 2: "power", 3: "thermal+power"}

TIMEOUT_SECONDS = 2.0
P99_LOG_ONE_PERCENT = np.log(100.0)   # p99 分位系数 ln(1/0.01)

@dataclass
class SimResult:
    times: np.ndarray              # (T,) 秒
    freq: np.ndarray               # (T,N) GHz, float32
    temp: np.ndarray               # (T,N) ℃
    power: np.ndarray              # (T,N) W
    util: np.ndarray               # (T,N) 占空比 0..1
    p99_ms: np.ndarray             # (T,N)
    timeout_rate: np.ndarray      # (T,N) 超时请求/到达
    offered: np.ndarray           # (T,N) 到达 req/s(窗口均值)
    achieved: np.ndarray          # (T,N) 完成 req/s
    reason: np.ndarray            # (T,N) int8 降频原因真值
    rack_power: np.ndarray        # (T,R) W
    inlet: np.ndarray             # (T,N) ℃
    dt: float
    load_types: np.ndarray
    dc_total_cap: float

    @property
    def n_servers(self):
        return self.freq.shape[1]


def _waterfill(demand, budget):
    """按需求比例在预算内注水分配。

    demand: (M,K) 每组 K 个成员的需求量;budget: (M,) 每组预算。
    返回 (M,K) 分配量。成员数少(每柜 8 台),迭代收敛很快。
    """
    demand = np.asarray(demand, dtype=float)
    budget = np.asarray(budget, dtype=float)
    alloc = np.zeros_like(demand)
    active = np.ones_like(demand, dtype=bool)
    remaining = budget.copy()
    for _ in range(demand.shape[1] + 2):
        if not active.any():
            break
        d = np.where(active, demand, 0.0)
        total = d.sum(axis=1, keepdims=True)
        share = np.divide(remaining[:, None] * d, total,
                          out=np.zeros_like(d), where=total > 0)
        over = active & (share >= demand)
        if not over.any():
            alloc += np.where(active, share, 0.0)
            break
        alloc += np.where(over, demand, 0.0)
        remaining -= np.where(over, demand, 0.0).sum(axis=1)
        active &= ~over
    return np.minimum(alloc, demand)


class Engine:
    def __init__(self, dc, load_types, dt=1.0, seed=123):
        self.dc = dc
        self.lt = np.asarray(load_types)
        self.dt = dt
        self.rng = np.random.default_rng(seed)
        n = dc.n_servers
        self.st_cpu = np.array([LOAD_TYPES[t].st_cpu_ms for t in self.lt]) / 1000.0
        self.st_wait = np.array([LOAD_TYPES[t].st_wait_ms for t in self.lt]) / 1000.0
        self.max_density = np.array([LOAD_TYPES[t].max_density for t in self.lt])
        self.temp = dc.inlet_temperature(0.0).copy()
        self.queue = np.zeros(n)
        self._last_freq = np.full(n, 3.0)

    def _service_time_s(self, freq):
        return self.st_cpu * (F_REF / freq) + self.st_wait

    def _power_budgets(self, f_demand, util):
        """机柜级 + 机房级功耗预算注水,返回每台机器的频率上界(GHz)。"""
        dc, n, R = self.dc, self.dc.n_servers, self.dc.n_racks
        demand_power = power_w(f_demand, util)
        M = dc.rack_membership
        rack_demand = (M * demand_power[None, :]).sum(axis=1)
        rack_budget = np.minimum(dc.rack_caps, rack_demand)

        if rack_budget.sum() > dc.dc_power_cap_w:
            rack_budget = _waterfill(rack_demand[None, :],
                                     np.array([dc.dc_power_cap_w]))[0]
            rack_budget = np.minimum(rack_budget, dc.rack_caps)

        per_server_budget = np.full(n, np.inf)
        for r in range(R):
            idxs = np.flatnonzero(M[r])
            d = demand_power[idxs]
            if rack_budget[r] >= d.sum() - 1e-9:
                continue
            per_server_budget[idxs] = _waterfill(
                d[None, :], np.array([rack_budget[r]]))[0]

        # P = P_idle + 1000*C*u*(f/Fref)^3,由功耗预算反解频率上界
        dyn_budget = np.maximum(per_server_budget - P_IDLE, 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            f_budget = F_REF * (dyn_budget /
                                (1000.0 * C_DYN * np.maximum(util, 1e-6))) ** (1 / 3)
        f_budget[~np.isfinite(per_server_budget)] = np.inf
        f_budget[util < 1e-6] = np.inf
        return f_budget

    def _clamp_actual_power(self, freq, busy_prev):
        """温度降频后按实际占空比重算机柜功耗,越限时等比收紧频率。"""
        dc = self.dc
        for r in range(dc.n_racks):
            cap = dc.rack_caps[r]
            if not np.isfinite(cap):
                continue
            idxs = np.flatnonzero(dc.rack_membership[r])
            total = power_w(freq[idxs], busy_prev[idxs]).sum()
            if total > cap:
                # 反解满足预算的频率:按当前动态功耗比例压缩
                p_dyn = np.maximum(power_w(freq[idxs], busy_prev[idxs]) - P_IDLE, 1.0)
                scale = np.clip(
                    (cap - P_IDLE * len(idxs)) / np.maximum(p_dyn.sum(), 1.0),
                    0.2, 1.0) ** (1 / 3)
                freq[idxs] = np.maximum(freq[idxs] * scale, 2.0)
        return freq

    def run(self, arrivals_profile, log_every=1, sustained_servers=None):
        """arrivals_profile: (T,) 或 (T,N) 每秒到达率 req/s。

        sustained_servers: 给定机器索引后,这些机器按持续满载(u=1)驱动,
        用于容量推演(忽略请求到达随机性,直接考察物理降频过程)。
        """
        A = np.asarray(arrivals_profile, dtype=float)
        if A.ndim == 1:
            A = np.broadcast_to(A[:, None], (A.shape[0], self.dc.n_servers))
        T = A.shape[0]
        n, R = self.dc.n_servers, self.dc.n_racks
        sustained = np.zeros(n, dtype=bool)
        if sustained_servers is not None:
            sustained[np.asarray(sustained_servers)] = True

        keys = ("times", "freq", "temp", "power", "util", "p99_ms",
                "timeout_rate", "offered", "achieved", "reason",
                "rack_power", "inlet")
        logs = {k: [] for k in keys}
        acc = {k: np.zeros(n) for k in
               ("freq", "temp", "power", "util", "p99", "arr", "done", "to", "inlet")}
        acc_rp = np.zeros(R)
        reason_acc = np.zeros(n, dtype=np.int8)
        w = 0

        for t in range(T):
            inlet = self.dc.inlet_temperature(t * self.dt)
            arrivals = self.rng.poisson(A[t]).astype(float)
            work = self.queue + arrivals

            # 1) 负载占空比(按当前服务能力折算),决定调频;持续满载模式强制 u=1
            st_now = self._service_time_s(np.maximum(self._last_freq, 1.0))
            util = np.clip(work * st_now / self.dt, 0.0, 1.0)
            util = np.where(sustained, 1.0, util)

            # 2) 三重频率上界:负载需求 / 温度降频 / 功耗预算
            f_req = requested_frequency(util)
            f_thr = thermal_freq_cap(self.temp)
            f_demand = np.minimum(f_req, f_thr)
            f_budget = self._power_budgets(f_demand, util)
            freq = np.maximum(np.minimum(f_demand, f_budget), 2.5)
            # 温度降频改变实际功耗后,再做一次机柜预算钳制,保证不越限
            freq = self._clamp_actual_power(freq, busy_prev=util)
            self._last_freq = freq

            # 3) 服务能力与队列(M/M/1 离散推进)
            st = self._service_time_s(freq)
            mu = np.minimum(1.0 / st, self.max_density) * self.dt
            if sustained.any():
                # 持续满载:持续以服务能力供给,无外部随机到达,无队列积压
                served = np.where(sustained, mu, np.minimum(work, mu))
                timed_out = np.where(sustained, 0.0,
                                     np.maximum(work - (self.queue + mu * TIMEOUT_SECONDS), 0.0))
                admitted = work - timed_out
                self.queue = np.where(sustained, 0.0,
                                      np.maximum(admitted - served, 0.0))
            else:
                qmax = mu * TIMEOUT_SECONDS
                timed_out = np.maximum(work - (self.queue + qmax), 0.0)
                admitted = work - timed_out
                served = np.minimum(admitted, mu)
                self.queue = np.maximum(admitted - served, 0.0)

            # 4) 实际占用、功耗、一阶热惯性
            busy = np.clip(served / np.maximum(mu, 1e-9), 0.0, 1.0)
            power = power_w(freq, busy)
            self.temp = thermal_step(self.temp, inlet, power,
                                     self.dc.r_thermal, self.dt)

            # 5) 降频原因真值
            thermal_active = (self.temp > T_JMAX - 1e-6) & (f_thr <= f_req + 1e-6)
            power_active = (f_budget < np.minimum(f_req, f_thr) - 1e-4)
            reason = np.where(thermal_active & power_active, REASON_BOTH,
                              np.where(thermal_active, REASON_THERMAL,
                                       np.where(power_active, REASON_POWER,
                                                REASON_NONE)))

            # p99:按被接纳流量的实际利用率(M/M/1 解析公式)
            rho = np.clip(served / np.maximum(mu, 1e-9), 0.0, 0.999)
            p99 = st * P99_LOG_ONE_PERCENT / np.maximum(1.0 - rho, 1e-3)

            acc["freq"] += freq
            acc["temp"] += self.temp
            acc["power"] += power
            acc["util"] += busy
            acc["p99"] += p99 * 1000.0
            acc["arr"] += np.where(sustained, mu, arrivals)
            acc["done"] += served
            acc["to"] += timed_out
            acc["inlet"] += inlet
            acc_rp += (self.dc.rack_membership * power[None, :]).sum(axis=1)
            reason_acc = np.maximum(reason_acc, reason.astype(np.int8))
            w += 1

            if w == log_every or t == T - 1:
                logs["times"].append((t + 1) * self.dt)
                logs["freq"].append(acc["freq"] / w)
                logs["temp"].append(acc["temp"] / w)
                logs["power"].append(acc["power"] / w)
                logs["util"].append(acc["util"] / w)
                logs["p99_ms"].append(acc["p99"] / w)
                logs["offered"].append(acc["arr"] / (w * self.dt))
                logs["achieved"].append(acc["done"] / (w * self.dt))
                logs["timeout_rate"].append(acc["to"] / np.maximum(acc["arr"], 1e-9))
                logs["inlet"].append(acc["inlet"] / w)
                logs["reason"].append(reason_acc.copy())
                logs["rack_power"].append(acc_rp / w)
                for k in acc:
                    acc[k].fill(0.0)
                acc_rp.fill(0.0)
                reason_acc.fill(0)
                w = 0

        def stack(key, dtype=np.float32):
            return np.asarray(logs[key], dtype=dtype)

        return SimResult(
            times=np.asarray(logs["times"], dtype=np.float64),
            freq=stack("freq"), temp=stack("temp"), power=stack("power"),
            util=stack("util"), p99_ms=stack("p99_ms"),
            timeout_rate=stack("timeout_rate"), offered=stack("offered"),
            achieved=stack("achieved"), reason=stack("reason", np.int8),
            rack_power=stack("rack_power"), inlet=stack("inlet"),
            dt=self.dt, load_types=self.lt,
            dc_total_cap=self.dc.dc_power_cap_w)
