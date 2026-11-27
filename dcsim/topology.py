"""机房拓扑:排/机柜/服务器布局、进风温度场、散热差异与功耗上限。"""

from dataclasses import dataclass, field

import numpy as np

from .physics import R_BASE

N_ROWS = 5
RACKS_PER_ROW = 8
SERVERS_PER_RACK = 8

# 冷通道侧到热通道侧:靠里的排进风温度显著更高
ROW_INLET_BASE = np.array([22.0, 24.0, 26.0, 29.0, 32.0])
DAILY_SWING = 1.5          # 进风温度昼夜波动幅度(℃)
RACK_INLET_JITTER = 0.5    # 同排机柜间小幅差异
FAN_DEGRADED_FRAC = 0.06   # 风扇/积灰导致散热变差的机器比例
FAN_DEGRADED_MULT = 1.25   # 热阻放大倍数
R_SPREAD = 0.10            # 普通机器热阻个体差异(±10%)


@dataclass
class Server:
    idx: int
    name: str
    rack_idx: int
    row_idx: int
    rack_pos: int
    r_thermal: float
    fan_degraded: bool


@dataclass
class Rack:
    idx: int
    name: str
    row_idx: int
    power_cap_w: float          # inf 表示无限制
    server_ids: list = field(default_factory=list)


@dataclass
class Datacenter:
    racks: list
    servers: list
    n_racks: int
    n_servers: int
    dc_power_cap_w: float
    rng: np.random.Generator
    # 向量化索引
    rack_of_server: np.ndarray = None
    rack_membership: np.ndarray = None      # (n_racks, n_servers) bool
    rack_caps: np.ndarray = None
    r_thermal: np.ndarray = None
    inlet_base: np.ndarray = None           # 每台机器的静态进风基准
    row_of_server: np.ndarray = None

    def inlet_temperature(self, t_seconds):
        """t 时刻每台机器的进风温度:排基准 + 机柜差异 + 昼夜波动。"""
        wave = DAILY_SWING * np.sin(2 * np.pi * (t_seconds / 86400.0) - 1.2)
        return self.inlet_base + wave

    def rack_server_idxs(self, rack_idx):
        return np.flatnonzero(self.rack_membership[rack_idx])


def build_datacenter(seed=42,
                     capped_tight=(1600.0, 6),     # (功耗上限 W, 机柜数): 严格限电
                     capped_mild=(2000.0, 4),      # 轻度限电
                     dc_cap_frac=1.05):
    """构建一个几百台规模的机房。返回 Datacenter。"""
    rng = np.random.default_rng(seed)
    racks, servers = [], []
    n_racks = N_ROWS * RACKS_PER_ROW

    # 决定哪些机柜限电(固定随机但可复现),分散在不同排
    cap_plan = {}
    cap_levels = ([capped_tight[0]] * capped_tight[1] +
                  [capped_mild[0]] * capped_mild[1])
    chosen = rng.choice(n_racks, size=len(cap_levels), replace=False)
    for rk, cap in zip(chosen, cap_levels):
        cap_plan[int(rk)] = cap

    sidx = 0
    rack_jitter = rng.uniform(-RACK_INLET_JITTER, RACK_INLET_JITTER, size=n_racks)
    for ri in range(N_ROWS):
        for rj in range(RACKS_PER_ROW):
            rk = ri * RACKS_PER_ROW + rj
            rack = Rack(idx=rk, name=f"R{ri+1}-{rj+1:02d}", row_idx=ri,
                        power_cap_w=cap_plan.get(rk, np.inf))
            for pos in range(SERVERS_PER_RACK):
                r_mult = float(np.clip(rng.normal(1.0, R_SPREAD / 2.0),
                                       1 - R_SPREAD, 1 + R_SPREAD))
                degraded = rng.random() < FAN_DEGRADED_FRAC
                if degraded:
                    r_mult *= FAN_DEGRADED_MULT
                srv = Server(idx=sidx, name=f"{rack.name}-S{pos+1}",
                             rack_idx=rk, row_idx=ri, rack_pos=pos,
                             r_thermal=R_BASE * r_mult, fan_degraded=degraded)
                rack.server_ids.append(sidx)
                servers.append(srv)
                sidx += 1
            racks.append(rack)

    n = len(servers)
    rack_of = np.array([s.rack_idx for s in servers])
    row_of = np.array([s.row_idx for s in servers])
    membership = np.zeros((n_racks, n), dtype=bool)
    membership[rack_of, np.arange(n)] = True
    caps = np.array([r.power_cap_w for r in racks])
    r_th = np.array([s.r_thermal for s in servers])
    inlet_base = ROW_INLET_BASE[row_of] + rack_jitter[rack_of]

    # 机房总功耗上限:按全部机器睿频满载总功耗的 dc_cap_frac 设置
    from .physics import power_w, F_TURBO
    peak_uncapped = n * power_w(F_TURBO, 1.0)
    dc = Datacenter(racks=racks, servers=servers, n_racks=n_racks, n_servers=n,
                    dc_power_cap_w=peak_uncapped * dc_cap_frac, rng=rng)
    dc.rack_of_server = rack_of
    dc.row_of_server = row_of
    dc.rack_membership = membership
    dc.rack_caps = caps
    dc.r_thermal = r_th
    dc.inlet_base = inlet_base
    return dc


def assign_load_types(dc, fractions=(0.60, 0.25, 0.15), seed=7):
    """给每台机器分配负载类型(计算密集/混合/等待为主)。"""
    rng = np.random.default_rng(seed)
    names = ["compute", "mixed", "io"]
    counts = [int(round(f * dc.n_servers)) for f in fractions]
    counts[0] += dc.n_servers - sum(counts)
    types = np.array([n for n, c in zip(names, counts) for _ in range(c)])
    rng.shuffle(types)
    return types
