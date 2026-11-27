"""把模拟结果导出为紧凑二进制 + JSON 元数据,供机房平面图网页播放。

二进制布局(小端):
  魔数 "DCSIM1\0"(8B), 之后每帧:
    time f32, inlet[N] f32, freq[N] f32, temp[N] f32, power[N] f32,
    cap[N] f32, util[N] f32, p99[N] f32, reason[N] i8
元数据 JSON 保存排/柜/机器布局、容量、负载类型与回放参数。
"""

import json
import struct

import numpy as np

MAGIC = b"DCSIM1\0\0"


def export_run(path_bin, path_meta, dc, result, cap_reqps, title="",
               frame_stride=1, naive_cap_reqps=None):
    """导出一次模拟。cap_reqps: 当前校正模型下逐机容量(req/s)。"""
    n = dc.n_servers
    if naive_cap_reqps is None:
        naive_cap_reqps = np.full(n, np.nan)
    idx = np.arange(0, len(result.times), frame_stride)
    if idx[-1] != len(result.times) - 1:
        idx = np.append(idx, len(result.times) - 1)

    servers = [{
        "idx": s.idx, "name": s.name, "rack": s.rack_idx,
        "row": s.row_idx, "pos": s.rack_pos,
        "r_thermal": round(s.r_thermal, 4),
        "fan_degraded": s.fan_degraded,
        "load_type": str(result.load_types[s.idx]),
        "cap": round(float(cap_reqps[s.idx]), 1),
        "cap_naive": round(float(naive_cap_reqps[s.idx]), 1),
    } for s in dc.servers]
    racks = [{
        "idx": r.idx, "name": r.name, "row": r.row_idx,
        "cap_w": None if not np.isfinite(r.power_cap_w) else float(r.power_cap_w),
    } for r in dc.racks]
    meta = {
        "title": title, "n_servers": n, "n_racks": dc.n_racks,
        "rows_per_dc": int(dc.row_of_server.max()) + 1,
        "racks_per_row": dc.n_racks // (int(dc.row_of_server.max()) + 1),
        "servers_per_rack": int((dc.rack_membership.sum(axis=1)[0])),
        "dt": result.dt * frame_stride,
        "frames": len(idx),
        "freq_range": [0.8, 3.6],
        "temp_range": [20, 95],
        "slo_ms": 5.0,
        "servers": servers, "racks": racks,
        "inlet_row_base": [22, 24, 26, 29, 32],
    }
    with open(path_meta, "w") as f:
        json.dump(meta, f)

    with open(path_bin, "wb") as f:
        f.write(MAGIC)
        for k in idx:
            f.write(struct.pack("<f", float(result.times[k])))
            for arr in (result.inlet, result.freq, result.temp, result.power,
                        result.util, result.p99_ms):
                arr[k].astype(np.float32).tofile(f)
            cap_reqps.astype(np.float32).tofile(f)
            result.reason[k].astype(np.int8).tofile(f)
    return {"bin": path_bin, "meta": path_meta, "frames": len(idx),
            "bytes": 8 + len(idx) * (4 + 7 * 4 * n + n)}
