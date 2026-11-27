"""一次性跑完全部 4 个任务并导出页面回放数据。

输出:
  outputs/task1..4_*.json     结构化实验报告
  outputs/viz_*.bin/.json     两个回放场景(持续满载、4 小时真实流量)
"""
import json
import os

import numpy as np

from dcsim.capacity import per_machine_capacity, traffic_weights
from dcsim.engine import Engine
from dcsim.viz_export import export_run

from .common import OUT, build_world
from . import task1, task2, task3, task4


def main():
    summary = {}

    print("== 任务1:持续满载降频推演 ==")
    r1, res_sustain, model1 = task1.run()
    summary["task1"] = r1["accuracy"]
    print(json.dumps(r1["accuracy"], ensure_ascii=False))

    print("== 任务2:遥测诊断 ==")
    r2, _, _ = task2.run()
    summary["task2"] = {k: v["metrics"] for k, v in r2["scenarios"].items()}
    print(json.dumps(summary["task2"], ensure_ascii=False))

    print("== 任务3:压测偏差 ==")
    r3, _, _ = task3.run()
    summary["task3"] = r3["summary"]
    print(json.dumps(r3["summary"], ensure_ascii=False))

    print("== 任务4:容量规划与分流验证 ==")
    r4, (res_equal, res_weighted), model4 = task4.run()
    summary["task4"] = {"fleet_sizing": r4["fleet_sizing"],
                        "validation": r4["validation_4h"]}
    print(json.dumps(r4["validation_4h"], ensure_ascii=False))

    print("== 导出可视化回放数据 ==")
    dc, lt = build_world()
    cap_model = per_machine_capacity(dc, lt)
    caps = cap_model["cap_reqps"]
    naive_caps = cap_model["naive_cap_reqps"]

    # 场景一:持续满载 3 小时(降频发展全过程),60s 一帧
    e1 = export_run(
        os.path.join(OUT, "viz_sustain.bin"),
        os.path.join(OUT, "viz_sustain.meta.json"),
        dc, res_sustain, caps,
        title="持续满载 3 小时:进风温度/功耗上限驱动的降频过程",
        frame_stride=1, naive_cap_reqps=naive_caps)
    print("sustain frames:", e1["frames"], "size MB:", round(e1["bytes"] / 1e6, 1))

    # 场景二:4 小时真实昼夜流量(加权分流),120s 一帧
    e2 = export_run(
        os.path.join(OUT, "viz_diurnal.bin"),
        os.path.join(OUT, "viz_diurnal.meta.json"),
        dc, res_weighted, caps,
        title="4 小时真实流量(加权分流):降频机器少分流后的运行状态",
        frame_stride=1, naive_cap_reqps=naive_caps)
    print("diurnal frames:", e2["frames"], "size MB:", round(e2["bytes"] / 1e6, 1))

    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("\n全部完成,报告与回放数据位于", OUT)


if __name__ == "__main__":
    main()
