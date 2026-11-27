"""物理模型与引擎的单元测试。运行: python3 -m pytest tests/ -q 或直接执行本文件。"""
import unittest

import numpy as np

from dcsim.engine import Engine, REASON_POWER, REASON_THERMAL
from dcsim.physics import (F_TURBO, capacity_reqps, power_w,
                           steady_state, thermal_step, time_to_threshold)
from dcsim.topology import build_datacenter, assign_load_types


class PhysicsTests(unittest.TestCase):
    def test_power_cubic_law(self):
        p1 = power_w(3.0, 1.0)
        p2 = power_w(3.6, 1.0)
        self.assertAlmostEqual(p2 - 70, (p1 - 70) * 1.2 ** 3, places=4)

    def test_thermal_inertia_relaxation(self):
        # 恒定功率下温度按指数趋近稳态,3 个时间常数后到达 95%
        t0, inlet, p, r = 30.0, 22.0, 400.0, 0.11
        t_ss = inlet + r * p
        t = t0
        tau = 480.0
        for _ in range(int(3 * tau)):
            t = thermal_step(t, inlet, p, r, dt=1.0)
        self.assertAlmostEqual(t, t_ss, delta=0.05 * (t_ss - t0))

    def test_time_to_threshold_matches_simulation(self):
        inlet, r = 32.0, 0.11
        ttt = time_to_threshold(inlet, inlet, power_w(F_TURBO, 1.0), r)
        t = inlet
        steps = 0
        while t < 85.0 and steps < 10000:
            t = thermal_step(t, inlet, power_w(F_TURBO, 1.0), r, 1.0)
            steps += 1
        self.assertAlmostEqual(ttt, steps, delta=15)

    def test_steady_state_hot_row_throttles(self):
        cold = steady_state(22.0, 0.11, np.inf)
        hot = steady_state(32.0, 0.11, np.inf)
        self.assertFalse(cold["thermal_limited"])
        self.assertTrue(hot["thermal_limited"])
        self.assertLess(hot["f_ghz"], F_TURBO)
        # 稳态自洽:温度与功率-热阻方程一致
        self.assertAlmostEqual(hot["temp_c"],
                               32.0 + 0.11 * hot["power_w"], delta=0.5)

    def test_power_cap_binds_before_heat(self):
        ss = steady_state(32.0, 0.11, 2.41)
        self.assertTrue(ss["power_limited"])
        self.assertFalse(ss["thermal_limited"])
        self.assertLess(ss["f_ghz"], 2.6)

    def test_capacity_monotone_in_freq(self):
        for lt in ("compute", "mixed", "io"):
            c_lo = capacity_reqps(2.4, lt)
            c_hi = capacity_reqps(3.6, lt)
            self.assertGreater(c_hi, c_lo)
        # IO 型对频率不敏感(等待占主导),计算型最敏感
        d_io = capacity_reqps(3.6, "io") - capacity_reqps(2.4, "io")
        d_cpu = capacity_reqps(3.6, "compute") - capacity_reqps(2.4, "compute")
        self.assertLess(d_io, d_cpu)


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.dc = build_datacenter(seed=42)
        self.lt = assign_load_types(self.dc)

    def test_capped_rack_throttles_immediately(self):
        capped = np.flatnonzero(np.isfinite(
            self.dc.rack_caps[self.dc.rack_of_server]))[:8]
        res = Engine(self.dc, self.lt, seed=3).run(
            np.zeros((300, self.dc.n_servers)), log_every=30,
            sustained_servers=capped)
        self.assertTrue((res.reason[-1, capped] == REASON_POWER).all())
        # 机柜总功耗不超过上限
        rack_idx = self.dc.rack_of_server[capped[0]]
        self.assertLessEqual(res.rack_power[-1, rack_idx],
                             self.dc.rack_caps[rack_idx] * 1.02)

    def test_thermal_throttle_needs_time(self):
        # 热排退化机:短窗不触发,长窗触发
        hot_deg = np.flatnonzero(
            (self.dc.row_of_server == 4) &
            np.array([s.fan_degraded for s in self.dc.servers]))
        self.assertGreater(len(hot_deg), 0)
        i = hot_deg[0]
        short = Engine(self.dc, self.lt, seed=4).run(
            np.zeros((600, self.dc.n_servers)), log_every=60,
            sustained_servers=[i])
        long = Engine(self.dc, self.lt, seed=4).run(
            np.zeros((7200, self.dc.n_servers)), log_every=300,
            sustained_servers=[i])
        self.assertEqual(short.reason[-1, i], 0)
        self.assertEqual(long.reason[-1, i], REASON_THERMAL)

    def test_overload_produces_timeouts_not_unbounded_queue(self):
        res = Engine(self.dc, self.lt, seed=5).run(
            np.full((600, self.dc.n_servers), 9000.0), log_every=60)
        self.assertTrue((res.timeout_rate[-1] > 0).any())
        self.assertTrue(np.isfinite(res.p99_ms).all())

    def test_determinism(self):
        a = Engine(self.dc, self.lt, seed=9).run(
            np.full((300, self.dc.n_servers), 1500.0), log_every=50)
        b = Engine(self.dc, self.lt, seed=9).run(
            np.full((300, self.dc.n_servers), 1500.0), log_every=50)
        np.testing.assert_array_equal(a.freq, b.freq)
        np.testing.assert_array_equal(a.temp, b.temp)


if __name__ == "__main__":
    unittest.main(verbosity=2)
