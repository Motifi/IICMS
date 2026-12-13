import unittest

import numpy as np

from scripts import motion_probe as mp


class MotionProbeTests(unittest.TestCase):
    def test_doppler_changes_spectrum_only(self):
        sims = [mp.window(mp.pc.DEV[0], g, d, 20) for g, d in [(3, 3), (3, 30), (30, 30)]]
        for sim in sims:
            self.addCleanup(sim.close)
        self.assertEqual(len({mp.initial(s) for s in sims}), 1)
        resolutions = [s.c._radio.fading for s in sims]
        np.testing.assert_allclose(resolutions[1].frequency, resolutions[2].frequency)
        np.testing.assert_allclose(resolutions[1].frequency, 10 * resolutions[0].frequency)
        metrics = []
        for sim in sims:
            sim.advance(np.full(30, 8), 2)
            m = sim.c._last_physical_metrics
            metrics.append(m)
            self.assertTrue(sim.c._radio.aging)
            self.assertGreater(m['csi_age_samples_ms'].min(), 0)
        self.assertEqual(sims[0].scenario(), sims[1].scenario())
        self.assertNotEqual(sims[1].scenario(), sims[2].scenario())
        self.assertLess(metrics[1]['rho2'].mean(), metrics[0]['rho2'].mean())
        np.testing.assert_allclose(metrics[1]['rho2'], metrics[2]['rho2'])

    def test_beam_diagnostics_do_not_change_trajectory(self):
        x, y = [mp.window(mp.pc.DEV[1], 30, 30, 20) for _ in range(2)]
        for sim in (x, y):
            self.addCleanup(sim.close)
        actions = np.array([8, 4, 0] * 10)
        with mp.instrument(x) as counters:
            first = x.advance(actions, 6)
        reference = y.advance(actions, 6)
        for a, b in zip(first, reference):
            np.testing.assert_array_equal(a, b)
        self.assertEqual(x.scenario(), y.scenario())
        self.assertGreater(counters['jt_delivery'], 0.)
        self.assertGreater(counters['jt_interference_relief'], 0.)
        self.assertGreaterEqual(counters['invalidated'], 0.)

    def test_counterfactual_returns_to_common_action(self):
        seed = mp.pc.DEV[2]
        x, y = [mp.window(seed, 15, 15, 40) for _ in range(2)]
        for sim in (x, y):
            self.addCleanup(sim.close)
            sim.advance(np.full(30, 8), 10)
        a = np.full(30, 4)
        b = np.full(30, 8)
        initial = x.scenario()
        first, second = [mp.branch(x, 7, k, a, b) for k in (0, 8)]
        self.assertEqual(initial, x.scenario())
        self.assertEqual(first[2], second[2])
        np.testing.assert_array_equal(a, np.full(30, 4))
        a[7] = 0
        y0 = y.advance(a, 10)[0]
        y1 = y.advance(b, 10)[0]
        np.testing.assert_array_equal(first[0], np.stack([y0, (y0+y1)/2]))

    def test_sampling_and_attribution(self):
        pairs = mp.focal_pairs(mp.pc.DEV[0], 500, 30)
        self.assertEqual(pairs, mp.focal_pairs(mp.pc.DEV[0], 500, 30))
        self.assertEqual(len(pairs), 30)
        self.assertEqual(set(pairs.values()), set(range(30)))
        self.assertGreaterEqual(min(pairs), 1)
        self.assertLess(max(pairs), 49)
        self.assertEqual(sorted(v for g in mp.GROUPS.values() for v in g),
                         list(range(11, len(mp.FEATURES))))
        np.testing.assert_allclose(mp.shapley([0., 3., 7., 14.], 2), [5., 9.])


if __name__ == '__main__':
    unittest.main()
