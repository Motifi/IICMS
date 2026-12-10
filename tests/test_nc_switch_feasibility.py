import itertools
import unittest

import numpy as np
from envs.paper_downlink import feasible_rates, paper_beams
from envs.physical_downlink import Schedule, downlink_links
from scripts.nc_switch_feasibility import certify


class TopLBoundTest(unittest.TestCase):
    def test_two_mandatory_jt_copies_exhaust_the_same_ap(self):
        order = np.array([[0, 1], [0, 1]])
        gain = np.array([[.3, 2], [.3, 2]])
        result = certify(order, gain, np.ones(2), np.array([3., 1.5]), 1., 1., 1e6)
        self.assertEqual(result.reason, 'mandatory_payload')
        self.assertEqual(list(result.widths), [2, 2])

    def test_all_feasible_joint_actions_obey_bound(self):
        rng = np.random.default_rng(814)
        modes = [(2, 1), (1, 2), (0, 2), (0, 3)]
        saw_possible = saw_impossible = False
        for target in (.05, .5, 2., 10.):
            order = np.stack([rng.permutation(3) for _ in range(3)])
            h = rng.normal(size=(3, 3, 2)) + 1j * rng.normal(size=(3, 3, 2))
            req = np.full(3, target)
            cap = np.full(3, 4.)
            result = certify(order, (abs(h)**2).sum(-1), req, cap, 1., 1., 1e6)
            saw_impossible |= bool(result.reason)
            for choices in itertools.product(modes, repeat=3):
                mode, width = np.array(choices).T
                clusters = [o[:w] for o, w in zip(order, width)]
                sch = Schedule.from_clusters(mode, clusters, 3)
                w = paper_beams(h, sch, 1., 1.)
                air = np.log2(1 + downlink_links(h, w, 1., 'power')[2])
                rates = feasible_rates(air, sch.serving, cap, 1.)[0]
                if (rates >= req).all():
                    saw_possible = True
                    self.assertFalse(result.reason)
                    self.assertTrue((sch.serving.sum(axis=1) >= result.widths).all())
        self.assertTrue(saw_possible and saw_impossible)
