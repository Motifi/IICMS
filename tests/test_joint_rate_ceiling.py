import itertools
import unittest

import numpy as np
from envs.paper_downlink import paper_beams, feasible_rates
from envs.physical_downlink import Schedule, downlink_links
from scripts.bound_paper_joint_actions import envelope


class JointRateCeilingTest(unittest.TestCase):
    def test_all_profiles_in_small_system(self):
        rng = np.random.default_rng(7527)
        order = np.array([[0,1],[0,2],[1,2]])
        for capacity in ([9,15,21], [400,400,400], [4,100,60]):
            caps = np.asarray(capacity)
            h, hhat = (rng.normal(size=(3,3,2)) + 1j*rng.normal(size=(3,3,2)) for _ in range(2))
            bound, transport = envelope(h, order, caps, 1., .1, 2e7)
            self.assertLessEqual(bound, transport)
            for modes in itertools.product(range(3), repeat=3):
                s = Schedule.from_clusters(modes,order,3)
                beams = paper_beams(hhat,s,1.,.1)
                sinr = downlink_links(h,beams,.1,"power")[2]
                rate = feasible_rates(20*np.log2(1+sinr),s.serving,caps,1.)[0].sum()
                self.assertLessEqual(rate,bound+1e-8)
