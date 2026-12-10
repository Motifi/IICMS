import unittest

import numpy as np
from envs.paper_downlink import feasible_rates
from scripts.qos_candidate_radio import ap_weakest_ratio, intervention_targets, weakest_margin


class QosCandidateTest(unittest.TestCase):
    def test_ap_minimum_matches_shared_projection_and_ignores_inactive_aps(self):
        rng = np.random.default_rng(17)
        for _ in range(20):
            air = rng.uniform(0,20,(9,8))
            serves = rng.random((9,8,6)) < .35
            serves[:,:,0] = True
            serves[:,:,-1] = False
            req = rng.uniform(.05,.5,8)
            cap = rng.uniform(5,15,6)
            got = ap_weakest_ratio(air, serves, req, cap, xi=1.4)
            actual = np.stack([feasible_rates(u,s,cap,1.4)[0] for u,s in zip(air,serves)])
            np.testing.assert_allclose(got,(actual/req).min(axis=1),rtol=1e-14)
            np.testing.assert_allclose(weakest_margin(actual[0],actual,req),(actual-req).min(axis=1))

    def test_zero_offered_and_zero_capacity(self):
        air=np.array([0.,4.])
        req=np.ones(2)
        mask=np.array([[1,0,0],[0,1,0]],bool)
        self.assertEqual(ap_weakest_ratio(air,mask,req,np.array([0.,0.,0.])),0.)
        self.assertEqual(ap_weakest_ratio([2.,4.],mask,req,np.zeros(3)),0.)
        with self.assertRaises(ValueError):
            ap_weakest_ratio(air,np.zeros_like(mask),req,np.ones(3))

    def test_targets_use_only_report_and_known_requirements(self):
        obs = np.zeros((3,4,16))
        obs[:,-1,0]=[.02,.03,.04]
        obs[:,-1,11:16]=[[2,3,4,5,6],[2,3,4,7,8],[8,9,10,11,12]]
        requirements=np.array([1.,2.5,1.])
        focal,pair,overlap=intervention_targets(obs,requirements,0,0)
        self.assertEqual(focal,1)
        np.testing.assert_equal(pair,[1,0])
        self.assertEqual(overlap,3)
        self.assertEqual(intervention_targets(obs,requirements,0,1)[0],0)
