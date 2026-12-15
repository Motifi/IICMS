"""Negative controls for mismatch experiments."""
import unittest
from types import SimpleNamespace

import numpy as np

from scripts.wcl_beams import PriceUpdate, Precoders
from scripts.wcl_eval import expand_trials
from scripts.wcl_sensitivity import bandwidth_error, NoPeerVariance, UpperSpeed, request


class Sensitivity(unittest.TestCase):
    def test_without_selective_protection_cb_does_not_change_the_beams(self):
        rng = np.random.default_rng(380)
        h = rng.normal(size=(4,2,4))+1j*rng.normal(size=(4,2,4))
        e = np.full((4,2),.3)
        serving = np.array([[1,1],[1,0],[0,1],[1,0]],bool)
        protection = np.array([[0,0],[0,.3],[.2,0],[0,.7]])
        for spatial in ('full','local','priced'):
            rule = PriceUpdate(Precoders(spatial=spatial))
            rule.price = np.array([.2,.4,.8,.3])
            def beams(mask):
                return rule.compute(h,e,serving,mask,{0:(h,e)},.2,1e-6)
            same = np.array_equal(beams(protection),beams(np.zeros_like(protection)))
            self.assertEqual(same,spatial!='priced')

    def test_invalid_arms_rejected_before_queueing(self):
        for fields in [dict(predictor='calibrated',taps=8),dict(suppress_cb=True),
                       dict(suppress_cb=1,precoder={'spatial':'full'})]:
            with self.assertRaises(ValueError):
                list(expand_trials([dict(name='x',start='greedy',**fields)],[827],'base'))

    def test_cb_suppression_is_explicit_and_preserves_jt(self):
        arm = dict(suppress_cb=True,radio=dict(precoder=dict(spatial='full')))
        original = np.arange(9)
        actual = request(lambda c:original,None,arm)
        np.testing.assert_array_equal(original,np.arange(9))
        np.testing.assert_array_equal(actual,[0,1,2,3,8,8,8,8,8])
        np.testing.assert_array_equal(request(lambda c:original,None,{}),original)
        arm['radio']['precoder']['spatial'] = 'priced'
        with self.assertRaises(ValueError):
            request(lambda c:original,None,arm)

    def test_balanced_heldout_bias_grid(self):
        offsets = np.array([bandwidth_error(i) for i in range(31510060,31510072)])
        self.assertFalse(np.any(np.isclose(4*offsets,np.rint(4*offsets))))
        self.assertEqual(len(set(offsets)),12)
        self.assertEqual(sorted(offsets),sorted(-offsets))
        with self.assertRaises(ValueError):
            bandwidth_error(31530000)

    def test_conservative_rule_uses_only_displacement(self):
        speed = UpperSpeed()
        self.assertIsNone(speed(SimpleNamespace(xy=np.zeros((2,2)),measured_at=.1)))
        for j in range(1,5):
            result = speed(SimpleNamespace(xy=np.array([[1.5*j,0.],[0.,1.5*j]]),measured_at=.1+j*.1))
            self.assertEqual(result,16.)

    def test_joint_power_is_independent_of_all_exchanged_error_fields(self):
        rng = np.random.default_rng(222)
        power = NoPeerVariance(Precoders())
        power.price = np.ones(3)
        h = rng.normal(size=(3,2,4))+1j*rng.normal(size=(3,2,4))
        e = np.ones((3,2))
        serving = np.array([[1,1],[1,0],[0,1]],bool)
        def beams(remote):
            return power.compute(h,e,serving,np.zeros_like(e),{0:(h,remote)},.2,.001)
        first = beams(e)
        np.testing.assert_array_equal(first,beams(e*np.nan))
        np.testing.assert_allclose((abs(first)**2).sum((0,2)),.2,atol=1e-7)
