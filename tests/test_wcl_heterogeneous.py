"""Mixed-speed forecast checks under a stationary isotropic reference distribution."""
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.wcl_heterogeneous import (IndividualSpeeds, GroupForecast, configure,
                                       group_filters, individual_exact_filters, individual_filters, mixed_motion)
from scripts.wcl_predict import PilotHistory, isotropic
from scripts.wcl_window import StudyWindow, Radio, rule


class MixedForecast(unittest.TestCase):
    def test_individual_and_mixture_coincide_for_identical_spectra_at_grid_node(self):
        beta = np.full((6,3),.2)
        speed = (13.,24.,13.,24.,13.,24.)
        hist = PilotHistory(2,1,3,.0025,.0010715,1.9,8)
        # Noise fraction exactly 0.25 for each reused pilot.
        w,reduce = group_filters(beta,.2,speed,hist,8)
        w2,reduce2 = individual_filters(beta,.2,speed,hist,8)
        np.testing.assert_allclose(w,w2,atol=1e-6)
        np.testing.assert_allclose(reduce,reduce2,atol=1e-6)

    def test_unbinned_reference_matches_group_for_unequal_gains_but_common_speed(self):
        beta = np.array([[.01,.05],[.1,2.],[5.,.09],[1.2,.5],[.3,.1],[.04,.09]])
        speeds = (11.,20.,11.,20.,11.,20.)
        history = PilotHistory(2,1,2,.0025,.0010715,1.9,16)
        for noise in (.03,1e-6):
            a = group_filters(beta,noise,speeds,history,16)
            b = individual_exact_filters(beta,noise,speeds,history,16)
            for x,y in zip(a,b):
                np.testing.assert_allclose(x,y,atol=2e-6,rtol=1e-6)

    def test_adaptation_uses_scalar_path_on_common_motion(self):
        a = StudyWindow('main',87501,40,15.,Radio())
        b = StudyWindow('main',87501,40,15.,Radio())
        self.addCleanup(a.close)
        self.addCleanup(b.close)
        configure(b,87501,15.,'base','adaptive')
        for _ in range(4):
            act = rule(a.c,'greedy')
            for x,y in zip(a.step(act),b.step(act)):
                np.testing.assert_array_equal(x,y)
        self.assertEqual(b.radio.forecast.predictor.speed,15.)
        self.assertEqual(a.side_bits,b.side_bits)

    def test_wiener_normal_equations_and_excess_risk(self):
        beta = np.array([[1.,.1],[2.,.5],[.4,.6]])
        speed = (4.,14.,23.)
        n,noise = 8,.08
        hist = PilotHistory(1,1,2,.0025,.0010715,1.9,n)
        w,gain = group_filters(beta,noise,speed,hist,n)
        t = np.arange(n)*hist.block
        R = np.stack([isotropic(v,hist.carrier,t[:,None]-t) for v in speed])
        H = np.stack([isotropic(v,hist.carrier,t+hist.delay) for v in speed],axis=1)
        for site in range(2):
            c = np.sum(beta[:,site,None,None]*R,0)+noise*np.eye(n)
            c /= beta[:,site].sum()+noise
            W = w[0,site].T
            np.testing.assert_allclose(c@W,H,atol=1e-6)
            np.testing.assert_allclose(gain[:,0,site],(H*W).sum(0),atol=1e-6)
            alt = np.zeros_like(W)
            alt[0] = H[0] # optimal single-observation predictor for each UE
            def risk(x):
                return (x*(c@x)-2*x*H).sum(0)
            difference = risk(alt)-risk(W)
            self.assertTrue((difference>0).all())
            np.testing.assert_allclose(difference,((alt-W)*(c@(alt-W))).sum(0),atol=1e-6)

    def test_waypoint_outlier_is_not_true_speed(self):
        speed = IndividualSpeeds()
        p = np.zeros((2,2))
        for i,v in enumerate([0.,.8,.8,.02,.8,.8]):
            p[:,0] += v*np.array([1.,2.])
            est = speed(SimpleNamespace(measured_at=i*.1,xy=p))
        self.assertEqual(est,(8.,16.))

    def test_mixed_prefix_invariance(self):
        w = StudyWindow('main',87509,20,12,Radio())
        self.addCleanup(w.close)
        mixed_motion(w,87509,12.)
        rng = np.random.default_rng(42)
        obs = rng.normal(size=(9,10,30,4)) + 1j*rng.normal(size=(9,10,30,4))
        beta = rng.uniform(.01,1.,size=(9,30,30))
        def predict():
            f = GroupForecast(w.radio,1.9,6)
            f.speeds = tuple(w.c._speed)
            return f.observe(0.,obs,beta,.01)
        a = predict()
        obs[6:] += 100.
        beta[6:] *= 2.
        b = predict()
        for u,v in zip(a,b):
            np.testing.assert_array_equal(u[:6],v[:6])

    def test_mixed_replay_charges_causal_speed_vector(self):
        a = StudyWindow('main',87519,30,24.,Radio(8))
        b = StudyWindow('main',87519,30,24.,Radio(8))
        self.addCleanup(a.close)
        self.addCleanup(b.close)
        configure(a,87519,24.,'mixed96','common')
        configure(b,87519,24.,'mixed96','group')
        self.assertEqual(a.first.hexdigest(),b.first.hexdigest())
        self.assertEqual(a.radio.fading.coefficients.shape[-1],96)
        self.assertAlmostEqual(b.c._speed.max(),30.)
        self.assertAlmostEqual(b.c._speed.min(),18.)
        np.testing.assert_allclose(b.radio.fading.doppler,b.c._speed*1.9e9/299792458.)
        act = rule(a.c,'greedy')
        ra,la = a.step(act)
        rb,lb = b.step(act)
        np.testing.assert_array_equal(ra,rb)
        np.testing.assert_array_equal(la,lb)
        self.assertIsNone(b.radio.forecast.speeds)
        a.step(act)
        b.step(act)
        self.assertEqual(b.radio.forecast.side_bits,30*(16+30)*8)
        self.assertEqual(a.scenario(),b.scenario())
        with self.assertRaises(ValueError):
            mixed_motion(b,87519,24.)
