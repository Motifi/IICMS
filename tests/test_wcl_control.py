"""Policy improvement, panel separation and telemetry tests."""
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.wcl_data import context, intervention
from scripts.wcl_eval import build, check_pairing, metrics
from scripts.wcl_policy import expand, Controller
from scripts.wcl_predict import ReportSpeed
from scripts.wcl_value import State, improve
from scripts.wcl_window import StudyWindow, Radio, rule


class Coordination(unittest.TestCase):
    def setUp(self):
        self.w = StudyWindow('main',87509,20,15,Radio())
        self.addCleanup(self.w.close)
        self.c = self.w.c

    def test_batch_agrees_with_independent_candidates(self):
        s = State(context(self.c,ReportSpeed()))
        act = np.random.default_rng(12).integers(9,size=(12,30))
        x = s.features(act)
        self.assertEqual(x.shape,(12,30,126))
        self.assertTrue(np.isfinite(x).all())
        np.testing.assert_allclose(x, np.concatenate([s.features(a) for a in act]))
        with self.assertRaises(ValueError):
            s.features(act-9)

    def test_ue_permutation_respects_pilot_assignment(self):
        obs = context(self.c,ReportSpeed())
        order = np.roll(np.arange(30),10)
        action = np.random.default_rng(12).integers(9,size=(2,30))
        left = State(obs).features(action)
        shifted = dict(obs)
        for key in ('gain','rate','previous'):
            shifted[key] = shifted[key][order]
        right = State(shifted).features(action[:,order])
        np.testing.assert_allclose(left[:,order],right,atol=3e-5)

    def test_state_ignores_hidden_variables(self):
        c = self.c
        before = context(c,ReportSpeed())
        actor = Controller(expand(dict(name='x',start='greedy',response='analytic'),[827])[0])
        a = actor(c)
        c.users_xy[:] = -1
        c._radio.fading.coefficients[:] = 0
        c._radio.payload.serving[:] = False
        after = context(c,ReportSpeed())
        for k in after:
            np.testing.assert_array_equal(before[k],after[k])
        np.testing.assert_array_equal(a,actor(c))

    def test_intervention_changes_one_or_two_requests(self):
        rng = np.random.default_rng(91)
        a = rule(self.c,'greedy')
        order = self.c._candidate_ap_order()
        counts = set()
        for _ in range(40):
            b = intervention(self.c,a,rng)
            ids = np.flatnonzero(a!=b)
            counts.add(len(ids))
            if len(ids)==2:
                self.assertTrue(set(order[ids[0],:2]) & set(order[ids[1],:2]))
        self.assertEqual(counts,{1,2})

    def test_simultaneous_changes_must_improve_total_objective(self):
        # Each user's solo change looks profitable. Jointly changing two
        # requests would be worse than the initial configuration.
        def response(state, a):
            n = (a == 1).sum(1)
            return ((a == 1)*2. - (n > 1)[:,None]*10.)
        state = SimpleNamespace(g=[1])
        base = np.zeros(30,dtype=int)
        out = improve(state,base,response,3,choices=[0,1])
        self.assertEqual(out.sum(),1)
        self.assertEqual(base.sum(),0)
        np.testing.assert_array_equal(base,improve(state,base,response,1,choices=[0,1],tolerance=3.))
        with self.assertRaises(ValueError):
            improve(state,base,response,1,choices=[1,1])


class Trials(unittest.TestCase):
    def test_development_cannot_open_retired_or_new_blind_layouts(self):
        cfg = [dict(name='nc',start='NC')]
        for layout in (93000,27630000,31500100,31520000,31530000,31540000):
            with self.assertRaises(ValueError):
                build('development',cfg,[layout],[3],[827],500)
        with self.assertRaises(ValueError):
            build('validation',cfg,[31520000],[3],[827],10000)
        with self.assertRaises(ValueError):
            build('confirmation',cfg,[31530000],[3],[827],10000)
        dev = build('development',cfg,[31510042],[3],[827,137,431],500)
        self.assertEqual([a['seed'] for a in dev['arms']],[0])
        with self.assertRaises(ValueError):
            build('development',cfg*2,[87501],[3],[827],500)

    def test_geometry_and_rng_checks_are_distinct(self):
        r = dict(layout=1,speed=3,first='a',scenario='b')
        check_pairing([r,dict(r,speed=15,scenario='c')])
        for bad in (dict(r,scenario='c'),dict(r,speed=15,first='x')):
            with self.assertRaises(ValueError):
                check_pairing([r,bad])

    def test_count_action_changes_per_decision_boundary(self):
        a = np.array([[0,4,8]*10,[1,4,8]*10])
        rates = np.arange(60.).reshape(2,30)
        row = metrics(a,rates,np.ones((2,4)),np.ones(2))
        self.assertAlmostEqual(row['change'],1/3)
        self.assertAlmostEqual(row['mbps'],rates.sum()/2)
        self.assertAlmostEqual(row['p05'],np.percentile(rates.mean(0),5))
        self.assertAlmostEqual(row['jt']+row['cb']+row['nc'],1.)
