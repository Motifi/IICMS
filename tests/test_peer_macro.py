from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from scripts import peer_control as control
from scripts.peer_control import Window, baseline, original_obs
from scripts.peer_models import make_actor, make_critic
from scripts.peer_study import build, checked_step
from scripts.peer_train import gae


class MacroDecisionTest(unittest.TestCase):
    def simulation(self, static=False):
        sim = Window('main', 76441, 10, static)
        self.addCleanup(sim.close)
        return sim

    def test_matches_base_step_and_own_gated_reward(self):
        sim = self.simulation()
        env,_ = build('main',76441,'matrix',10)
        self.addCleanup(env.close)
        self.assertTrue(np.all((sim.c._rate_req_mbps >= 2)&(sim.c._rate_req_mbps <= 20)))
        self.assertGreater(np.ptp(sim.c._rate_req_mbps), 0.)
        np.testing.assert_array_equal(sim.c.mu,env.env.mu)
        action = baseline(sim.c,'greedy')
        peak = np.zeros(5)
        rates, individual = [], []
        for _ in range(5):
            m = checked_step(env,action,sim.eye,peak)
            rates.append(m['rate']/1e6)
            clusters = [np.flatnonzero(row) for row in env.env._radio.schedule.serving]
            individual.append(sim.c._paper_reward(m['rate'],m['applied_mode'],clusters,m['offered_load']))
        y, r, _ = sim.advance(action,5)
        np.testing.assert_allclose(y,np.mean(rates,axis=0),rtol=1e-10)
        np.testing.assert_allclose(r,np.mean(individual,axis=0),rtol=1e-10)
        np.testing.assert_allclose(peak,sim.peaks)
        with self.assertRaises(ValueError):
            sim.advance(action,6)

    def test_features_use_only_delivered_reported_copies(self):
        sim = self.simulation()
        c = sim.c
        initial = original_obs(c)
        self.assertEqual(initial.shape,(30,11))
        sim.advance(np.zeros(30,dtype=int),1)
        np.testing.assert_array_equal(initial,original_obs(c))
        sim.advance(np.zeros(30,dtype=int),3)
        r = c._radio_report
        self.assertLess(r.measured_at,c._radio.time)
        frame = original_obs(c)
        order = c._candidate_ap_order()
        np.testing.assert_allclose(frame[:,6:],r.metrics['fronthaul_delivered_copies_bits'][order]/1e6)
        np.testing.assert_allclose(frame[:,0],r.metrics['rate']/1e8)
        actions = baseline(c,'rssi-dc')
        with patch.object(c,'mu',None),patch.object(c,'users_xy',None),patch.object(c,'_radio',None):
            np.testing.assert_array_equal(frame,original_obs(c))
            np.testing.assert_array_equal(actions,baseline(c,'rssi-dc'))

    def test_dynamic_rssi_uses_the_latest_reported_ranking(self):
        c = self.simulation().c
        order = c._candidate_ap_order().copy()
        c._radio_report.gain[:] = 1.
        c._radio_report.gain[np.arange(30),order[:,1]] = np.tile([2.,100.,1000.],10)
        np.testing.assert_array_equal(c._candidate_ap_order()[:,0],order[:,1])
        np.testing.assert_array_equal(baseline(c,'rssi-dc'),np.tile([0,4,8],10))
        with self.assertRaises(ValueError):
            baseline(c,'rssi-sc')

    def test_static_rssi_is_not_an_allowed_policy(self):
        self.assertEqual([n for n in control.BASELINES if n.startswith('rssi')],['rssi-dc'])
        c = self.simulation(static=True).c
        order = c._candidate_ap_order().copy()
        c._radio_report.gain[:] = 1.
        c._radio_report.gain[np.arange(30),order[:,1]] = 1000.
        np.testing.assert_array_equal(order,c._candidate_ap_order())
        with self.assertRaises(ValueError):
            baseline(c,'rssi-sc')
        with self.assertRaises(ValueError):
            baseline(c,'rssi-dc')
        with TemporaryDirectory() as tmp:
            root = Path(tmp)/'invalid'
            argv = ['peer_control.py','--root',str(root),'--policies','rssi-sc:10']
            with patch('sys.argv', argv), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as err:
                control.main()
            self.assertEqual(err.exception.code, 2)
            self.assertFalse(root.exists())

    def test_original_independent_mlp_and_central_value(self):
        actor = make_actor('paper')
        critic = make_critic()
        self.assertEqual(tuple(actor.layers[0].weight.shape),(30,11,32))
        self.assertEqual(tuple(critic.layers[0].weight.shape),(30,330,32))
        x = torch.randn(3,30,11)
        y = actor(x)
        self.assertEqual(tuple(y.shape),(3,30,9))
        self.assertEqual(tuple(critic(x).shape),(3,30))
        y[:,2].sum().backward()
        for param in actor.parameters():
            self.assertEqual(torch.count_nonzero(param.grad[3:]).item(),0)
        x[:,0] += 1
        torch.testing.assert_close(actor(x)[:,1:],y[:,1:])

    def test_gae_terminates_each_trajectory(self):
        r = torch.tensor([[1.,2.],[2.,4.],[4.,8.]])
        v = torch.full_like(r,1.25)
        a,returns = gae(r,v,.5,1.)
        torch.testing.assert_close(returns,torch.tensor([[3.,6.],[4.,8.],[4.,8.]]))
        torch.testing.assert_close(a,returns-v)
