from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from scripts.peer_control import Window, baseline, write
from scripts.peer_credit import changes, diagnose, estimator, improved_labels
from scripts.peer_interventions import alternative, generate


class PeerInterventionTest(unittest.TestCase):
    def test_clone_is_independent_and_replays_factual_action(self):
        sim = Window('main',86113,10)
        self.addCleanup(sim.close)
        a = baseline(sim.c,'greedy')
        sim.advance(a,2)
        a = baseline(sim.c,'greedy')
        before = sim.scenario()
        y,v,h = alternative(sim,a,2)
        self.assertEqual(before,sim.scenario())
        self.assertEqual(sim.t,2)
        r,t,_ = sim.advance(a,2)
        self.assertEqual(h,sim.scenario())
        np.testing.assert_allclose(y,r)
        np.testing.assert_allclose(v,t)

    def test_matched_greedy_actions_have_zero_increment(self):
        candidates = list(range(9))
        x,p,act,out,user = generate(('main',86072,2,3,candidates))
        self.assertEqual(x.shape[:2],(3,5))
        self.assertEqual(p.shape,(3,11))
        self.assertEqual(len(set(user)),3)
        np.testing.assert_allclose(changes(out)[np.arange(3),act],0.)

    def test_diagnostic_uses_chosen_action_and_counts_abstentions(self):
        estimate = torch.tensor([[3.,1.],[1.,2.],[0.,1.],[3.,0.]])
        actual = torch.tensor([[-1.,5.],[0.,3.],[0.,6.],[0.,2.]])
        result = diagnose(estimate,actual,torch.tensor([4,8,8,8]),torch.tensor([8,4]),1.)
        self.assertEqual(result['switches'],2)
        self.assertEqual(result['losses'],1)
        self.assertEqual(result['mean_mbps'],.5)

    def test_relabeling_respects_margin_and_retains_training_rng(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            src = dict(panel='main',period=10,seeds=[86011],candidates=[8,4,0,1])
            write(folder/'config.json',dict(protocol='peer-credit-v1',source=src))
            net = estimator(8,4)
            for p in net.parameters():
                p.data.zero_()
            net[-1].bias.data[1] = .2
            torch.save(dict(mean=torch.zeros(8),std=torch.ones(8),models=[net.state_dict()],
                            candidates=torch.tensor(src['candidates'])),folder/'features.pt')
            x = np.ones((2,30,2,4),dtype=np.float32)
            y = np.full((2,30),8)
            rng = torch.get_rng_state().clone()
            np.testing.assert_array_equal(improved_labels(folder,src,x,y,1.),np.full_like(y,4))
            np.testing.assert_array_equal(improved_labels(folder,src,x,y,3.),y)
            self.assertTrue(torch.equal(torch.get_rng_state(),rng))
            with self.assertRaises(ValueError):
                improved_labels(folder,src | dict(panel='stress'),x,y,0.)
