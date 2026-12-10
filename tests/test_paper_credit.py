import unittest
import torch
from algorithms.algorithm.paper_credit import peer_counts, crossfit_baseline
from algorithms.algorithm.paper_batched_ppo import train_paper_batch
from test_paper_batched_ppo import fixture


class PeerCreditTests(unittest.TestCase):
    def test_own_action_excluded_and_primary_masked(self):
        obs = torch.zeros(3, 6, 64)
        obs[:, :, -5] = torch.tensor([1,1,0])[:,None]
        actions = torch.zeros(3,6,1,dtype=torch.long)
        before = peer_counts(obs,actions,9)
        actions[0] = 2
        after = peer_counts(obs,actions,9)
        torch.testing.assert_close(before[0],after[0])
        self.assertTrue((after[1,:,11] == 1).all())
        self.assertTrue((after[2,:,9:] == 0).all())

    def test_no_same_trajectory_targets_and_predictable_credit_removed(self):
        rng = torch.Generator().manual_seed(43)
        x = torch.randn(3,100,5,generator=rng)
        y = 10*x[:,:,:1] + .1*torch.randn(3,100,1,generator=rng)
        active = torch.ones_like(y)
        baseline = crossfit_baseline(x,y,active,2)
        self.assertLess((y-baseline).std(),.2*y.std())
        y[:,::2] += 200*x[:,::2,1:2]
        other = crossfit_baseline(x,y,active,2)
        torch.testing.assert_close(baseline[:,::2],other[:,::2])

    def test_batched_update(self):
        trainers, buffers = fixture("transformer",torch.device("cpu"),workers=2)
        before = trainers[0].policy.actor.act.action_out.linear.weight.detach().clone()
        train_paper_batch(trainers,buffers,share_actor=True,peer_baseline=True)
        weight = trainers[0].policy.actor.act.action_out.linear.weight
        self.assertTrue(torch.isfinite(weight).all() and not torch.equal(weight,before))
