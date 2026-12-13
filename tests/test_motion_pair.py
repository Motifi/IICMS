"""Synthetic checks of same-layout paired PPO. No environment or artifacts."""
from copy import deepcopy
from itertools import product
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from scripts.motion_data import SPEEDS
from scripts.motion_model import Actor
from scripts.motion_pair import paired, schedule
from scripts.peer_train import gae, sample, update


def team_batch(mbps):
    """Use the exact reward and throughput slots of peer_train.sample."""
    return [None]*5 + [(mbps/600.)[..., None].expand(-1, -1, 30), mbps]


class FakePipe:
    """One in-memory worker. Both replicas observe the same exogenous input."""
    def __init__(self):
        self.action = None

    def send(self, value):
        if isinstance(value, np.ndarray):
            self.action = value.copy()
        else:
            self.task = value

    def recv(self):
        if self.action is None:
            x = np.full((30, 1), self.task[1], dtype=np.float32)
            return x, x.copy()
        rates = self.action + 10.
        self.action = None
        return rates, np.zeros(30)


class PairedPPOTests(unittest.TestCase):
    def test_adjacent_replicas_and_two_update_speed_balance(self):
        rng = np.random.default_rng(67)
        scene = [[[8*i+j, int(v)] for j,v in enumerate(rng.permutation(SPEEDS))]
                 for i in range(12)]
        original = deepcopy(scene)
        plan = schedule(scene)
        self.assertEqual(scene, original)
        self.assertEqual(len(plan), 12)
        for i, tasks in enumerate(plan):
            self.assertEqual(len(tasks), 8)
            self.assertEqual(tasks[::2], tasks[1::2])
            self.assertEqual(len({t[0] for t in tasks}), 4)
            self.assertTrue(all(task in original[i] for task in tasks))
        for i in range(0, 12, 2):
            self.assertCountEqual([v for _,v in plan[i][::2]+plan[i+1][::2]], SPEEDS)
        self.assertEqual(len({s for tasks in plan for s,_ in tasks}), 48)
        with self.assertRaises(ValueError):
            schedule([[[j, 15] for j in range(8)]])
        with self.assertRaises(ValueError):
            paired(team_batch(torch.zeros(2, 3)))

    def test_sampling_preserves_twin_inputs_but_does_not_copy_actions(self):
        pipes = [FakePipe() for _ in range(8)]
        tasks = [(i, SPEEDS[i]) for i in range(4) for _ in range(2)]
        cfg = SimpleNamespace(length=3, device='cpu', reward='team')
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(261214)
            raw = sample(lambda x: torch.zeros(*x.shape[:2], 9),
                         lambda x: torch.zeros(x.shape[:2]), 'st', pipes, tasks, cfg)
        torch.testing.assert_close(raw[1][:, ::2], raw[1][:, 1::2])
        self.assertTrue((raw[2][:, ::2] != raw[2][:, 1::2]).any(-1).all())
        torch.testing.assert_close(raw[6], (raw[2].float()+10.).sum(-1))
        torch.testing.assert_close(raw[5] * 600., raw[6][..., None].expand_as(raw[5]))
        self.assertFalse(any(x.requires_grad for x in raw))

    def test_signed_differences_preserve_throughput_and_cancel_shared_noise(self):
        rates = torch.tensor([[710., 650., 500., 500.], [120., 240., 370., 310.]],
                             dtype=torch.float64)
        raw = team_batch(rates)
        original = raw[5].clone()
        result, noise = paired(raw)
        expected = torch.tensor([[1., -1., 0., 0.], [-2., 2., 1., -1.]], dtype=rates.dtype)
        torch.testing.assert_close(result[5], expected[..., None].expand_as(result[5]))
        torch.testing.assert_close(raw[5], original)
        self.assertIs(result[6], raw[6])
        self.assertAlmostEqual(noise['paired_std_mbps'], result[5].std().item()*60.)
        offset = torch.tensor([[20., 20., 50., 50.], [1., 1., 4., 4.]])
        shifted, _ = paired(team_batch(rates+offset))
        torch.testing.assert_close(result[5], shifted[5])
        # With V=0 the GAE recurrence is linear in the paired rewards.
        zeros = torch.zeros_like(original)
        adv, _ = gae(original, zeros, .95, .95)
        diff, _ = gae(result[5], zeros, .95, .95)
        torch.testing.assert_close(diff[:, ::2], (adv[:, ::2]-adv[:, 1::2])*10.)
        torch.testing.assert_close(diff[:, 1::2], -diff[:, ::2])

    def test_exact_unclipped_score_gradient_requires_independent_draws(self):
        # Enumerate two independent Bernoulli actions at one fixed deployment.
        # Freeze sampling probabilities as in on-policy score-function estimation.
        theta = torch.tensor(.6, dtype=torch.float64, requires_grad=True)
        probability = theta.sigmoid()
        actions = torch.tensor(list(product((0., 1.), repeat=2)), dtype=theta.dtype)
        logp = torch.where(actions.bool(), probability.log(), (1.-probability).log())
        weights = logp.detach().sum(-1).exp()
        rates = 500.+30.*actions
        diff, _ = paired(team_batch(rates))
        self.assertEqual(diff[5].sum().item(), 0.)
        score = (weights * (logp*diff[5][..., 0]).mean(-1)).sum()
        grad = torch.autograd.grad(score, theta)[0]
        torch.testing.assert_close(grad, probability*(1.-probability)*30./60.)
        coupled, _ = paired(team_batch(rates[:, :1].expand(-1, 2)))
        self.assertEqual(coupled[5].count_nonzero().item(), 0)

    def test_single_ppo_step_prefers_the_higher_rate_action(self):
        # One terminal time step, equal starting logits, distinct actions per twin.
        class Shared(torch.nn.Module):
            def __init__(self, width):
                super().__init__()
                self.bias = torch.nn.Parameter(torch.zeros(width))

            def forward(self, x):
                return self.bias.expand(*x.shape[:2], -1)

        actor = Shared(2)
        critic = torch.nn.Sequential(Shared(1), torch.nn.Flatten(1))
        state = torch.zeros(1, 2, 30, 1)
        actions = torch.tensor([1, 0]).reshape(1, 2, 1).expand(1, 2, 30)
        logp = torch.full((1, 2, 30), -np.log(2.))
        raw = team_batch(torch.tensor([[660., 600.]]))
        raw[:5] = [state, state, actions, torch.zeros_like(logp), logp]
        paired_batch, _ = paired(raw)
        args = SimpleNamespace(gamma=.95, gae_lambda=.95, batches=1, ppo_epochs=1, entropy=0.)
        with torch.random.fork_rng(devices=[]):
            stats = update(actor, critic, torch.optim.SGD(actor.parameters(), lr=.1),
                           torch.optim.SGD(critic.parameters(), lr=.1), paired_batch, args, 'st')
        self.assertGreater(actor.bias[1].item(), actor.bias[0].item())
        self.assertEqual(stats['train_sum_mbps'], 630.)
        self.assertAlmostEqual(stats['train_reward_mbps'], 0., places=4)

    def test_padded_history_and_ablated_fields_have_zero_input_gradient(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(55)
            data = torch.randn(2, 4, 5, 36)
            data[..., -1] = 1.
            data[0, :-1, :, -1] = 0.  # Initial history.
            data[1, :2, 1, -1] = 0.  # AP 1 recently entered the top five.
            for kind in ('st', 'current', 'blind_speed'):
                x = data.clone().requires_grad_(True)
                logits = Actor(kind)(x)
                grad = torch.autograd.grad(logits[..., 0].sum(), x)[0]
                self.assertTrue(torch.isfinite(grad).all())
                self.assertEqual(grad[data[..., -1]==0].count_nonzero().item(), 0)
                self.assertEqual(grad[:, :-1].count_nonzero().item()==0, kind=='current')
                self.assertEqual(grad[..., 26:30].count_nonzero().item()==0, kind=='blind_speed')


if __name__ == '__main__':
    unittest.main()
