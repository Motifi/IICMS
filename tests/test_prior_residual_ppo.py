"""Anti-regression tests for the fixed-prior residual PPO development script."""
import unittest
from pathlib import Path

import numpy as np
import torch

from scripts import train_prior_residual_ppo as prior_residual


class ResidualDistributionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    def test_sampling_and_update_use_the_same_distribution(self):
        policy_logits = torch.randn(3, 2, 9)
        prior = torch.randn(3, 2, 9)
        mean = torch.randn(9)
        actions, old_log_probs, sampled_logits = prior_residual.sample_residual_actions(
            policy_logits, prior, mean)
        update_logits = prior_residual.augmented_logits(policy_logits, prior, mean)
        self.assertTrue(torch.equal(sampled_logits, update_logits))
        recomputed = prior_residual.action_log_prob(update_logits, actions)
        self.assertTrue(torch.allclose(old_log_probs, recomputed, atol=1e-6))
        # A second, independent draw from the update logits must use exactly the
        # same categorical distribution, not a shifted one.
        distribution = torch.distributions.Categorical(logits=update_logits)
        self.assertTrue(torch.allclose(distribution.log_prob(actions), old_log_probs,
                                       atol=1e-6))
        self.assertTrue(torch.allclose(distribution.probs,
                                       torch.softmax(update_logits, dim=-1), atol=1e-6))

    def test_zero_shift_has_ratio_one(self):
        logits = torch.randn(4, 2, 9)
        actions = torch.randint(0, 9, (4, 2))
        old = prior_residual.action_log_prob(logits, actions)
        new = prior_residual.action_log_prob(logits, actions)
        ratio = prior_residual.ratio_from_log_probs(new, old)
        self.assertTrue(torch.allclose(ratio, torch.ones_like(ratio), atol=1e-7))
        loss, stats = prior_residual.clipped_ppo_loss(
            new, old, torch.randn(4), torch.randn(4, 1), torch.randn(4),
            prior_residual.action_entropy(logits))
        self.assertAlmostEqual(stats["ratio"], 1.0, places=6)
        self.assertAlmostEqual(stats["clip_fraction"], 0.0, places=7)
        self.assertTrue(torch.isfinite(loss))

    def test_prior_is_frozen_after_optimizer_step(self):
        actor = torch.nn.Linear(6, 9)
        prior = prior_residual.RidgePrior(np.random.RandomState(3).randn(6, 9),
                                          np.zeros(9))
        before = {name: parameter.detach().clone() for name, parameter in
                  dict(prior=prior.weights, bias=prior.bias).items()}
        optimizer = torch.optim.Adam(actor.parameters(), lr=1e-2)
        observations = torch.randn(5, 6)
        mean = torch.zeros(9)
        logits = actor(observations)
        residual = prior_residual.augmented_logits(logits, prior(observations), mean)
        loss = residual.pow(2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        self.assertIsNone(prior.weights.grad)
        self.assertIsNone(prior.bias.grad)
        self.assertFalse(prior.weights.requires_grad)
        self.assertTrue(torch.equal(before["prior"], prior.weights))
        self.assertTrue(torch.equal(before["bias"], prior.bias))

    def test_single_step_smoke_with_cached_prior_and_old_logprob(self):
        torch.manual_seed(11)
        actor = torch.nn.Linear(6, 9)
        critic = torch.nn.Linear(3, 1)
        observations = torch.randn(4, 2, 6)
        share_observations = torch.randn(4, 3)
        prior = torch.randn(4, 2, 9)
        mean = torch.randn(9)
        policy_logits = actor(observations)
        actions, old_log_probs, _ = prior_residual.sample_residual_actions(
            policy_logits, prior, mean)
        before_prior = prior.clone()
        batch = {
            "observations": observations,
            "share_observations": share_observations,
            "actions": actions,
            "old_log_probs": old_log_probs,
            "advantages": torch.randn(4),
            "returns": torch.randn(4, 1),
        }
        stats = prior_residual.residual_ppo_step(
            lambda obs: actor(obs), lambda share: critic(share), prior, mean, batch,
            torch.optim.Adam(actor.parameters(), lr=1e-2),
            torch.optim.Adam(critic.parameters(), lr=1e-2),
            {"clip": 0.2, "value_coef": 1.0, "entropy_coef": 0.01, "max_grad": 10.0},
            actor.parameters(), critic.parameters())
        self.assertTrue(torch.equal(prior, before_prior))
        self.assertTrue(all(np.isfinite(value) for value in stats.values()))
        self.assertGreater(stats["loss"], 0.0)


class SceneAndBudgetTests(unittest.TestCase):
    def test_training_scenes_are_fixed_and_shuffled_cycles(self):
        first = prior_residual.training_sample_sequence(137, 0, 0)
        same = prior_residual.training_sample_sequence(137, 0, 0)
        other = prior_residual.training_sample_sequence(251, 0, 0)
        self.assertEqual(first, same)
        self.assertNotEqual(first, other)
        self.assertEqual(set(first), set(prior_residual.TRAIN_SCENES))
        self.assertEqual(len(first), 16)

    def test_scene_sampler_cycles_every_scene_before_repeating(self):
        sampler = prior_residual.SceneSampler(137, 5, "transformer")
        first_cycle = sampler.next_batch(16)
        second_cycle = sampler.next_batch(16)
        self.assertEqual(set(first_cycle), set(prior_residual.TRAIN_SCENES))
        self.assertEqual(set(second_cycle), set(prior_residual.TRAIN_SCENES))
        self.assertEqual(len(set(first_cycle)), 16)
        self.assertEqual(len(set(second_cycle)), 16)

    def test_extra_steps_are_explicit(self):
        manifest = prior_residual.supplement_steps(9600)
        self.assertEqual(manifest["runs"], 16)
        self.assertEqual(manifest["ppo_steps_per_run"], 9600)
        self.assertEqual(manifest["center_estimation_steps_per_run"], 3200)
        self.assertEqual(manifest["evaluation_steps_per_run"], 1600)
        self.assertEqual(manifest["extra_steps_per_run"], 4800)
        self.assertEqual(manifest["total_extra_steps"], 76800)


if __name__ == "__main__":
    unittest.main()
