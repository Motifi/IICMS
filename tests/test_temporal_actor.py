import unittest

import gym
import torch
from config import get_config
from algorithms.algorithm.r_actor_critic import R_Actor


class TemporalActorTest(unittest.TestCase):

    def test_flat_policy_reads_aligned_tracks_and_masks_missing_aps(self):
        args = get_config().parse_args([])
        args.actor_backbone = 'transformer'
        args.joint_action_head = 'flat'
        args.tf_temporal_readout = 1
        args.actor_token_dim = 12
        args.obs_frames = 2
        args.obs_include_xy = 1
        args.obs_neighbor_ues = 0
        args.use_recurrent_policy = args.use_naive_recurrent_policy = False
        actor = R_Actor(args, gym.spaces.Box(-2, 2, (72,)), gym.spaces.MultiDiscrete([9]))
        tokens = torch.zeros(1, 2, 3, 12)
        tokens[0, 0, 1, 4] = 0.4
        tokens[0, 1, 2, 4] = 0.4
        tokens[0, 1, 1, 4] = -0.4
        match = actor.base.track_mask(tokens, tokens.ne(0).any(-1))[0]
        self.assertEqual(match[1].nonzero().tolist(), [[0, 0], [1, 1]])
        self.assertEqual(match[0].nonzero().tolist(), [[1, 0]])
        obs = tokens.flatten(1)
        state, masks = torch.zeros(1, 1, args.hidden_size), torch.ones(1, 1)
        acts, logp, _ = actor(obs, state, masks)
        logp.sum().backward()
        for layer in (actor.base.track_project, actor.base.types, actor.base.times):
            self.assertGreater(layer.weight.grad.abs().sum().item(), 0)
        evaluated, _ = actor.evaluate_actions(obs, state, acts, masks)
        torch.testing.assert_close(evaluated, logp)
        self.assertTrue(torch.isfinite(actor.base(obs * 0)).all())

        args.actor_current_frame = 1
        for name in ('mlp', 'transformer'):
            args.actor_backbone = name
            current = R_Actor(args, gym.spaces.Box(-2, 2, (72,)), gym.spaces.MultiDiscrete([9]))
            changed = obs.clone()
            changed[:, :36] += 10
            torch.testing.assert_close(current._encode_actor(obs)[0], current._encode_actor(changed)[0])
