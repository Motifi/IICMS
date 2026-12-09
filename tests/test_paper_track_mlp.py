import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import gym
import numpy as np
import torch

from algorithms.algorithm.r_actor_critic import R_Actor, R_Critic
from algorithms.utils.paper_track_features import (TRACK_FEATURES, align_track_history,
                                                   current_track_mask, masked_track_rows,
                                                   track_token_features)
from algorithms.utils.paper_track_mlp import TrackMLP
from algorithms.utils.paper_track_transformer import TrackTransformer
from utils.paper_inference import PaperInference
from utils.paper_observation import FEATURES, FRAME, MAX_AP

ROOT = Path(__file__).resolve().parents[1]
OBS_SPACE = gym.spaces.Box(-100.0, 100.0, (4 * FRAME,), dtype=np.float32)
ACTION_SPACE = gym.spaces.MultiDiscrete([9])
CENTRAL_SPACE = gym.spaces.Box(-100.0, 100.0, (3 * 4 * FRAME,), dtype=np.float32)


def policy_args(kind, frames=4, agents=3):
    return SimpleNamespace(
        paper_actor=kind, obs_frames=frames, num_agents=agents, hidden_size=32,
        gain=0.01, use_orthogonal=True, use_policy_active_masks=True,
        use_naive_recurrent_policy=False, use_recurrent_policy=False, recurrent_N=1,
        actor_backbone='mlp', actor_token_dim=1, joint_action_head='flat',
        actor_current_frame=False, critic_backbone='mlp', use_popart=False)


def actor_for(kind, seed=411, frames=4):
    torch.manual_seed(seed)
    return R_Actor(policy_args(kind, frames=frames), OBS_SPACE, ACTION_SPACE)


def critic_for(kind, seed=411, agents=3):
    torch.manual_seed(seed)
    return R_Critic(policy_args(kind, agents=agents), CENTRAL_SPACE)


def sample_frames(batch=2, frames=4, seed=20261209, missing_first=True):
    """Frames with stable AP identities and one completely missing frame."""
    generator = torch.Generator().manual_seed(seed)
    values = torch.rand(batch, frames, FRAME, generator=generator)
    ids = torch.arange(1, MAX_AP + 1, dtype=values.dtype)
    values[..., FEATURES:] = ids.expand(batch, frames, MAX_AP)
    if missing_first:
        values[:, 0, FEATURES:] = 0.0
    return values


def legacy_track_tokens(frames):
    """Pre-refactor token construction, kept verbatim as the numerics reference."""
    ids = frames[..., FEATURES:]
    current_ids = ids[:, -1]
    matches = ((current_ids[:, :, None, None] == ids[:, None, :, :])
               & (current_ids[:, :, None, None] > 0))
    valid = matches.any(-1)
    dist = (matches * frames[:, None, :, 1:1 + MAX_AP]).sum(-1)
    load = (matches * frames[:, None, :, 1 + MAX_AP:FEATURES]).sum(-1)
    lag = torch.arange(frames.shape[1] - 1, -1, -1, device=frames.device, dtype=frames.dtype)
    elapsed = lag.clamp_min(1)
    distance_change = 100 * (dist[..., -1:] - dist) / elapsed
    load_change = (load[..., -1:] - load) / elapsed
    own = frames[:, None, :, 0].expand_as(dist)
    inputs = torch.stack((dist, load, own, distance_change, load_change,
                          (lag / max(frames.shape[1] - 1, 1)).expand_as(dist)), -1)
    return inputs, valid


def legacy_track_forward(model, frames):
    inputs, valid = legacy_track_tokens(frames)
    current_ids = frames[..., FEATURES:][:, -1]
    tokens = model.time_attention(model.embed(inputs), valid)[..., -1, :]
    tokens = model.space_attention(tokens, current_ids > 0)
    return model.readout(tokens.flatten(1))


def stored_transformer_run():
    for config_path in sorted(ROOT.glob('results/IICMSMobility/PaperMobile/mappo/*transformer*/run1/config.json')):
        try:
            config = json.loads(config_path.read_text(encoding='utf-8-sig'))
        except (OSError, ValueError):
            continue
        if config.get('paper_actor') != 'transformer' or int(config.get('obs_frames', 0)) != 4:
            continue
        model_path = config_path.parent / 'models' / 'actor_agent0.pt'
        if model_path.exists():
            return config, model_path
    return None


class TrackFeatureTests(unittest.TestCase):
    def test_six_continuous_features_follow_physical_ap_identity(self):
        self.assertEqual(TRACK_FEATURES, 6)
        frames = torch.zeros(1, 2, FRAME)
        frames[0, 0, 0] = 0.5
        frames[0, 1, 0] = 0.7
        frames[0, 0, 1:1 + MAX_AP] = torch.tensor([0.3, 0.4, 0.0, 0.0, 0.0])
        frames[0, 0, 1 + MAX_AP:FEATURES] = torch.tensor([0.8, 0.9, 0.0, 0.0, 0.0])
        frames[0, 0, FEATURES:] = torch.tensor([2.0, 1.0, 0.0, 0.0, 0.0])
        frames[0, 1, 1:1 + MAX_AP] = torch.tensor([0.45, 0.35, 0.0, 0.0, 0.0])
        frames[0, 1, 1 + MAX_AP:FEATURES] = torch.tensor([0.95, 0.75, 0.0, 0.0, 0.0])
        frames[0, 1, FEATURES:] = torch.tensor([1.0, 2.0, 0.0, 0.0, 0.0])
        tokens, mask = track_token_features(frames)
        self.assertEqual(tokens.shape, (1, MAX_AP, 2, TRACK_FEATURES))
        self.assertEqual(mask.shape, (1, MAX_AP, 2))
        distance, load, aligned = align_track_history(frames)
        torch.testing.assert_close(distance, tokens[..., 0])
        torch.testing.assert_close(load, tokens[..., 1])
        self.assertTrue(torch.equal(aligned, mask))
        self.assertTrue(torch.equal(current_track_mask(frames),
                                    torch.tensor([[True, True, False, False, False]])))
        # Current slot 0 is physical AP id 1: frame 0 reported it in slot 1.
        self.assertTrue(bool(mask[0, 0, 0]))
        self.assertAlmostEqual(float(tokens[0, 0, 0, 0]), 0.4, places=6)
        self.assertAlmostEqual(float(tokens[0, 0, 0, 1]), 0.9, places=6)
        self.assertAlmostEqual(float(tokens[0, 0, 0, 2]), 0.5, places=6)
        self.assertAlmostEqual(float(tokens[0, 0, 0, 3]), 100 * (0.45 - 0.4), places=4)
        self.assertAlmostEqual(float(tokens[0, 0, 0, 4]), 0.95 - 0.9, places=6)
        self.assertAlmostEqual(float(tokens[0, 0, 0, 5]), 1.0, places=6)
        self.assertAlmostEqual(float(tokens[0, 0, 1, 0]), 0.45, places=6)
        self.assertAlmostEqual(float(tokens[0, 0, 1, 3]), 0.0, places=6)
        self.assertAlmostEqual(float(tokens[0, 0, 1, 4]), 0.0, places=6)
        self.assertAlmostEqual(float(tokens[0, 0, 1, 5]), 0.0, places=6)
        # Current slot 1 is physical AP id 2.
        self.assertAlmostEqual(float(tokens[0, 1, 0, 0]), 0.3, places=6)
        self.assertAlmostEqual(float(tokens[0, 1, 0, 1]), 0.8, places=6)
        # Slots 2..4 never exist.
        self.assertFalse(bool(mask[0, 2:].any()))

    def test_masked_rows_zero_missing_and_expose_the_mask(self):
        frames = sample_frames(batch=2)
        tokens, mask = track_token_features(frames)
        rows = masked_track_rows(tokens, mask)
        frames_count = frames.shape[1]
        self.assertEqual(rows.shape, (2, MAX_AP, frames_count * (TRACK_FEATURES + 1)))
        values = rows[..., :frames_count * TRACK_FEATURES].reshape(
            2, MAX_AP, frames_count, TRACK_FEATURES)
        exposed = rows[..., frames_count * TRACK_FEATURES:].reshape(2, MAX_AP, frames_count)
        self.assertEqual(float(values[~mask].abs().sum()), 0.0)
        self.assertTrue(torch.equal(exposed, mask.to(tokens.dtype)))


class TrackTransformerNumericsTests(unittest.TestCase):
    def test_state_dict_names_are_unchanged(self):
        names = sorted(TrackTransformer().state_dict())
        self.assertEqual(names, sorted([
            'embed.bias', 'embed.weight', 'readout.weight',
            'time_attention.attention_norm.bias', 'time_attention.attention_norm.weight',
            'time_attention.qkv.bias', 'time_attention.qkv.weight',
            'time_attention.projection.bias', 'time_attention.projection.weight',
            'time_attention.ffn.0.bias', 'time_attention.ffn.0.weight',
            'time_attention.ffn.1.bias', 'time_attention.ffn.1.weight',
            'time_attention.ffn.3.bias', 'time_attention.ffn.3.weight',
            'space_attention.attention_norm.bias', 'space_attention.attention_norm.weight',
            'space_attention.qkv.bias', 'space_attention.qkv.weight',
            'space_attention.projection.bias', 'space_attention.projection.weight',
            'space_attention.ffn.0.bias', 'space_attention.ffn.0.weight',
            'space_attention.ffn.1.bias', 'space_attention.ffn.1.weight',
            'space_attention.ffn.3.bias', 'space_attention.ffn.3.weight']))

    def test_shared_features_and_forward_match_legacy_implementation(self):
        torch.manual_seed(513)
        model = TrackTransformer()
        torch.nn.init.normal_(model.readout.weight)
        frames = sample_frames(batch=3)
        tokens, mask = track_token_features(frames)
        legacy_tokens, legacy_mask = legacy_track_tokens(frames)
        self.assertTrue(torch.equal(tokens, legacy_tokens))
        self.assertTrue(torch.equal(mask, legacy_mask))
        self.assertTrue(torch.equal(model(frames), legacy_track_forward(model, frames)))

    def test_alignment_and_padding(self):
        torch.manual_seed(513)
        model = TrackTransformer()
        torch.nn.init.normal_(model.readout.weight)
        frames = sample_frames(batch=2)
        expected = model(frames)
        reordered = frames.clone()
        for start in (1, 1 + MAX_AP, FEATURES):
            reordered[:, 1, start:start + MAX_AP] = frames[:, 1, start:start + MAX_AP].flip(-1)
        torch.testing.assert_close(model(reordered), expected)
        changed = frames.clone()
        changed[:, 1, 1] += 0.05
        self.assertFalse(torch.allclose(model(changed), expected))

    def test_missing_frame_does_not_leak(self):
        torch.manual_seed(513)
        model = TrackTransformer()
        torch.nn.init.normal_(model.readout.weight)
        frames = sample_frames(batch=2)
        expected = model(frames)
        broken = frames.clone()
        broken[:, 0, :FEATURES] = 12345.0
        torch.testing.assert_close(model(broken), expected)


class TrackMLPBehaviourTests(unittest.TestCase):
    def test_zero_initialized_residual(self):
        mlp = TrackMLP(4)
        tokens, mask = track_token_features(sample_frames())
        output = mlp(tokens, mask)
        self.assertEqual(output.shape, (2, 32))
        self.assertEqual(float(output.detach().abs().sum()), 0.0)

    def test_cross_frame_reordering_and_missing_measurements(self):
        generator = torch.Generator().manual_seed(77)
        mlp = TrackMLP(4)
        torch.nn.init.normal_(mlp.readout.weight, generator=generator)
        frames = sample_frames(batch=2)
        tokens, mask = track_token_features(frames)
        expected = mlp(tokens, mask)
        reordered = frames.clone()
        for start in (1, 1 + MAX_AP, FEATURES):
            reordered[:, 1, start:start + MAX_AP] = frames[:, 1, start:start + MAX_AP].flip(-1)
        torch.testing.assert_close(mlp(*track_token_features(reordered)), expected)
        broken = frames.clone()
        broken[:, 0, :FEATURES] = 12345.0
        torch.testing.assert_close(mlp(*track_token_features(broken)), expected)
        measured = frames.clone()
        measured[:, 2, 1] += 0.5
        self.assertFalse(torch.allclose(mlp(*track_token_features(measured)), expected))

    def test_absent_current_slots_are_isolated(self):
        frames = sample_frames(batch=1)
        frames[0, -1, FEATURES:] = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0])
        tokens, mask = track_token_features(frames)
        self.assertTrue(torch.equal(current_track_mask(frames),
                                    torch.tensor([[True, False, False, False, False]])))
        mlp = TrackMLP(4)
        torch.nn.init.normal_(mlp.readout.weight, generator=torch.Generator().manual_seed(9))
        expected = mlp(tokens, mask)
        perturbed = tokens.clone()
        perturbed[:, 1:] += 7.0
        torch.testing.assert_close(mlp(perturbed, mask), expected)

    def test_history_gradient_reaches_encoder_after_first_step(self):
        tokens, mask = track_token_features(sample_frames(batch=2))
        mlp = TrackMLP(4)
        optimizer = torch.optim.SGD(mlp.parameters(), lr=0.1)
        target = torch.ones(2, 32)
        encoder_before = mlp.encoder[2].weight.detach().clone()
        for step in range(2):
            optimizer.zero_grad()
            loss = (mlp(tokens, mask) - target).square().mean()
            loss.backward()
            if step == 0:
                self.assertGreater(float(mlp.readout.weight.grad.abs().sum()), 0.0)
                # The zero-initialized readout blocks the encoder on the first step.
                self.assertEqual(float(mlp.encoder[2].weight.grad.abs().sum()), 0.0)
            else:
                self.assertGreater(float(mlp.encoder[2].weight.grad.abs().sum()), 0.0)
            optimizer.step()
        self.assertFalse(torch.equal(encoder_before, mlp.encoder[2].weight))


class PolicyIntegrationTests(unittest.TestCase):
    def test_parameter_count_matches_transformer(self):
        transformer = actor_for('transformer')
        track_mlp = actor_for('track_mlp')
        total_transformer = sum(p.numel() for p in transformer.parameters())
        total_track_mlp = sum(p.numel() for p in track_mlp.parameters())
        self.assertEqual(total_transformer, 8857)
        self.assertLess(abs(total_transformer - total_track_mlp) / total_transformer, 0.03)
        self.assertEqual(total_track_mlp - total_transformer, 48)

    def test_initial_logits_match_every_policy(self):
        generator = torch.Generator().manual_seed(20261209)
        obs = torch.rand(6, 4 * FRAME, generator=generator)
        reference = None
        for kind in ('original', 'mobility', 'transformer', 'track_mlp'):
            actor = actor_for(kind)
            with torch.no_grad():
                logits = actor.act.action_out.linear(actor.base(obs))
            if reference is None:
                reference = logits
            else:
                torch.testing.assert_close(logits, reference, rtol=0, atol=0)

    def test_critic_is_shared_between_transformer_and_track_mlp(self):
        transformer = critic_for('transformer')
        track_mlp = critic_for('track_mlp')
        self.assertEqual(sorted(transformer.state_dict()), sorted(track_mlp.state_dict()))
        for name, tensor in transformer.state_dict().items():
            torch.testing.assert_close(tensor, track_mlp.state_dict()[name], rtol=0, atol=0)
        self.assertIsNone(transformer.base.track_transformer)
        self.assertIsNone(track_mlp.base.track_mlp)
        self.assertFalse(track_mlp.base.use_history)
        generator = torch.Generator().manual_seed(5)
        central = torch.rand(2, 3 * 4 * FRAME, generator=generator)
        states = torch.zeros(2, 1, 32)
        masks = torch.ones(2, 1)
        with torch.no_grad():
            first = transformer(central, states, masks)[0]
            second = track_mlp(central, states, masks)[0]
        torch.testing.assert_close(first, second, rtol=0, atol=0)

    def test_track_mlp_actions_run_and_round_trip(self):
        actor = actor_for('track_mlp')
        generator = torch.Generator().manual_seed(31)
        obs = torch.rand(4, 4 * FRAME, generator=generator)
        states = torch.zeros(4, 1, 32)
        masks = torch.ones(4, 1)
        actions, logp, _ = actor(obs, states, masks, deterministic=True)
        self.assertEqual(tuple(actions.shape), (4, 1))
        self.assertEqual(tuple(logp.shape), (4, 1))
        clone = actor_for('track_mlp', seed=999)
        clone.load_state_dict(actor.state_dict())
        with torch.no_grad():
            expected = actor.act.action_out.linear(actor.base(obs))
            actual = clone.act.action_out.linear(clone.base(obs))
        torch.testing.assert_close(actual, expected)

    def test_cli_accepts_track_mlp(self):
        from config import get_config
        from train_main import parse_args
        args = parse_args(['--radio_model', 'paper', '--paper_actor', 'track_mlp'], get_config())
        self.assertEqual(args.paper_actor, 'track_mlp')
        self.assertEqual(args.actor_backbone, 'mlp')
        self.assertEqual(args.joint_action_head, 'flat')
        self.assertFalse(args.share_policy)

    def test_policy_wrapper_acts_evaluates_and_backpropagates(self):
        from config import get_config
        from train_main import parse_args
        from algorithms.algorithm.rMAPPOPolicy import RMAPPOPolicy
        args = parse_args(['--radio_model', 'paper', '--paper_actor', 'track_mlp',
                           '--num_agents', '3', '--obs_frames', '4', '--reward_mode', 'paper'],
                          get_config())
        torch.manual_seed(713)
        policy = RMAPPOPolicy(args, gym.spaces.Box(-100.0, 100.0, (4 * FRAME,)),
                              gym.spaces.Box(-100.0, 100.0, (3 * 4 * FRAME,)),
                              gym.spaces.MultiDiscrete([9]))
        self.assertIsInstance(policy.actor.base.track_mlp, TrackMLP)
        generator = torch.Generator().manual_seed(37)
        obs = torch.rand(5, 4 * FRAME, generator=generator)
        states = torch.zeros(5, 1, 32)
        masks = torch.ones(5, 1)
        actions, logp, _ = policy.actor(obs, states, masks, deterministic=True)
        self.assertEqual(tuple(actions.shape), (5, 1))
        recovered, entropy = policy.actor.evaluate_actions(obs, states, actions, masks)
        self.assertEqual(tuple(recovered.shape), (5, 1))
        recovered.sum().backward()
        self.assertGreater(float(policy.actor.base.track_mlp.readout.weight.grad.abs().sum()), 0.0)
        central = torch.rand(5, 3 * 4 * FRAME, generator=generator)
        values, _ = policy.critic(central, states, masks)
        self.assertEqual(tuple(values.shape), (5, 1))

    def test_paper_inference_accepts_track_mlp(self):
        policies = [SimpleNamespace(actor=actor_for('track_mlp', seed=seed)) for seed in (1, 2)]
        for policy in policies:
            torch.nn.init.normal_(policy.actor.base.track_mlp.readout.weight,
                                  generator=torch.Generator().manual_seed(17))
        batch = PaperInference.from_policies(policies)
        self.assertIsNotNone(batch)
        obs = sample_frames(batch=2).reshape(2, 1, -1)
        actions, logp = batch.act(obs.numpy(), deterministic=True)
        self.assertEqual(tuple(actions.shape), (2, 1, 1))
        self.assertEqual(tuple(logp.shape), (2, 1, 1))
        for index, policy in enumerate(policies):
            with torch.no_grad():
                logits = policy.actor.act.action_out.linear(policy.actor.base(obs[index]))
                expected = logits.argmax(-1, keepdim=True)
            self.assertTrue(torch.equal(actions[index], expected))

    def test_stored_transformer_parameters_still_load_and_forward(self):
        found = stored_transformer_run()
        if found is None:
            self.skipTest('no stored transformer run under results/')
        config, model_path = found
        actor = R_Actor(SimpleNamespace(**config), OBS_SPACE, ACTION_SPACE)
        actor.load_state_dict(torch.load(model_path, map_location='cpu'), strict=True)
        frames = sample_frames(batch=3)
        with torch.no_grad():
            direct = actor.base(frames.reshape(frames.size(0), -1))
            legacy = (actor.base.instant(frames[:, -1, :FEATURES])
                      + legacy_track_forward(actor.base.track_transformer, frames))
        torch.testing.assert_close(direct, legacy, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(actor.act.action_out.linear(direct),
                                   actor.act.action_out.linear(legacy), rtol=1e-6, atol=1e-6)


@unittest.skipUnless(hasattr(torch, 'func') and hasattr(torch, '_foreach_copy_'),
                     'Batched PPO unavailable')
class TrackMLPBatchedPPOTests(unittest.TestCase):
    def test_batched_update_matches_serial_update(self):
        import copy
        from test_paper_batched_ppo import fixture
        from algorithms.algorithm.paper_batched_ppo import train_paper_batch
        trainers, buffers = fixture('track_mlp', torch.device('cpu'))
        serial = copy.deepcopy(trainers)
        for buffer in buffers:
            buffer.share_obs[:] = buffers[0].share_obs
        torch.manual_seed(271)
        expected = [trainer.train(buffer) for trainer, buffer in zip(serial, buffers)]
        rng = torch.get_rng_state()
        torch.manual_seed(271)
        got = train_paper_batch(trainers, buffers, shared_central=True)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        for index in range(len(trainers)):
            for role in ('actor', 'critic'):
                actual = getattr(trainers[index].policy, role)
                reference = getattr(serial[index].policy, role)
                for left, right in zip(actual.parameters(), reference.parameters()):
                    torch.testing.assert_close(left, right, atol=4e-5, rtol=2e-4)
            for name in expected[index]:
                np.testing.assert_allclose(got[index][name], expected[index][name],
                                           atol=4e-5, rtol=3e-4)


if __name__ == '__main__':
    unittest.main()
