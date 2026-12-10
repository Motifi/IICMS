"""Two complete paper MAPPO updates across an interruption, with no test-panel access."""
import csv
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from audit_training_resume import assert_equal, compare_trajectory, raw_rewards
from train_main import main
from utils.training_state import atomic_torch_save


class IndependentResumeTest(unittest.TestCase):
    def run_case(self, directory, device, *, actor='mobility', shared=False):
        common = ['--env_name', str(directory), '--scenario_name', 'resume_test', '--algorithm_name', 'mappo',
                  '--radio_model', 'paper', '--paper_actor', actor, '--reward_mode', 'team_rate' if shared else 'paper',
                  '--obs_frames', '4', '--obs_neighbor_ues', '0', '--num_aps', '5', '--num_agents', '3',
                  '--seed', '8487', '--episode_length', '2', '--objective_horizon', '2',
                  '--n_rollout_threads', '2', '--n_training_threads', '1', '--vec_env', 'dummy',
                  '--device', device, '--paper_radio_device', 'cuda' if device == 'cuda' else 'numpy',
                  '--num_mini_batch', '1', '--ppo_epoch', '1',
                  '--validation_interval_steps', '4', '--validation_episodes', '1',
                  '--validation_horizon', '2', '--validation_seed_start', '8488', '--log_interval', '1',
                  '--save_training_state']
        if shared:
            common.extend(['--paper_share_actor', '1', '--paper_update_backend', 'batched',
                           '--gamma', '0', '--paper_peer_baseline', '0'])

        def train(name, steps, extra=()):
            with redirect_stdout(io.StringIO()):
                main(common + ['--experiment_name', name, '--num_env_steps', str(steps), *extra])
            return directory / 'resume_test' / 'mappo' / name / 'run1'

        full = train('full', 8)
        prefix = train('prefix', 4)
        # An isolated state file must restore every curve and simulator without
        # looking up snapshots or optimizer state in its original run directory.
        moved = directory / 'isolated_state.pt'
        (prefix / 'models/training_state.pt').rename(moved)
        resumed = train('resumed', 8, ['--resume_training_state', str(moved)])
        a,b = [torch.load(run/'models/training_state.pt', map_location='cpu', weights_only=False)
               for run in (full,resumed)]
        for key in ('steps','agents','rng','raw_rewards','next_validation_step','policy_device'):
            assert_equal(a[key], b[key], key)
        self.assertEqual(len(a['agents']), 3)
        for ue in b['agents']:
            self.assertTrue(ue['actor_optimizer']['state'])
            self.assertTrue(ue['critic_optimizer']['state'])
            self.assertTrue(ue['normalizer'])
        self.assertEqual(bool(b['rng']['cuda']), device=='cuda')
        np.testing.assert_array_equal(raw_rewards(full), raw_rewards(resumed))
        for first, second in zip(a['envs'],b['envs']):
            compare_trajectory(first, second)
        for filename in ('curve.csv','validation_curve.csv','progress.csv'):
            def rows(checkpoint):
                reader = csv.DictReader(io.StringIO(checkpoint['logs'][filename].decode('utf-8-sig')))
                return [{k:v for k,v in row.items() if k != 'time' and not k.endswith('_seconds')} for row in reader]
            self.assertTrue(rows(b))
            self.assertEqual(rows(a),rows(b))
        with self.assertRaisesRegex(ValueError, 'Incompatible independent-policy checkpoint option'):
            train('incompatible', 8, ['--resume_training_state', str(moved), '--paper_markov_keep','0.8'])

    def test_cpu_two_updates(self):
        with tempfile.TemporaryDirectory() as folder:
            self.run_case(Path(folder), 'cpu')

    def test_cpu_shared_actor_budget_resume(self):
        for actor in ('transformer', 'track_mlp'):
            with self.subTest(actor=actor), tempfile.TemporaryDirectory() as folder:
                self.run_case(Path(folder), 'cpu', actor=actor, shared=True)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_cuda_two_updates(self):
        with tempfile.TemporaryDirectory() as folder:
            self.run_case(Path(folder), 'cuda')

    def test_failed_save_preserves_previous_state(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'state.pt'
            atomic_torch_save({'steps':4},path)
            with patch('utils.training_state.torch.save',side_effect=OSError('injected serialization error')):
                with self.assertRaises(OSError):
                    atomic_torch_save({'steps':8},path)
            self.assertEqual(torch.load(path),{'steps':4})
            self.assertEqual(list(path.parent.iterdir()),[path])
