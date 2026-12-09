import unittest
from argparse import Namespace
from unittest.mock import Mock, patch

import numpy as np

from config import get_config
from utils.execution import resolve_device, rollout_backend


class ExecutionDeviceTests(unittest.TestCase):
    def test_all_independent_critics_read_the_same_first_transition(self):
        from runner.separated.base_runner import Runner
        central = np.array([2, 5])
        buffers, trainers = [], []
        for index in range(2):
            buffer = Mock(share_obs=central)
            if index == 0:
                buffer.after_update.side_effect = lambda: central.__setitem__(0, central[-1])
            trainer = Mock()
            trainer.train.side_effect = lambda b: int(b.share_obs[0])
            buffers.append(buffer)
            trainers.append(trainer)
        runner = Namespace(all_args=Namespace(paper_update_backend='serial'), num_agents=2,
                           buffer=buffers, trainer=trainers)
        self.assertEqual(Runner.train(runner), [2, 2])
        self.assertEqual(central[0], 5)

    @patch('torch.cuda.is_available', return_value=False)
    def test_unavailable_device_and_old_configs(self, _):
        self.assertEqual(resolve_device(Namespace()).type, 'cpu')
        with self.assertRaisesRegex(RuntimeError, 'CUDA'):
            resolve_device(Namespace(device='cuda'))

    @patch('torch.cuda.is_available', return_value=True)
    def test_placement_and_legacy_flag(self, _):
        parser = get_config()
        for flags, expected in (([], 'cuda'), (['--cuda'], 'cpu'), (['--device', 'cpu'], 'cpu'),
                                (['--device', 'cuda'], 'cuda')):
            self.assertEqual(resolve_device(parser.parse_args(flags)).type, expected)
        self.assertEqual(resolve_device(Namespace(cuda=False)).type, 'cpu')

    @patch('torch.cuda.is_available', return_value=True)
    def test_radio_process_ownership(self, _):
        args = Namespace(paper_radio_device='cuda', radio_model='paper', action_space='discrete',
                         n_rollout_threads=2, vec_env='auto')
        self.assertEqual(rollout_backend(args), 'dummy')
        args.vec_env = 'subproc'
        with self.assertRaisesRegex(ValueError, 'dummy'):
            rollout_backend(args)
        args.paper_radio_device = 'numpy'
        self.assertEqual(rollout_backend(args), 'subproc')
