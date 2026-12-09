import copy
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import gym
import numpy as np
import torch

from algorithms.algorithm.paper_batched_ppo import train_paper_batch
from algorithms.algorithm.r_mappo import RMAPPO
from algorithms.algorithm.rMAPPOPolicy import RMAPPOPolicy
from config import get_config
from train_main import parse_args
from utils.separated_buffer import SeparatedReplayBuffer


def fixture(kind, device, agents=3, steps=12, workers=1, epochs=2,batches=3):
    args=parse_args(['--radio_model','paper','--paper_actor',kind,'--obs_frames','4',
                     '--num_agents',str(agents),'--episode_length',str(steps),
                     '--n_rollout_threads',str(workers),'--ppo_epoch',str(epochs),
                     '--num_mini_batch',str(batches)],get_config())
    spaces=(gym.spaces.Box(-100,100,(64,)),gym.spaces.Box(-100,100,(64*agents,)),gym.spaces.MultiDiscrete([9]))
    torch.manual_seed(223)
    trainers=[RMAPPO(args,RMAPPOPolicy(args,*spaces,device=device),device=device) for _ in range(agents)]
    buffers=[SeparatedReplayBuffer(args,*spaces) for _ in trainers]
    rng=np.random.default_rng(734)
    for b in buffers:
        b.obs[:]=rng.normal(size=b.obs.shape)
        b.obs.reshape(-1,4,16)[:,:,11:]=np.arange(1,6)
        b.share_obs[:]=rng.normal(size=b.share_obs.shape)
        b.actions[:]=rng.integers(0,9,size=b.actions.shape)
        b.action_log_probs[:]=np.log(1/9)
        b.value_preds[:]=rng.normal(size=b.value_preds.shape)
        b.returns[:]=rng.normal(3,2,size=b.returns.shape)
    return trainers,buffers


@unittest.skipUnless(hasattr(torch, 'func') and hasattr(torch, '_foreach_copy_'), 'Batched PPO unavailable')
class BatchedPaperPPOTest(unittest.TestCase):
    def compare(self, kind, device):
        train,buf=fixture(kind,device)
        serial=copy.deepcopy(train)
        for b in buf:
            b.share_obs[:] = buf[0].share_obs
            b.active_masks[0] = 0
        for repeat in range(2):
            torch.manual_seed(271+repeat)
            expected=[t.train(b) for t,b in zip(serial,buf)]
            rng=torch.get_rng_state()
            torch.manual_seed(271+repeat)
            got=train_paper_batch(train,buf,shared_central=True)
            self.assertTrue(torch.equal(torch.get_rng_state(),rng))
            for i in range(len(train)):
                for role in ('actor','critic'):
                    a=getattr(train[i].policy,role)
                    b=getattr(serial[i].policy,role)
                    for p,q in zip(a.parameters(),b.parameters()):
                        torch.testing.assert_close(p,q,atol=4e-5,rtol=2e-4)
                        actual=getattr(train[i].policy,role+'_optimizer').state[p]
                        reference=getattr(serial[i].policy,role+'_optimizer').state[q]
                        for k in reference:
                            torch.testing.assert_close(actual[k],reference[k],atol=2e-5,rtol=3e-4)
                torch.testing.assert_close(train[i].value_normalizer.state_dict(),serial[i].value_normalizer.state_dict(),atol=2e-7,rtol=1e-5)
                for name in expected[i]:
                    np.testing.assert_allclose(got[i][name],expected[i][name],atol=4e-5,rtol=3e-4)
    def test_cpu_reference_parity(self):
        self.compare('original',torch.device('cpu'))

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_cuda_mobility_reference_parity(self):
        self.compare('mobility',torch.device('cuda'))

    def test_prewrite_oom_restores_rng_and_postwrite_error_propagates(self):
        from runner.separated.base_runner import Runner
        trainer, buffer = Mock(), Mock()
        buffer.available_actions = None
        runner = SimpleNamespace(all_args=SimpleNamespace(paper_actor='original', use_popart=False,
                                                          paper_update_backend='auto'),
                                 trainer=[trainer], buffer=[buffer], num_agents=1, use_centralized_V=True)
        trainer.train.side_effect = lambda _: torch.randperm(7)
        def oom(*args, **kwargs):
            torch.randperm(7)
            raise torch.cuda.OutOfMemoryError('simulated staging allocation')
        torch.manual_seed(811)
        expected = torch.randperm(7)
        torch.manual_seed(811)
        with patch('algorithms.algorithm.paper_batched_ppo.train_paper_batch', side_effect=oom):
            actual = Runner.train(runner)
        torch.testing.assert_close(actual[0],expected)
        trainer.train.assert_called_once()
        buffer.after_update.assert_called_once()
        with patch('algorithms.algorithm.paper_batched_ppo.train_paper_batch',
                   side_effect=RuntimeError('PPO state writeback failed')):
            with self.assertRaisesRegex(RuntimeError, 'writeback'):
                Runner.train(runner)
        trainer.train.assert_called_once()

    def test_clipping_disabled_and_value_normalization_disabled(self):
        trainers, buffers = fixture('original', torch.device('cpu'))
        for tr in trainers:
            tr._use_valuenorm = tr._use_huber_loss = tr._use_max_grad_norm = False
            tr._use_clipped_value_loss = tr._use_policy_active_masks = tr._use_value_active_masks = False
            tr.value_normalizer = None
        serial = copy.deepcopy(trainers)
        torch.manual_seed(522)
        expected = [tr.train(buf) for tr,buf in zip(serial,buffers)]
        torch.manual_seed(522)
        actual = train_paper_batch(trainers,buffers)
        for first, second in zip(expected, actual):
            for name in first:
                np.testing.assert_allclose(first[name],second[name],rtol=3e-4,atol=3e-5)
