import unittest
from types import SimpleNamespace

import numpy as np
import torch

from utils.shared_buffer import SharedReplayBuffer
from utils.separated_buffer import SeparatedReplayBuffer
from utils.valuenorm import ValueNorm


def make_rollout(shared, dedup):
    rng = np.random.default_rng(422)
    cls = SharedReplayBuffer if shared else SeparatedReplayBuffer
    b = cls.__new__(cls)
    b.num_agents = 3
    b.critic_dedup = dedup
    actors = (2,3) if shared else (2,)
    central = (2,1) if dedup else actors
    def field(t, shape, last):
        return rng.normal(size=(t,*shape,*last)).astype('float32')
    b.obs = field(6,actors,(4,))
    b.share_obs = field(6,central,(12,))
    b.rnn_states = field(6,actors,(1,3))
    b.rnn_states_critic = field(6,actors,(1,3))
    b.actions = field(5,actors,(1,))
    b.value_preds = field(6,actors,(1,))
    b.returns = field(6,actors,(1,))
    b.masks = field(6,actors,(1,))
    b.active_masks = field(6,actors,(1,))
    b.action_log_probs = field(5,actors,(1,))
    b.rewards = field(5,actors,(1,))
    b.available_actions = field(6,actors,(9,))
    return b


class DeviceRolloutTest(unittest.TestCase):
    def check_batches(self, device):
        for shared, dedup in [(False,False),(True,False),(True,True)]:
            b = make_rollout(shared,dedup)
            n_groups = 30 if shared and not dedup else 10
            grouped = b.prepare_feed_forward(b.rewards,device)
            torch.manual_seed(917)
            for epoch in range(2):
                state = torch.get_rng_state()
                expected = torch.randperm(n_groups).numpy()
                torch.set_rng_state(state)
                for batch,sample in enumerate(grouped.batches(2)):
                    groups = np.array_split(expected,2)[batch]
                    idx = (3*groups[:,None]+np.arange(3)).flatten() if dedup else groups
                    arrays = (b.share_obs[:-1],b.obs[:-1],b.rnn_states[:-1],b.rnn_states_critic[:-1],b.actions,
                              b.value_preds[:-1],b.returns[:-1],b.masks[:-1],b.active_masks[:-1],b.action_log_probs,
                              b.rewards,b.available_actions[:-1])
                    for i,(got,src) in enumerate(zip(sample,arrays)):
                        if device.type=='cuda':
                            self.assertEqual(got.device.type,'cuda')
                            got=got.cpu().numpy()
                        axes = 3 if shared else 2
                        expected_rows=src.reshape(-1,*src.shape[axes:])[groups if i==0 else idx]
                        np.testing.assert_array_equal(got,expected_rows)

    def test_cpu_minibatch_rows(self):
        self.check_batches(torch.device('cpu'))

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_gpu_minibatch_rows_and_cpu_gae_units(self):
        self.check_batches(torch.device('cuda'))
        values=ValueNorm(1,device='cuda')
        values.update(torch.arange(32,device='cuda').reshape(-1,1))
        batch=np.arange(20,dtype=np.float32).reshape(5,4,1)
        np.testing.assert_allclose(values.denormalize(batch),values.denormalize(torch.from_numpy(batch).cuda()))
