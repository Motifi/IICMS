import unittest
from types import SimpleNamespace
import numpy as np
import torch
from utils.shared_buffer import SharedReplayBuffer
from utils.valuenorm import ValueNorm


class GaeTest(unittest.TestCase):
    def test_batched_denormalization_matches_scalar_step_reference(self):
        rng = np.random.default_rng(874)
        for time_limits in (False, True):
            shape = (201, 8, 30, 1)
            values = rng.normal(size=shape).astype(np.float32)
            masks = (rng.random(shape) > .1).astype(np.float32)
            bad = (rng.random(shape) > .03).astype(np.float32)
            rewards = rng.normal(size=(200,8,30,1)).astype(np.float32)
            norm = ValueNorm(1)
            norm.update(torch.tensor([[18.], [3.], [-1.]]))
            expected = np.zeros_like(values)
            gae = 0
            for i in reversed(range(200)):
                vi = norm.denormalize(values[i])
                delta = rewards[i]+.99*norm.denormalize(values[i+1])*masks[i+1]-vi
                gae = delta+.99*.95*masks[i+1]*gae
                if time_limits:
                    gae *= bad[i+1]
                expected[i] = gae+vi
            buf = SimpleNamespace(_use_proper_time_limits=time_limits,_use_gae=True,_use_valuenorm=True,
                                  _use_popart=False,value_preds=values.copy(),rewards=rewards,returns=np.zeros_like(values),
                                  masks=masks,bad_masks=bad,gamma=.99,gae_lambda=.95)
            SharedReplayBuffer.compute_returns(buf,values[-1],norm)
            np.testing.assert_array_equal(buf.returns, expected)
