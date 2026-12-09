import unittest
import torch
from algorithms.algorithm.r_mappo import RMAPPO
from config import get_config
from utils.util import huber_loss
from utils.valuenorm import ValueNorm


class ValueLossTest(unittest.TestCase):
    def test_huber_tails_and_boundary(self):
        error = torch.tensor([-12., -10., -1., 0., 1., 10., 12.], requires_grad=True)
        losses = huber_loss(error, 10.)
        torch.testing.assert_close(losses, torch.tensor([70., 50., .5, 0., .5, 50., 70.]))
        losses.sum().backward()
        torch.testing.assert_close(error.grad, error.detach().clamp(-10., 10.))

    def test_ppo_loss_with_signed_normalized_residual(self):
        args = get_config().parse_args([])
        self.assertTrue(args.use_huber_loss and args.use_valuenorm and args.use_clipped_value_loss)
        trainer = RMAPPO(args, None)
        returns = torch.tensor([[20.], [40.]])
        # Normalized targets are -1 and +1, with predictions 12 units away.
        values = torch.tensor([[11.], [-11.]], requires_grad=True)
        loss = trainer.cal_value_loss(values, values.detach().clone(), returns, torch.ones_like(values))
        torch.testing.assert_close(loss, torch.tensor(70.))
        loss.backward()
        torch.testing.assert_close(values.grad, torch.tensor([[5.], [-5.]]))

    def check_roundtrip(self, device):
        normalizer = ValueNorm((2,), norm_axes=2).to(device)
        batch = torch.arange(24.).reshape(3,4,2)
        normalizer.update(batch)
        state = normalizer.state_dict()
        keys = {'running_mean','running_mean_sq','debiasing_term'}
        self.assertEqual(set(state), keys)
        self.assertEqual(state['running_mean'].device.type, device)
        # Historical CPU checkpoints used these same three keys as parameters.
        restored = ValueNorm((2,), norm_axes=2, device=device)
        restored.load_state_dict({key:v.cpu() for key,v in state.items()})
        values = torch.tensor([1.,3.])
        for value in (values, batch):
            normalized = restored.normalize(value)
            self.assertEqual(value.shape, normalized.shape)
            self.assertEqual(normalized.device.type, device)
            torch.testing.assert_close(normalized, normalizer.normalize(value))
            torch.testing.assert_close(torch.tensor(restored.denormalize(normalized)), value)
        with self.assertRaises(ValueError):
            restored.update(values)

    def test_cpu_roundtrip(self):
        self.check_roundtrip('cpu')

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_cuda_roundtrip(self):
        self.check_roundtrip('cuda')
