import unittest
import torch

from scripts.train_sequential_credit import conditional_loss, mode_size_loss


class ModeSizeCreditTest(unittest.TestCase):
    def test_first_gradient_matches_joint_surrogate(self):
        rng = torch.Generator().manual_seed(82)
        logits = torch.randn((11, 9), generator=rng, dtype=torch.float64, requires_grad=True)
        old_log = logits.detach().log_softmax(-1)
        q = torch.randn((11, 9), generator=rng, dtype=torch.float64)
        modes = torch.tensor([2, 1, 1, 0, 1, 0, 0, 1, 0])
        joint = conditional_loss(logits, old_log, q, .2, .01)
        split = mode_size_loss(logits, old_log, q, modes, .2, .01)
        torch.testing.assert_close(torch.autograd.grad(split, logits)[0],
                                   torch.autograd.grad(joint, logits)[0])

    def test_single_size_modes_reduce_to_joint_clipping(self):
        rng = torch.Generator().manual_seed(91)
        old_log = torch.randn((4, 3), generator=rng).log_softmax(-1)
        logits = torch.randn((4, 3), generator=rng)
        q = torch.randn((4, 3), generator=rng)
        torch.testing.assert_close(mode_size_loss(logits, old_log, q, torch.arange(3), .2, .01),
                                   conditional_loss(logits, old_log, q, .2, .01))
