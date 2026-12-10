import unittest
from argparse import Namespace
import torch
from algorithms.algorithm.paper_batched_ppo import ForecastReadout, motion_targets
from algorithms.utils.paper_actor import PaperBase
from utils.paper_observation import FRAME, FEATURES, MAX_AP


class MotionForecastTests(unittest.TestCase):
    def test_rank_change_missing_measurement_and_reset(self):
        x = torch.zeros(2, 4, FRAME)
        x[:, -1, FEATURES:FEATURES+2] = torch.tensor([5, 3])
        x[:, -1, 1:3] = torch.tensor([.3, .2])
        y = x.clone()
        y[:, -1, FEATURES:FEATURES+2] = torch.tensor([3, 7])
        y[:, -1, 1:3] = torch.tensor([.205, .1])
        change, valid = motion_targets(x.flatten(1), y.flatten(1), torch.tensor([[1], [0]]))
        self.assertEqual(valid.sum().item(), 1)
        self.assertTrue(valid[0,1])
        self.assertAlmostEqual(change[0,1].item(), .5, places=5)
        self.assertFalse(change[~valid].any())

    def test_auxiliary_head_is_excluded_from_deployed_logits(self):
        for name in ('track_mlp', 'transformer'):
            args = Namespace(num_agents=30,obs_frames=4,paper_actor=name,paper_motion_aux=.2)
            net = PaperBase(args, FRAME*4, 'actor')
            head = torch.nn.Linear(32,9)
            x = torch.randn(5,4,FRAME)
            x[..., FEATURES:] = torch.arange(1,MAX_AP+1)
            x = x.flatten(1)
            logits = head(net(x))
            with torch.no_grad():
                net.motion_forecast.weight.normal_()
            packed = ForecastReadout(net,head)(x)
            torch.testing.assert_close(logits,packed[:,:9])
            packed[:,9:].square().mean().backward()
            self.assertGreater(net.motion_forecast.weight.grad.abs().sum().item(),0)
            branch = net.track_mlp if name == "track_mlp" else net.track_transformer
            self.assertGreater(branch.readout.weight.grad.abs().sum().item(),0)
