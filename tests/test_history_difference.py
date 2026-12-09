import unittest
import torch
from algorithms.algorithm.r_actor_critic import R_Actor
from test_paper_track_mlp import ACTION_SPACE,OBS_SPACE,policy_args,sample_frames


class HistoryDifferenceTests(unittest.TestCase):
    def test_flat_head_uses_only_the_change_in_track_readout(self):
        for kind in ("transformer","track_mlp"):
            with self.subTest(kind=kind):
                args=policy_args(kind)
                args.paper_history_difference=1
                actor=R_Actor(args,OBS_SPACE,ACTION_SPACE)
                track=actor.base.track_transformer if kind=="transformer" else actor.base.track_mlp
                torch.nn.init.normal_(track.readout.weight)
                frames=sample_frames()
                same=frames[:,-1:].expand_as(frames)
                flat=actor.act.action_out.linear
                instant=flat(actor.base.instant(frames[:,-1,:11]))
                torch.testing.assert_close(flat(actor.base(same.reshape(2,-1))),instant)
                output=flat(actor.base(frames.flatten(1)))
                self.assertFalse(torch.allclose(output,instant))
                output.sum().backward()
                self.assertGreater(track.readout.weight.grad.abs().sum().item(),0.)
