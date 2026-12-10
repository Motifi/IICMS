import unittest
import torch

from algorithms.utils.paper_track_transformer import TrackTransformer
from algorithms.algorithm.paper_batched_ppo import train_paper_batch
from test_paper_batched_ppo import fixture


class TransformerSharingTests(unittest.TestCase):
    def test_alignment_and_padding(self):
        torch.manual_seed(513)
        model = TrackTransformer()
        torch.nn.init.normal_(model.readout.weight)
        x = torch.randn(2,4,16)
        x[...,11:] = torch.arange(1,6)
        x[:,0,11:] = 0
        expected = model(x)
        y = x.clone()
        for start in (1,6,11):
            y[:,1,start:start+5] = y[:,1,start:start+5].flip(-1)
        y[:,0,1:11] = 12345
        torch.testing.assert_close(model(y), expected)
        changed = x.clone()
        changed[:,1,1] += 0.05
        self.assertFalse(torch.allclose(model(changed), expected))

    def test_shared_actor_keeps_independent_critics(self):
        trainers,buffers = fixture("transformer",torch.device("cpu"))
        init = trainers[0].policy.actor.state_dict()
        for trainer in trainers[1:]:
            trainer.policy.actor.load_state_dict(init)
        old = trainers[0].policy.actor.act.action_out.linear.weight.detach().clone()
        for _ in range(2):
            train_paper_batch(trainers, buffers, share_actor=True)
        for trainer in trainers[1:]:
            for a,b in zip(trainers[0].policy.actor.parameters(), trainer.policy.actor.parameters()):
                torch.testing.assert_close(a,b,rtol=0,atol=0)
        self.assertFalse(torch.equal(old,trainers[0].policy.actor.act.action_out.linear.weight))
        self.assertFalse(torch.equal(trainers[0].policy.critic.v_out.weight,trainers[1].policy.critic.v_out.weight))
