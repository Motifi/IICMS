import unittest
from types import SimpleNamespace
from unittest.mock import Mock
from utils.separated_buffer import SeparatedReplayBuffer

import gym
import numpy as np
import torch

from config import get_config
from train_main import parse_args
from algorithms.algorithm.rMAPPOPolicy import RMAPPOPolicy
from utils.paper_observation import paper_frame, FRAME


def policy(kind):
    args = parse_args(['--radio_model','paper','--paper_actor',kind,'--num_agents','2',
                       '--obs_frames','4','--reward_mode','paper'], get_config())
    assert not args.share_policy and args.use_centralized_V
    torch.manual_seed(713)
    return RMAPPOPolicy(args, gym.spaces.Box(-100,100,(4*FRAME,)),
                        gym.spaces.Box(-100,100,(8*FRAME,)), gym.spaces.MultiDiscrete([9]))


class PaperActorTest(unittest.TestCase):
    def test_observation_equation_and_missing_slot(self):
        frame = paper_frame([[3,1,2,0,-1]], [[10,20,30,40]], [1e8,2e8,3e8,4e8], [0.5e8])
        np.testing.assert_allclose(frame[0], [.5,.04,.02,.03,.01,0,4,2,3,1,0,4,2,3,1,0])

    def test_paper_mlp_critic_and_residual_fallback(self):
        original, mobility = policy('original'), policy('mobility')
        torch.testing.assert_close(original.actor.act.state_dict(),mobility.actor.act.state_dict())
        torch.testing.assert_close(original.actor.base.instant.state_dict(),mobility.actor.base.instant.state_dict())
        torch.testing.assert_close(original.critic.state_dict(),mobility.critic.state_dict())
        self.assertEqual([m.in_features for m in original.actor.base.instant if isinstance(m,torch.nn.Linear)], [11,32])
        self.assertEqual([m.in_features for m in original.critic.base.instant if isinstance(m,torch.nn.Linear)], [22,32])
        inputs = torch.randn(2,4,FRAME)
        inputs[:,:,11:] = torch.arange(1,6)
        state,mask = torch.zeros(2,1,32),torch.ones(2,1)
        act,logp,_ = mobility.actor(inputs.flatten(1),state,mask)
        expected = original.actor.evaluate_actions(inputs.flatten(1),state,act,mask)[0]
        torch.testing.assert_close(logp,expected)
        logp2,_ = mobility.actor.evaluate_actions(inputs.flatten(1),state,act,mask)
        torch.testing.assert_close(logp,logp2)
        logp2.sum().backward()
        self.assertGreater(mobility.actor.base.residual.weight.grad.abs().sum().item(),0)
        with torch.no_grad():
            mobility.actor.base.residual.weight.fill_(1.)
        old = inputs.clone()
        old[:, :-1, :11] += 1
        for model in (original, mobility):
            torch.testing.assert_close(model.critic.base(inputs.reshape(1,-1)), model.critic.base(old.reshape(1,-1)))
        torch.testing.assert_close(original.actor.base(inputs.flatten(1)),original.actor.base(old.flatten(1)))
        # Preserve physical AP identity under per-frame rankings.
        permuted = inputs.clone()
        for start in (1,6,11):
            permuted[:,:-1,start:start+5] = inputs[:,:-1,start:start+5].flip(-1)
        torch.testing.assert_close(mobility.actor.base(inputs.flatten(1)),mobility.actor.base(permuted.flatten(1)))
        missing = inputs.clone()
        missing[:, :-1, 11:] = 0
        torch.testing.assert_close(mobility.actor.base(missing.flatten(1)),original.actor.base(missing.flatten(1)))
        static = inputs.clone()
        static[:,:,1:6] = inputs[:,-1:,1:6]
        static[:,:-1,6:11] = torch.linspace(.2, 1., 3)[None,:,None]
        mobility.actor.zero_grad()
        diff = mobility.actor.base(static.flatten(1)) - original.actor.base(static.flatten(1))
        self.assertGreater(diff.abs().sum().item(), 0)
        diff.sum().backward()
        self.assertGreater(mobility.actor.base.gate.weight.grad[0,1].abs().item(), 0)
        self.assertGreater(mobility.actor.base.key.weight.grad.abs().sum().item(), 0)


    def test_separated_returns_are_in_reward_units(self):
        # Raw V=[11,12,13], discount=0.5, rewards=[2,3], next value is nonterminal.
        for gae, want in [(True,[7.375,9.5]),(False,[6.75,9.5])]:
            state = SimpleNamespace(_use_popart=False, _use_valuenorm=True, _use_gae=gae,
                                    _use_proper_time_limits=False, gamma=.5, gae_lambda=.5,
                                    value_preds=np.array([1.,2.,0.]), rewards=np.array([2.,3.]),
                                    returns=np.zeros(3), masks=np.ones(3), bad_masks=np.ones(3))
            norm = Mock()
            norm.denormalize.side_effect = lambda x: x+10.
            SeparatedReplayBuffer.compute_returns(state, 3., norm)
            norm.denormalize.assert_called_once()
            np.testing.assert_allclose(state.returns, [*want,13.])
