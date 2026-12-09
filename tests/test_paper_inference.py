import unittest
import gym
import torch

from algorithms.algorithm.rMAPPOPolicy import RMAPPOPolicy
from config import get_config
from train_main import parse_args
from utils.paper_inference import PaperInference
from utils.paper_observation import FRAME


def policies_for(kind, count, device):
    args = parse_args(['--radio_model','paper','--paper_actor',kind,'--num_agents',str(count),
                       '--obs_frames','4','--reward_mode','paper'], get_config())
    return [RMAPPOPolicy(args, gym.spaces.Box(-100,100,(4*FRAME,)),
                         gym.spaces.Box(-100,100,(count*4*FRAME,)), gym.spaces.MultiDiscrete([9]),
                         device=torch.device(device)) for _ in range(count)]


class PaperBatchTest(unittest.TestCase):
    @torch.no_grad()
    def test_independent_logits_values_and_snapshot_refresh(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        for kind in ('original', 'mobility'):
            policies = policies_for(kind, 3, 'cpu')
            inputs = torch.randn(3, 4, 4, FRAME)
            inputs[...,11:] = torch.arange(1,6)
            local = inputs.flatten(2)
            central = local.transpose(0,1).reshape(4,-1)
            states = torch.zeros(4,1,32)
            masks = torch.ones(4,1)
            if kind == 'mobility':
                for p in policies:
                    p.actor.base.residual.weight.normal_()
            batch = PaperInference.from_policies(policies, include_critics=True)
            actions, logp = batch.act(local, deterministic=True)
            values = batch.values(central, shared=True)
            sampled, sample_logp = batch.act(local, deterministic=False)
            for agent, p in enumerate(policies):
                a, lp, _ = p.actor(local[agent],states,masks,deterministic=True)
                torch.testing.assert_close(a, actions[agent])
                torch.testing.assert_close(lp, logp[agent])
                torch.testing.assert_close(p.get_values(central,states,masks), values[agent])
                recovered, _ = p.actor.evaluate_actions(local[agent],states,sampled[agent],masks)
                torch.testing.assert_close(recovered,sample_logp[agent])
            policies[0].actor.act.action_out.linear.bias[8] += 100
            refreshed = PaperInference.from_policies(policies)
            changed = refreshed.act(local, deterministic=True)[0]
            self.assertTrue((changed[0]==8).all())
            torch.testing.assert_close(changed[1:],actions[1:])

    def test_falls_back_for_other_policies(self):
        self.assertIsNone(PaperInference.from_policies([object()]))
