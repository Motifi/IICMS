"""Inference snapshots for homogeneous, independently trained paper policies."""
import numpy as np
import torch
from torch import nn

from algorithms.utils.act import FlatJointACTLayer
from algorithms.utils.paper_actor import PaperBase


class _StackedForward:
    """Use the existing modules' forward definitions with a distinct state per UE."""

    def __init__(self, modules):
        template = modules[0]
        params, buffers = torch.func.stack_module_state(modules)
        self.state = ({k: v.detach() for k, v in params.items()}, buffers)
        self.forward = torch.vmap(lambda p, b, x: torch.func.functional_call(template, (p, b), x))

    def __call__(self, observations):
        return self.forward(*self.state, observations)


class PaperInference:
    @classmethod
    def from_policies(cls, policies, include_critics=False):
        if not policies or not all(
            isinstance(getattr(getattr(p, 'actor', None), 'base', None), PaperBase)
            and isinstance(p.actor.act, FlatJointACTLayer)
            and not hasattr(p.actor, 'rnn') and p.actor.current_frame_dim is None
            for p in policies
        ):
            return None
        if include_critics and not all(isinstance(p.critic.base, PaperBase)
                                       and isinstance(p.critic.v_out, nn.Linear)
                                       and not hasattr(p.critic, 'rnn') for p in policies):
            return None
        signature = {(p.actor.base.use_history, p.actor.base.frames, p.actor.base.history_difference,
                      type(p.actor.base.track_transformer), type(p.actor.base.track_mlp),
                      p.actor.act.action_out.linear.out_features)
                     for p in policies}
        if len(signature) != 1:
            return None
        return cls(policies, include_critics)

    def __init__(self, policies, include_critics):
        self.n = len(policies)
        self.device = next(policies[0].actor.parameters()).device
        self.actor = _StackedForward([nn.Sequential(p.actor.base, p.actor.act.action_out.linear)
                                      for p in policies])
        if include_critics:
            self.critic = _StackedForward([nn.Sequential(p.critic.base, p.critic.v_out) for p in policies])

    @torch.no_grad()
    def act(self, obs, deterministic):
        # [independent UE, parallel environment, observation feature]
        x = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        logits = self.actor(x)
        probabilities = logits.softmax(-1)
        if deterministic:
            actions = probabilities.argmax(-1, keepdim=True)
        else:
            actions = torch.multinomial(probabilities.flatten(0, 1), 1).view(*logits.shape[:-1], 1)
        logp = logits.log_softmax(-1).gather(-1, actions)
        return actions, logp

    @torch.no_grad()
    def values(self, central_obs, shared):
        obs = torch.as_tensor(central_obs, dtype=torch.float32, device=self.device)
        if shared:
            obs = obs.unsqueeze(0).expand(self.n, -1, -1)
        return self.critic(obs)

    @torch.no_grad()
    def collect(self, obs, central_obs, shared):
        actions, logp = self.act(obs, deterministic=False)
        values = self.values(central_obs, shared)
        # One host transfer. Compact action IDs are exactly representable in float32.
        result = torch.cat((values, actions.float(), logp), dim=-1).transpose(0, 1).cpu().numpy()
        return result[..., :1], result[..., 1:2].astype(np.int64), result[..., 2:3]
