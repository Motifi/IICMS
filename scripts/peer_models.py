"""Networks for CTDE with held mode and cluster-size decisions."""
import math
import torch
from torch import nn
from scripts.peer_tokens import PeerActor
from utils.paper_observation import FEATURES


class UserLinear(nn.Module):
    """A bank of independent linear maps, with a separate parameter slice per UE."""
    def __init__(self, inputs, outputs, users=30):
        super().__init__()
        scale = 1 / math.sqrt(inputs)
        self.weight = nn.Parameter(torch.empty(users, inputs, outputs).uniform_(-scale, scale))
        self.bias = nn.Parameter(torch.empty(users, outputs).uniform_(-scale, scale))

    def forward(self, x):
        return torch.bmm(x.transpose(0,1), self.weight).transpose(0,1) + self.bias


class PaperBank(nn.Module):
    """Section IV two-layer MLP, current observation only, one actor and critic per UE."""
    def __init__(self, critic=False):
        super().__init__()
        self.critic = critic
        self.layers = nn.Sequential(UserLinear(FEATURES*(30 if critic else 1),32),nn.ReLU(),
                                    UserLinear(32,32),nn.ReLU(),UserLinear(32,1 if critic else 9))

    def forward(self, x):
        if x.ndim!=3 or x.shape[1:]!=(30,FEATURES):
            raise ValueError('Expected batches of 30 current paper observations')
        if self.critic:
            x = x.flatten(1)[:,None,:].expand(-1,30,-1)
        out = self.layers(x)
        return out.squeeze(-1) if self.critic else out


def make_actor(kind):
    if kind == 'paper':
        return PaperBank()
    return PeerActor(kind)


def make_critic():
    return PaperBank(critic=True)
