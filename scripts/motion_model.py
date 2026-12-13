"""Small shared actors over causally aligned AP reports."""
from pathlib import Path

import torch
from torch import nn

from scripts.motion_data import HISTORY, WIDTH, Memory
from scripts.peer_control import digest

KINDS = ('st', 'mlp', 'gru', 'current', 'blind_speed')


def block():
    return nn.TransformerEncoderLayer(32, 4, 64, dropout=0., batch_first=True, norm_first=True)


class Actor(nn.Module):
    """Per-AP temporal encoding followed by spatial fusion and a common flat head."""

    def __init__(self, kind):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(kind)
        self.kind = kind
        if kind == 'mlp':
            self.time = nn.Sequential(nn.Linear(HISTORY*WIDTH, 32), nn.SiLU())
            self.space = nn.Sequential(nn.Linear(160, 107), nn.SiLU())
            hidden = 107
        else:
            self.input = nn.Linear(WIDTH, 32)
            if kind == 'gru':
                self.time = nn.GRU(32, 32, batch_first=True)
            else:
                self.time = block()
                self.pos = nn.Parameter(torch.randn(1, HISTORY, 32)*.02)
            self.space = nn.Sequential(block(), nn.LayerNorm(32))
            hidden = 160
        self.head = nn.Sequential(nn.Linear(hidden, 64), nn.SiLU(), nn.Linear(64, 9))

    def forward(self, x):
        if x.shape[-3:] != (HISTORY, 5, WIDTH):
            raise ValueError('Expected four time-aligned sets of five APs')
        inp = x.reshape(-1, HISTORY, 5, WIDTH).transpose(1, 2)
        if self.kind == 'mlp':
            y = self.time(inp.flatten(2))
            z = self.space(y.flatten(1))
        else:
            track = inp.reshape(-1, HISTORY, WIDTH)
            if self.kind == 'blind_speed':
                track = track.clone()
                track[..., 26:30] = 0
            if self.kind == 'current':
                track = track.clone()
                track[:, :-1] = 0
                track[..., -2] = 0
            embedded = self.input(track)
            if self.kind == 'gru':
                y = self.time(embedded)[0][:, -1]
            else:
                # Only the last query is read. No autoregressive predictions on older frames.
                y = self.time(embedded+self.pos, src_key_padding_mask=track[..., -1] < .5)[:, -1]
            z = self.space(y.reshape(-1, 5, 32)).flatten(1)
        return self.head(z).reshape(*x.shape[:-3], 9)


def load(spec):
    path = Path(spec['path'])
    if digest(path) != spec['sha256']:
        raise ValueError('Model changed')
    ck = torch.load(path, map_location='cpu', weights_only=True)
    if (ck['kind'], ck['seed'], ck['stage'], ck['period'], ck['reward']) != (
            spec['kind'], spec['seed'], spec['stage'], 10, 'team'):
        raise ValueError('Checkpoint metadata mismatch')
    model = Actor(spec['kind'])
    model.load_state_dict(ck['actor'])
    return model.eval()


def policy(spec):
    actor = load(spec)
    memory = Memory()

    @torch.inference_mode()
    def decide(c):
        logits = actor(torch.from_numpy(memory(c)))
        if logits.shape != (30, 9) or not torch.isfinite(logits).all():
            raise ValueError('Invalid output')
        return logits.argmax(-1).numpy()
    return decide
