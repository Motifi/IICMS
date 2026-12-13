"""Matched dense and transformer actors for the reported AP features."""
import torch
from torch import nn

from scripts.peer_features import DIM, FEATURES, LABELS, tokens

__all__ = ('DIM', 'FEATURES', 'LABELS', 'tokens', 'PeerActor')


class PeerActor(nn.Module):
    """One shared UE actor. Only the five AP tokens of a given UE interact."""

    def __init__(self, kind: str):
        super().__init__()
        self.kind = kind
        if kind == 'attention':
            self.encoder = nn.Sequential(
                nn.Linear(DIM, 32),
                *(nn.TransformerEncoderLayer(32, 4, 64, dropout=0., batch_first=True,
                                             norm_first=True) for _ in range(2)),
                nn.LayerNorm(32),
            )
            width = 5 * 32
        elif kind == 'dense':
            self.encoder = nn.Sequential(nn.Flatten(1), nn.Linear(5 * DIM, 144), nn.ReLU())
            width = 144
        else:
            raise ValueError(f'Unknown peer actor {kind!r}')
        self.readout = nn.Sequential(nn.Linear(width, 64), nn.ReLU())
        self.head = nn.Linear(64, len(LABELS))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-2:] != (5, DIM):
            raise ValueError(f'Expected AP tokens of shape (..., 5, {DIM})')
        features = self.encoder(x.reshape(-1, 5, DIM)).flatten(1)
        logits = self.head(self.readout(features))
        return logits.reshape(*x.shape[:-2], len(LABELS))
