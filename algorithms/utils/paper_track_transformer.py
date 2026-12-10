"""Causal AP-track Transformer for the paper observation layout."""
import math

import torch
from torch import nn

from algorithms.utils.paper_track_features import track_token_features
from utils.paper_observation import FEATURES, MAX_AP


class AttentionBlock(nn.Module):
    """Single-head pre-normalized self-attention with an explicit missing-token mask."""
    def __init__(self, width):
        super().__init__()
        self.attention_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.projection = nn.Linear(width, width)
        self.ffn = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width),
                                 nn.GELU(), nn.Linear(2 * width, width))

    def forward(self, tokens, valid):
        q, k, v = self.qkv(self.attention_norm(tokens)).chunk(3, dim=-1)
        scores = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
        weights = scores.masked_fill(~valid.unsqueeze(-2), torch.finfo(q.dtype).min).softmax(-1)
        attended = (weights * valid.unsqueeze(-2)) @ v
        mixed = tokens + self.projection(attended)
        return (mixed + self.ffn(mixed)) * valid.unsqueeze(-1)


class TrackTransformer(nn.Module):
    """Time attention along a physical AP track, then spatial attention across current APs."""
    def __init__(self, width=16):
        super().__init__()
        self.embed = nn.Linear(6, width)
        self.time_attention = AttentionBlock(width)
        self.space_attention = AttentionBlock(width)
        self.readout = nn.Linear(MAX_AP * width, 32, bias=False)
        nn.init.zeros_(self.readout.weight)

    def forward(self, frames):
        # Rank can change. Align every past distance and load to the current AP identity.
        tokens, valid = track_token_features(frames)
        current_ids = frames[..., FEATURES:][:, -1]
        tokens = self.time_attention(self.embed(tokens), valid)[..., -1, :]
        tokens = self.space_attention(tokens, current_ids > 0)
        return self.readout(tokens.flatten(1))
