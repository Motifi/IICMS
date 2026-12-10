"""Two-layer IICMS policy and optional residual attention over reported AP tracks."""
import math

import torch
from torch import nn
from utils.paper_observation import FEATURES, FRAME, MAX_AP

from algorithms.utils.paper_track_features import track_token_features


class PaperBase(nn.Module):
    def __init__(self, args, obs_dim, role):
        super().__init__()
        self.frames = int(args.obs_frames)
        self.agents = int(args.num_agents) if role == 'critic' else 1
        if obs_dim != self.agents * self.frames * FRAME:
            raise ValueError('Paper model requires complete equation (19) observation frames')
        self.instant = nn.Sequential(nn.Linear(self.agents * FEATURES, 32), nn.ReLU(),
                                     nn.Linear(32, 32), nn.ReLU())
        self.use_history = role == 'actor' and args.paper_actor in ('mobility', 'track_mlp')
        self.history_difference = role == 'actor' and bool(getattr(args, 'paper_history_difference', 0))
        if self.history_difference and (args.paper_actor not in ('transformer', 'track_mlp') or self.frames < 2):
            raise ValueError('A history difference requires a multi-frame AP-track actor')
        self.track_transformer = None
        self.track_mlp = None
        if role == 'actor' and getattr(args, 'paper_motion_aux', 0.0):
            with torch.random.fork_rng(devices=[]):
                self.motion_forecast = nn.Linear(32, MAX_AP)
                nn.init.zeros_(self.motion_forecast.weight)
                nn.init.zeros_(self.motion_forecast.bias)
        if role == 'actor' and args.paper_actor == 'transformer':
            from algorithms.utils.paper_track_transformer import TrackTransformer
            self.use_history = True
            with torch.random.fork_rng(devices=[]):
                self.track_transformer = TrackTransformer()
        elif role == 'actor' and args.paper_actor == 'track_mlp':
            from algorithms.utils.paper_track_mlp import TrackMLP
            self.use_history = True
            with torch.random.fork_rng(devices=[]):
                self.track_mlp = TrackMLP(self.frames)
        elif self.use_history:
            # Preserve initial instantaneous policy, head and critic weights across matched seeds.
            with torch.random.fork_rng(devices=[]):
                self.query = nn.Linear(2, 8)
                self.key = nn.Linear(5, 8)
                self.value = nn.Sequential(nn.Linear(5, 8), nn.ReLU())
                self.gate = nn.Linear(3, 1)
                nn.init.zeros_(self.gate.weight)
                nn.init.constant_(self.gate.bias, -1.5)
                self.residual = nn.Linear(MAX_AP * 8, 32, bias=False)
                nn.init.zeros_(self.residual.weight)

    def forward(self, obs):
        window = obs.reshape(-1, self.agents, self.frames, FRAME)
        current = window[:, :, -1, :FEATURES].flatten(1)
        output = self.instant(current)
        if self.track_transformer is not None or self.track_mlp is not None:
            frames = window[:, 0]
            if self.history_difference:
                repeated = frames[:, -1:].expand_as(frames)
                frames = torch.cat((frames, repeated), dim=0)
            if self.track_transformer is not None:
                residual = self.track_transformer(frames)
            else:
                tokens, mask = track_token_features(frames)
                residual = self.track_mlp(tokens, mask)
            if self.history_difference:
                full, current = residual.chunk(2, dim=0)
                residual = full - current
            return output + residual
        if not self.use_history or self.frames == 1:
            return output
        history = window[:, 0, :-1]
        latest = window[:, 0, -1]
        ids = latest[:, FEATURES:]
        matches = (ids[:, :, None, None] == history[:, None, :, FEATURES:]) & (ids[:, :, None, None] > 0)
        # A rank may change from frame to frame. Aggregate only the matching physical AP.
        present = matches.any(dim=-1)
        dtype = obs.dtype
        aligned_dist = (matches * history[:, None, :, 1:1+MAX_AP]).sum(-1)
        aligned_rate = (matches * history[:, None, :, 1+MAX_AP:FEATURES]).sum(-1)
        dist = latest[:, 1:1+MAX_AP]
        rate = latest[:, 1+MAX_AP:FEATURES]
        # Distance difference in tens of meters keeps movement comparable to rate features.
        distance_change = (dist.unsqueeze(-1) - aligned_dist) * 100
        elapsed = torch.arange(self.frames-1, 0, -1, device=obs.device, dtype=dtype)
        age = (elapsed / (self.frames-1)).expand_as(aligned_dist)
        own_rate_change = (latest[:, :1] - history[:, :, 0])[:, None].expand_as(aligned_dist)
        features = torch.stack((aligned_dist, aligned_rate, distance_change / elapsed,
                                own_rate_change, age), dim=-1)
        query = self.query(torch.stack((dist, rate), dim=-1))
        score = (query.unsqueeze(-2) * self.key(features)).sum(-1) / math.sqrt(8)
        weights = score.masked_fill(~present, torch.finfo(dtype).min).softmax(-1) * present
        track = (weights.unsqueeze(-1) * self.value(features)).sum(-2)
        # Stationary UEs still see changes in AP traffic and their own rates.
        changes = torch.stack((distance_change, rate.unsqueeze(-1) - aligned_rate,
                               own_rate_change), dim=-1)
        evidence = (changes.abs() * present.unsqueeze(-1)).amax(-2)
        gate = self.gate(evidence).sigmoid().squeeze(-1)
        return output + self.residual((gate.unsqueeze(-1) * track).flatten(1))
