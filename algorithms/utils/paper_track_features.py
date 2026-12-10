"""Pure tensor helpers for the paper AP-track history actors.

Both history actors (the causal Transformer and the parameter-matched MLP) must
read exactly the same six continuous token features and the same
missing-measurement mask, aligned by physical AP identity rather than by the
per-frame ranking. Keeping the construction in one place is what makes the two
branches interchangeable while leaving the track tokens numerically unchanged.
"""
import torch

from utils.paper_observation import FEATURES, MAX_AP

TRACK_FEATURES = 6


def align_track_history(frames):
    """Align every past frame to the current AP identities.

    ``frames`` has shape ``(batch, frames, FRAME)``. Returns ``distance`` and
    ``load`` of shape ``(batch, MAX_AP, frames)`` holding the measurement of the
    current AP in each frame (zero when that AP was not observed), and ``mask``
    of the same shape that is True where the AP was observed.
    """
    ids = frames[..., FEATURES:]
    current_ids = ids[:, -1]
    matches = ((current_ids[:, :, None, None] == ids[:, None, :, :])
               & (current_ids[:, :, None, None] > 0))
    distance = (matches * frames[:, None, :, 1:1 + MAX_AP]).sum(-1)
    load = (matches * frames[:, None, :, 1 + MAX_AP:FEATURES]).sum(-1)
    return distance, load, matches.any(-1)


def current_track_mask(frames):
    """True for the current AP slots that actually exist."""
    return frames[:, -1, FEATURES:] > 0


def track_token_features(frames):
    """Six continuous features and the mask for every current AP and frame.

    Returns ``(tokens, mask)`` with shapes ``(batch, MAX_AP, frames, 6)`` and
    ``(batch, MAX_AP, frames)``. The features are distance, served load, own UE
    rate, distance change, load change and history age; entries marked False in
    ``mask`` are not measurements and must be zeroed by the consumer.
    """
    distance, load, mask = align_track_history(frames)
    count = frames.shape[1]
    lag = torch.arange(count - 1, -1, -1, device=frames.device, dtype=frames.dtype)
    elapsed = lag.clamp_min(1)
    distance_change = 100 * (distance[..., -1:] - distance) / elapsed
    load_change = (load[..., -1:] - load) / elapsed
    own = frames[:, None, :, 0].expand_as(distance)
    tokens = torch.stack((distance, load, own, distance_change, load_change,
                          (lag / max(count - 1, 1)).expand_as(distance)), -1)
    return tokens, mask


def masked_track_rows(tokens, mask):
    """Flatten tokens and their explicit mask into one row per current AP slot.

    Missing measurements are zeroed and the boolean mask is appended as
    continuous inputs, so the MLP branch sees the same values and the same
    missingness signal as the Transformer branch.
    """
    values = tokens * mask.unsqueeze(-1)
    return torch.cat((values.flatten(-2), mask.to(tokens.dtype)), -1)
