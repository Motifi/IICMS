"""Small observation changes for independent paper actors on reported peer CSI."""
import numpy as np

from scripts.peer_control import original_obs
from scripts.peer_features import DIM, FEATURES, tokens
from utils.paper_observation import FEATURES as PAPER_DIM, MAX_AP

LIGHT = ('paper_load', 'paper_gain')
INDEPENDENT = ('paper', *LIGHT)
SHARED = ('dense', 'attention')
KINDS = (*INDEPENDENT, *SHARED)


def _combine(kind, raw, counts, gains=None):
    if kind == 'paper_gain':
        raw = np.concatenate((raw[..., :1], gains, raw[..., 1+MAX_AP:]), axis=-1)
    return np.concatenate((raw, counts), axis=-1).astype(np.float32, copy=False)


def actor_inputs(kind, raw, features):
    """Extract the actor's observation from an archived demonstration batch."""
    if kind == 'paper':
        return raw
    if kind in SHARED:
        return features
    if kind not in LIGHT:
        raise ValueError(f'Unknown actor {kind!r}')
    if raw.shape[-1] != PAPER_DIM or features.shape != (*raw.shape[:-1], MAX_AP, DIM):
        raise ValueError('Expected aligned paper and AP observations')
    return _combine(kind, raw, features[..., FEATURES.index('primary_count')],
                    features[..., FEATURES.index('snr_db')])


def observe(c, kind, raw=None):
    """The compact online path needs only the arrived ranking and slow gains."""
    if kind in SHARED:
        return tokens(c)
    if kind not in INDEPENDENT:
        raise ValueError(f'Unknown actor {kind!r}')
    if raw is None:
        raw = original_obs(c)
    if kind == 'paper':
        return raw
    order = c._candidate_ap_order()
    p = c.physical_parameters
    counts = np.bincount(order[:, 0], minlength=c.ap_num)[order] / p.max_ap_streams
    gains = None
    if kind == 'paper_gain':
        beta = np.take_along_axis(c._radio_report.gain, order, axis=1)
        noise = 1.380649e-23 * 290 * c.bandwidth_hz * 10 ** (p.noise_figure_db / 10)
        gains = np.log10(np.maximum(beta / (noise / c.power_w), 1e-8)) / 4
    return _combine(kind, raw, counts, gains)
