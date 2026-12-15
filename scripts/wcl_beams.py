"""Slow interference prices and AP-constrained downlink directions.

The fast stage receives local estimates at each AP, or a compatible quantized
snapshot for its JT cluster. It never receives the data channel or air rate.
"""
from dataclasses import dataclass

import numpy as np

from envs.physical_downlink import downlink_beams, unit_vector


@dataclass(frozen=True)
class Precoders:
    """Available comparisons on identical pilot/control/payload resources."""

    spatial: str = 'priced'
    allocation: str = 'projected'
    ridge: float = .25
    residual: float = .1
    exposure: float = .4
    exponent: float = 1.5

    def __post_init__(self):
        if self.spatial not in ('reference', 'partial', 'local', 'priced', 'full'):
            raise ValueError('Unknown spatial comparison')
        if self.allocation not in ('equal', 'fractional', 'projected', 'share', 'gain'):
            raise ValueError('Unknown power allocation')
        if not (np.isfinite([self.ridge, self.residual, self.exposure, self.exponent]).all()
                and self.ridge > 0 and 0 <= self.residual <= 1 and self.exposure >= 0
                and self.exponent > 0):
            raise ValueError('Invalid precoder constants')

    @property
    def priced(self):
        return self.spatial in ('priced', 'full') or self.allocation in ('projected', 'gain')


def exposure_codes(gain, noise_per_watt, residual):
    """Quantize a reported slow interference scale to signed 16-bit log2 units."""
    scale = noise_per_watt + gain.sum(1) - (1. - residual) * gain.max(1)
    if not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError('Invalid reported gain scale')
    return np.clip(np.rint(256. * np.log2(scale)), -32768, 32767).astype(np.int16)


def directions(local, error, serving, protection, joint, power, noise, cfg, price):
    """Single-site and joint regularized directions with the same per-AP limit.

    Partial MMSE includes co-scheduled users and approved CB requests. The
    unrestricted alternative considers all local estimates. In the priced
    joint solve all users are included, so no remote activity vector is needed.
    """
    users, aps, m = local.shape
    if cfg.spatial == 'reference':
        return unit_vector(downlink_beams(local, error, serving, protection, joint, power, noise))
    partial = serving | (protection > 0)
    h = local.transpose(1, 2, 0).astype(np.complex128)
    if cfg.spatial in ('partial', 'local'):
        weight = partial if cfg.spatial == 'partial' else np.ones_like(partial)
        diag = noise / power + (error * weight).sum(0)
    else:
        weight = partial * price[:, None] if cfg.spatial == 'priced' else np.broadcast_to(price[:, None], serving.shape)
        diag = np.full(aps, cfg.ridge)
    gram = (h * weight.T[:, None]) @ h.conj().transpose(0, 2, 1)
    gram[:, np.arange(m), np.arange(m)] += diag[:, None]
    dirs = np.linalg.solve(gram, h).transpose(2, 0, 1) * serving[..., None]
    if joint:
        if cfg.spatial in ('partial', 'local'):
            # Retain the existing joint SLNR. Only the local stage has changed.
            orig = downlink_beams(local, error, serving, np.zeros_like(protection), joint, power, noise)
            ids = np.fromiter(joint, dtype=int)
            dirs[ids] = orig[ids]
        else:
            # Including the desired rank-one term scales the matched solution
            # by a positive scalar (Sherman-Morrison). Directions are unchanged.
            for k, (estimate, _) in joint.items():
                a = np.flatnonzero(serving[k])
                stack = estimate[:, a].reshape(users, -1).T.astype(np.complex128)
                gram = (stack * price) @ stack.conj().T
                gram.flat[::len(gram)+1] += cfg.ridge
                dirs[k, a] = np.linalg.solve(gram, stack[:, k]).reshape(-1, m)
    return unit_vector(dirs)


def amplitudes(unit, local, error, serving, joint, power, cfg, price):
    """Normalize nonnegative branch weights over scheduled streams at each AP.

    A JT stream uses one common exchanged estimate for both its direction and
    branch score. The cluster sum below needs no instantaneous CSI from
    outside that cluster. Zero-score users fall back to uniform power only
    when the entire AP has no direction with positive score.
    """
    if cfg.allocation == 'equal':
        return np.sqrt(power / serving.sum(0).clip(min=1))[None, :, None]
    u, a = np.nonzero(serving)
    mu, variance = local[u, a].copy(), error[u, a].copy()
    if joint:
        # Most streams use the very same simultaneous peer snapshot.
        snapshots = {}
        for k, (est, err) in joint.items():
            snapshots.setdefault(id(est), (est, err, []))[2].append(k)
        flag = np.zeros(len(serving), dtype=bool)
        for est, err, keys in snapshots.values():
            flag.fill(False)
            flag[keys] = True
            idx = flag[u]
            mu[idx] = est[u[idx], a[idx]]
            variance[idx] = err[u[idx], a[idx]]
    moment = np.mean(np.abs(mu)**2, axis=-1) + variance
    total = np.bincount(u, weights=moment, minlength=len(serving))
    if cfg.allocation == 'fractional':
        score = np.sqrt(moment)
    elif cfg.allocation == 'share':
        score = moment / np.maximum(total[u], 1e-30)
    else:
        aligned = np.abs(np.einsum('ij,ij->i', mu.conj(), unit[u, a]))**2 / unit.shape[-1]
        if cfg.allocation == 'projected':
            score = (aligned / (total[u] + cfg.exposure / price[u]).clip(min=1e-30)) ** cfg.exponent
        else:
            score = aligned * price[u]
    sums = np.bincount(a, weights=score, minlength=serving.shape[1])
    frac = np.divide(score, sums[a], out=1. / serving.sum(0)[a], where=sums[a] > 0)
    amp = np.zeros(serving.shape)
    amp[u, a] = np.sqrt(power * frac)
    return amp[..., None]


class PriceUpdate:
    """Controller-to-AP transmission, applied at the next 10 ms boundary."""

    def __init__(self, config):
        self.config = config
        self.pending = None
        self.price = None
        self.bits = 0

    def announce(self, radio, report):
        if not self.config.priced:
            return
        if self.pending is not None:
            raise RuntimeError('Previous price update has not been received')
        codes = exposure_codes(report.gain, radio.noise / radio.power, self.config.residual)
        bits = np.full_like(radio.capacity, 8 * (16 + codes.nbytes))
        sent = radio.downlink.send(bits, radio.time, radio.time + radio.step_s - radio.latency - radio.processing,
                                   'coordination')
        if not np.isfinite(sent).all():
            raise RuntimeError('Price message rejected')
        self.pending = sent.max() + radio.latency + radio.processing, codes
        self.bits += int(bits.sum())

    def apply(self, time):
        if self.pending is not None and self.pending[0] <= time + 1e-12:
            self.price = np.exp2(-self.pending[1].astype(float) / 256.)
            self.pending = None

    def compute(self, local, error, serving, protection, joint, power, noise):
        if self.config.priced and self.price is None:
            # Before the first message, use the original equal-power rule.
            dirs = downlink_beams(local, error, serving, protection, joint, power, noise)
            return unit_vector(dirs) * np.sqrt(power / serving.sum(0).clip(min=1))[None, :, None]
        unit = directions(local, error, serving, protection, joint, power, noise, self.config, self.price)
        return unit * amplitudes(unit, local, error, serving, joint, power, self.config, self.price)
