"""Permutation-equivariant delivery model and joint discrete action updates.

The only per-decision state is the most recent arrived slow report. Candidate
changes update both the requesting UE's allocation and the other users' terms.
No online channel draws or simulator calls are needed.
"""
from functools import lru_cache
from pathlib import Path

import numpy as np

from scripts.wcl_predict import NOISE_FRACTIONS, filters
from scripts.peer_control import digest


# Top-L rank masks for the nine physical actions.
_RANK = np.arange(5)
_LENGTH = np.array([2, 3, 4, 5, 2, 3, 4, 5, 1])
_JT = np.arange(9) < 4
_SERVE = (_RANK < np.where(_JT, _LENGTH, 1)[:, None]).astype('f')
_PROTECT = ((_RANK < _LENGTH[:, None]) & (_SERVE == 0)).astype('f')
_PILOT = np.arange(30) % 10
_MIN = np.float32(1e-12)


def _ap_sum(index, values):
    """Batched scatter sum over all users and their ranked APs."""
    b = len(values)
    ids = index + np.arange(b)[:, None, None] * 30
    return np.bincount(ids.ravel(), weights=values.ravel(), minlength=b*30).reshape(b, 30).astype('f')


def _take(vector, index):
    return np.take_along_axis(vector[:, None, :], index, axis=2)


def _dense(index, values):
    result = np.zeros((len(values), 30, 30), dtype='f')
    np.put_along_axis(result, index, values, axis=2)
    return result


@lru_cache(maxsize=128)
def _reduction(speed, taps):
    return filters(float(speed), 1.9, .0025, .0010715, taps, .001)[1].astype('f')


def _batch(array, ndim):
    x = np.asarray(array, dtype='f')
    if x.ndim == ndim:
        return x[None]
    if x.ndim != ndim + 1:
        raise ValueError('Unexpected report shape')
    return x


class State:
    """Slow quantities shared by all candidate choices at a decision."""

    def __init__(self, obs, taps=64):
        self.g = g = _batch(obs['gain'], 2)
        n = len(g)
        if g.shape[1:] != (30, 30) or not np.isfinite(g).all() or np.min(g) < 0:
            raise ValueError('Invalid AP gains')
        self.order = order = np.argsort(g, axis=2)[:, :, -1:-6:-1].copy()
        self.top = top = np.take_along_axis(g, order, axis=2)
        # Exclude first, then sum. Subtracting a dominant serving AP after
        # summation can erase a weak interference floor in float32.
        self.outside = g.copy()
        np.put_along_axis(self.outside, order, 0., axis=2)
        self.cap = _batch(obs['capacity'], 1)
        self.pending = _batch(obs['pending'], 1)
        self.prev = _batch(obs['previous'], 2)
        self.rate = _batch(obs['rate'], 1)
        self.streams = _batch(obs['streams'], 1)
        self.v = _batch(obs['speed'], 0)
        self.elapsed = _batch(obs['elapsed'], 0)
        self.previous = np.take_along_axis(self.prev, order, axis=2)
        self.d = 1. + g.sum(2) - .9*top[:, :, 0]
        # The pilot-noise power is 0.2 times the normalized receiver noise
        # under power=0.2 W, ten pilot symbols and 0.1 W pilot power.
        variance = g.reshape(n, 3, 10, 30).sum(1) + .2
        f = .2 / variance
        bins = np.searchsorted(.5*(NOISE_FRACTIONS[1:]+NOISE_FRACTIONS[:-1]), f)
        vals, code = np.unique(self.v, return_inverse=True)
        bank = np.stack([_reduction(v, taps) for v in vals])
        factor = bank[code[:, None, None], bins]
        self.quality = np.clip(g * (factor/variance)[:, _PILOT], 0., 1.)
        self.q = q = np.take_along_axis(self.quality, order, axis=2)
        self.pilot = np.take_along_axis(g/variance[:, _PILOT], order, axis=2)
        self.primary = _ap_sum(order[:, :, :1], np.ones_like(top[:, :, :1]))
        self.fade = (.25 / (.25 + 4.*top*q/self.d[:, :, None]))**2
        self.loss = q * (1. - self.fade)
        self.price_mass = _ap_sum(order, top * q / self.d[:, :, None])
        self.top_cap = _take(self.cap, order)
        self.top_delay = _take(self.pending, order)
        self.requested = _take(self.primary, order)

    def features(self, actions, *, analytic=False):
        a = np.asarray(actions)
        if a.ndim == 1:
            a = a[None]
        if (a.shape != (len(a), 30) or len(self.g) not in (1, len(a)) or
                a.dtype.kind not in 'iu' or a.min() < 0 or a.max() > 8):
            raise ValueError('Expected an aligned batch of 30 nine-way actions')
        joint = _JT[a][..., None]
        s, protect = _SERVE[a], _PROTECT[a]
        idx, g, q = self.order, self.top, self.q
        # Mean-field branch score and pressure on each AP. Features, not a
        # substitute for the actual beam, queue, or coherent delivery model.
        mass = (g*s).sum(2, keepdims=True)
        branch = s * ((g*q) / (mass + .4*self.d[:, :, None]).clip(min=_MIN))**1.5
        power = branch / _take(_ap_sum(idx, branch), idx).clip(min=_MIN)
        streams = _ap_sum(idx, s)
        count = _take(streams, idx)
        protects = _ap_sum(idx, protect)
        nprotect = _take(protects, idx)
        jt_share = _ap_sum(idx, power*joint)
        jt_ap = _take(jt_share, idx)
        # Nominal distinct-edge upper estimate. Actual repeated messages are
        # deduplicated and queued by the physical model during data collection.
        edges = np.where(joint, s*(_LENGTH[a][..., None] - 1),
                         protect + s*protect.sum(2, keepdims=True))
        messages = _ap_sum(idx, edges)
        capacity = np.maximum(0., self.cap - 1.5872*messages) / streams.clip(min=1)
        headroom = _take(capacity, idx)
        bottleneck = np.min(np.where(s > 0, headroom, 100.), axis=2)
        # In-cluster co-streams and CB requests are protected; unscheduled
        # sites do not radiate. JT leakage protection is local to its cluster.
        busy = (streams > 0).astype('f')
        active = _take(busy, idx)
        unresolved = (active-power).clip(min=0.)
        nulling = np.minimum(1., s + protect*np.minimum(1., 2./nprotect.clip(min=1)))
        effective = nulling * unresolved + (1.-nulling)*np.minimum(unresolved, jt_ap)
        leak = g * (unresolved - self.loss * effective)
        external = np.einsum('bua,ba->bu', self.outside, busy)
        # Co-pilot power can be coherent even after beam suppression.
        dense = _dense(idx, power)
        other_pilot = np.roll(dense,10,axis=1)+np.roll(dense,-10,axis=1)
        aligned = np.einsum('bua,bua->bu', self.g*self.quality, other_pilot)
        coherent = (np.sqrt(4*g*q*power)).sum(2)**2
        residual = ((1-q)*g*power).sum(2)
        interference = 1. + external + leak.sum(2) + 3.*aligned
        signal = coherent + residual
        rate = 12.858 * np.log2(1. + signal / (1.9952623 * interference))
        capped = np.minimum(np.minimum(80., bottleneck), rate)
        if analytic:
            return capped
        scale = np.log1p
        switched = np.abs(s-self.previous).sum(2)
        fields = [
            self.v[:, None]/30., (self.elapsed[:, None] > 0).astype('f'), self.rate/80.,
            _JT[a], _LENGTH[a]/5., (a == 8), (s*(count > 4)).sum(2),
            scale(mass[:, :, 0]), scale(coherent), scale(residual), scale(interference),
            scale(signal/interference), scale(aligned), scale(external), scale(self.d),
            scale(leak.sum(2)), rate/80., capped/80., bottleneck/80.,
            switched, (self.prev.sum(2) - self.previous.sum(2)).clip(min=0.),
            (power*q).sum(2), (s*self.top_delay).sum(2)/10.,
            (s*jt_ap).sum(2), (protect*(1-jt_ap)*active).sum(2),
            (g*power/(self.d[:, :, None]+1.)).sum(2),
        ]
        global_x = np.stack(np.broadcast_arrays(*fields), axis=-1, dtype='f')
        # Shared UE map. Only rank, never UE labels, orders the local features.
        branches = [
            scale(g), scale(g/g[:, :, :1].clip(min=_MIN)), q, self.pilot,
            s, protect, power, (power*q*g/(self.d[:, :, None]+1.)).clip(max=5.),
            count/4., nprotect/2., jt_ap, scale(leak), active, headroom/80.,
            self.requested/4., self.top_cap/100., self.top_delay/10., self.previous,
            _take(self.streams, idx)/4., _take(self.price_mass, idx)/4.,
        ]
        local_x = np.stack(np.broadcast_arrays(*branches), axis=-1, dtype='f')
        return np.concatenate([global_x, local_x.reshape(*a.shape, -1)], axis=2)


class Utility:
    """Evaluate the fitted UE rate response without a training runtime."""

    def __init__(self, path, sha256):
        path = Path(path)
        if digest(path) != sha256:
            raise ValueError('Response model hash mismatch')
        with np.load(path, allow_pickle=False) as f:
            self.mean, self.std = f['mean'], f['std']
            self.layers = [(f[f'w{i}'], f[f'b{i}']) for i in range(3)]

    def __call__(self, state, actions):
        h = state.features(actions)
        shape = h.shape[:2]
        h = ((h - self.mean) / self.std).clip(-6., 6.).reshape(-1, h.shape[-1])
        for w, b in self.layers[:-1]:
            h = h @ w + b
            h *= 1. / (1. + np.exp(np.clip(-h, -40., 40.)))
        w, b = self.layers[-1]
        return (96. / (1. + np.exp(np.clip(-(h @ w + b), -40., 40.)))).reshape(shape)


def improve(state, initial, evaluator, rounds, choices=tuple(range(9)), tolerance=0.):
    """Score all single-user replacements, then rescore simultaneous prefixes.

    Every accepted update increases the predicted team objective. This is not
    a bound on actual system rate. Telemetry and predictions stay fixed while
    searching. The zero-change prefix permits early stopping.
    """
    if len(state.g) != 1 or rounds < 0 or len(set(choices)) != len(choices) or not choices:
        raise ValueError('Expected one state and unique alternatives')
    a = np.array(initial, dtype=np.int64, copy=True)
    users = np.repeat(np.arange(len(a)), len(choices))
    for _ in range(rounds):
        trial = np.broadcast_to(a, (len(users)+1, len(a))).copy()
        trial[np.arange(len(users)), users] = np.tile(choices, len(a))
        totals = evaluator(state, trial).sum(1, dtype=np.float64)
        if not np.isfinite(totals).all():
            raise FloatingPointError('Non-finite predicted utility')
        matrix = totals[:-1].reshape(len(a), -1)
        best = np.asarray(choices)[matrix.argmax(1)]
        gain = matrix.max(1) - totals[-1]
        order = np.argsort(-gain, kind='stable')
        order = order[gain[order] > tolerance]
        if not len(order):
            break
        prefix = np.broadcast_to(a, (len(order), len(a))).copy()
        prefix[:, order] = np.where(np.tri(len(order), dtype=bool), best[order], a[order])
        joint = evaluator(state, prefix).sum(1, dtype=np.float64)
        winner = joint.argmax()
        if joint[winner] <= totals[-1] + tolerance:
            break
        a = prefix[winner]
    return a
