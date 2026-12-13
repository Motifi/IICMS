"""Paired method comparisons on crossed training seeds and network layouts."""
from numbers import Integral

import numpy as np


N_SEEDS = 3
BASELINES = ('greedy', 'corrected-greedy', 'rssi-dc', 'rssi-sc')


def _validate(rates, light):
    if light not in ('paper_load', 'paper_gain'):
        raise ValueError("light must be 'paper_load' or 'paper_gain'")
    names = ('attention', 'dense', light, *BASELINES)
    if not isinstance(rates, dict) or set(rates) != set(names):
        raise ValueError(f'Expected exactly these methods: {names}')
    arrays = {}
    for name in names:
        a = np.asarray(rates[name])
        if a.dtype.kind not in 'iuf':
            raise ValueError(f'{name} rates must be real numbers')
        a = a.astype(np.float64, copy=False)
        if not np.isfinite(a).all() or (a < 0).any():
            raise ValueError(f'{name} rates must be finite and nonnegative')
        if name == 'attention':
            if a.ndim != 2 or a.shape[1] == 0:
                raise ValueError('Expected a nonempty training-seed by layout matrix')
            n = a.shape[1]
        shape = (n,) if name in BASELINES else (N_SEEDS, n)
        if a.shape != shape:
            raise ValueError(f'{name} has shape {a.shape}, expected {shape}')
        arrays[name] = a
    return arrays


def _intervals(deltas, n, repetitions, seed):
    """Resample paired rows and columns independently, sharing draws across pairs."""
    rng = np.random.default_rng(seed)
    distribution = {key: np.empty(repetitions) for key in deltas}
    # Multinomial counts give the same empirical means as draws with replacement.
    # Blocking keeps the temporary layout-count matrix bounded for large panels.
    block = max(1, min(8192, 500_000 // n))
    p_seed = np.full(N_SEEDS, 1. / N_SEEDS)
    p_layout = np.full(n, 1. / n)
    for start in range(0, repetitions, block):
        stop = min(start + block, repetitions)
        rows = rng.multinomial(N_SEEDS, p_seed, size=stop - start)
        cols = rng.multinomial(n, p_layout, size=stop - start)
        for key, d in deltas.items():
            if d.ndim == 1:
                # Neither deterministic policy has any training-seed variability.
                sample = np.einsum('bj,j->b', cols, d) / n
            else:
                sample = np.einsum('bi,ij,bj->b', rows, d, cols) / (N_SEEDS * n)
            distribution[key][start:stop] = sample
    return {k: np.percentile(v, [2.5, 97.5]).tolist() for k, v in distribution.items()}


def paired_statistics(rates, light, *, repetitions=50000, seed=261213):
    """Summarize deterministic throughput (Mbps), matching by input position.

    The three learned methods must have the same training seeds in row order.
    All seven methods must share layout order. Pass one value per layout for
    each untrained reference. Intervals are marginal two-sided 95% percentiles.
    A tie is not a win. A zero reference mean gives a null relative gain.
    """
    for name, value, minimum in (('repetitions', repetitions, 1), ('seed', seed, 0)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
            raise ValueError(f'{name} must be an integer >= {minimum}')
    repetitions, seed = int(repetitions), int(seed)
    arrays = _validate(rates, light)
    n = arrays['attention'].shape[1]
    primary = [('attention', light), (light, 'greedy'), ('greedy', 'rssi-dc'),
               ('greedy', 'rssi-sc')]
    pairs = primary + [('attention', 'dense'), ('attention', 'greedy'),
                       ('attention', 'corrected-greedy'), (light, 'corrected-greedy'),
                       ('dense', 'greedy')]
    methods = {}
    for name, x in arrays.items():
        methods[name] = dict(mean_mbps=float(x.mean()),
                             by_seed_mbps=x.mean(1).tolist() if x.ndim == 2 else None,
                             by_layout_mbps=(x.mean(0) if x.ndim == 2 else x).tolist())
    deltas, comparisons = {}, {}
    for left, right in pairs:
        key = f'{left}_vs_{right}'
        # NumPy broadcasts a deterministic reference only over the learned rows.
        d = arrays[left] - arrays[right]
        deltas[key] = d
        average = float(d.mean())
        ref = methods[right]['mean_mbps']
        layout = d.mean(0) if d.ndim == 2 else d
        comparisons[key] = dict(
            left=left, right=right, mean_delta_mbps=average,
            gain_pct=100. * (average / ref) if ref else None,
            layout_wins=int((layout > 0).sum()),
            by_seed_delta_mbps=d.mean(1).tolist() if d.ndim == 2 else None,
            by_layout_delta_mbps=layout.tolist(),
        )
    for key, interval in _intervals(deltas, n, repetitions, seed).items():
        comparisons[key]['ci95_mbps'] = interval
    keys = [f'{left}_vs_{right}' for left, right in primary]
    return dict(
        light=light, n_layouts=n, n_training_seeds=N_SEEDS, repetitions=repetitions,
        seed=seed, methods=methods, comparisons=comparisons, primary_pairs=keys,
        primary_means_positive=all(comparisons[k]['mean_delta_mbps'] > 0 for k in keys),
        primary_lower_bounds_positive=all(comparisons[k]['ci95_mbps'][0] > 0 for k in keys),
    )
