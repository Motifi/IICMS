"""Finite-antenna signal remaining after nulling estimated co-pilot channels.

Standalone stationary calculation. No policy, training data or study outcomes
are loaded. Accepted speed units are m/s. The Monte Carlo check draws channels
and noisy pilot histories before forming a predictor. It does not sample from
the distribution of the projected signal used in the analytic formula.
"""
import argparse
import csv
import hashlib
import json
from math import factorial
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if __name__ == '__main__':
    for key in ('MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[key] = '1'
    from scripts.wcl_host import bind
    MASK = bind()

import numpy as np
from scripts.wcl_predict import isotropic


CARRIER = 1.9
BLOCK = 0.0025
HORIZON = 0.0010715


def problem(speeds, powers, noise, taps):
    """Normalize D to one. The columns of L^-1 R diag(beta) have Gram matrix G."""
    v = np.asarray(speeds, float)
    p = np.asarray(powers, float)
    if (v.ndim != 1 or p.shape != v.shape or v.size < 2 or not np.isfinite(v).all()
            or not np.isfinite(p).all() or v.min() < 0 or p.min() <= 0
            or not 0 < noise < 1 or not isinstance(taps, (int, np.integer)) or taps < 1):
        raise ValueError('Expected two or more speeds, positive powers, noise and history')
    beta = (1 - noise) * p / p.sum()
    grid = BLOCK * np.arange(taps)
    first = sum(b * isotropic(s, CARRIER, grid) for b, s in zip(beta, v))
    cov = first[np.abs(np.subtract.outer(np.arange(taps), np.arange(taps)))]
    cov += noise * np.eye(taps)
    target = np.stack([b * isotropic(s, CARRIER, grid + HORIZON) for b, s in zip(beta, v)], axis=1)
    return v, beta, np.linalg.cholesky(cov), target


def residual(matrix, k):
    """Compute column residuals before taking a Gram matrix to limit cancellation."""
    others = np.delete(matrix, k, axis=1)
    y = matrix[:, k]
    coeff, _, rank, _ = np.linalg.lstsq(others, y, rcond=1.e-11)
    err = y - others @ coeff
    return int(rank), float(err @ err)


def moments(speeds, powers, noise=.03, taps=64, antennas=4):
    """Per-user estimates for the optimal beam nulling just the other pilot users.

    Ratios are relative to the per-antenna channel variance (unit-mean signal
    with a fixed unit beam). Retained fraction divides *expectations* of the
    estimated powers with and without null constraints.
    """
    if not isinstance(antennas, (int, np.integer)) or antennas < 1:
        raise ValueError('Expected a positive antenna count')
    v, beta, root, target = problem(speeds, powers, noise, taps)
    a = np.linalg.solve(root, target)
    results = []
    for k, b in enumerate(beta):
        rank, gap = residual(a, k)
        dim = max(0, antennas - rank)
        estimate = (a[:, k] @ a[:, k]) / b
        null_power = dim * gap / b
        if not -1.e-10 <= null_power <= antennas * estimate + 1.e-10 or estimate > 1 + 1.e-10:
            raise ArithmeticError('Projected power violates projection bounds')
        results.append(dict(user=k, speed=float(v[k]), other_rank=rank, null_dim=dim,
                            estimate_fraction=float(estimate), nmse=float(1 - estimate),
                            projected=float(null_power),
                            retained=float(null_power / (antennas * estimate)) if estimate else 0.,
                            actual=float(null_power + 1 - estimate) if dim else 0.))
    return results


def leading(center, offsets, powers, noise=.03, taps=64, antennas=4):
    """Coefficient of spread^(2q-2) for v_i=center*(1+spread*offsets_i).

    Differentiate the target columns at the common center. The whitening
    matrix is shared, so its value at zero spread suffices for the leading term.
    """
    offsets = np.array(offsets, float)
    q = len(offsets)
    if (center <= 0 or len(set(offsets)) != q or not np.isfinite(offsets).all()
            or antennas < q or taps < q):
        raise ValueError('Need a positive center, distinct offsets and sufficient dimensions')
    _, beta, root, _ = problem([center] * q, powers, noise, taps)
    phase = (2 * np.pi * center * CARRIER * 1.e9 / 299792458.) * (BLOCK * np.arange(taps) + HORIZON)
    angles = 2 * np.pi * np.arange(1024) / 1024
    x = phase[:, None] * np.cos(angles)
    expansion = np.stack([(x**j * np.cos(x + j * np.pi / 2)).mean(1) / factorial(j)
                          for j in range(q)], axis=1)
    a = np.linalg.solve(root, expansion)
    rank, gap = residual(a, q-1)
    if rank != q-1 or gap < 1.e-25:
        raise ValueError('Degenerate derivative columns')
    products = [np.prod(t - np.delete(offsets, k)) for k, t in enumerate(offsets)]
    return (antennas - q + 1) * beta * gap * np.square(products)


def channel_factors(speeds, beta, taps):
    """Independent angular integration for a whole channel path, including the target."""
    times = np.r_[-BLOCK * np.arange(taps), HORIZON]
    angles = 2 * np.pi * (np.arange(1536) + .5) / 1536
    nodes = np.cos(angles)
    for s, b in zip(speeds, beta):
        phase = np.outer(times * 2 * np.pi * s * CARRIER * 1.e9 / 299792458., nodes)
        basis = np.exp(1j * phase)
        cov = b * (basis @ basis.conj().T).real / nodes.size
        eig, vec = np.linalg.eigh(cov)
        if eig.min() < -1.e-11 * b:
            raise ArithmeticError('Invalid path covariance')
        keep = eig > 1.e-14 * b
        yield np.sqrt(eig[keep])[:, None] * vec[:, keep].T


def monte_carlo(speeds, powers, noise, taps, antennas, draws, seed):
    """Test analytic predictions against direct channel and noise generation."""
    calc = moments(speeds, powers, noise, taps, antennas)
    if draws < 2 or any(x['null_dim'] == 0 for x in calc):
        raise ValueError('Need multiple draws and feasible unit nulling beams')
    v, beta, root, target = problem(speeds, powers, noise, taps)
    w = np.linalg.solve(root.T, np.linalg.solve(root, target))
    factors = list(channel_factors(v, beta, taps))
    rng = np.random.default_rng(seed)

    def normal(shape):
        return (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / np.sqrt(2.)

    measurements = [[] for _ in v]
    for start in range(0, draws, 512):
        n = min(draws - start, 512)
        pilot = np.sqrt(noise) * normal((n * antennas, taps))
        truth = []
        for factor in factors:
            path = normal((n * antennas, factor.shape[0])) @ factor
            pilot += path[:, :-1]
            truth.append(path[:, -1])
        actual = np.stack(truth, axis=-1).reshape(n, antennas, len(v))
        est = (pilot @ w).reshape(n, antennas, len(v))
        for k, info in enumerate(calc):
            others = np.delete(est, k, axis=2)
            left, singular, _ = np.linalg.svd(others, full_matrices=True)
            rank = info['other_rank']
            if not np.all((singular > singular[:, :1] * 1.e-10).sum(1) == rank):
                raise ArithmeticError('Unresolved sample rank')
            basis = left[:, :, rank:]
            h = est[:, :, k]
            z = np.einsum('naj,na->nj', basis.conj(), h)
            u = np.einsum('naj,nj->na', basis, z)
            norm = np.linalg.norm(u, axis=1, keepdims=True)
            # If the target is also in the space being nulled, any unit null
            # vector works. Retain that case in the measured leakage.
            u = np.where(norm > 1.e-11, u / np.maximum(norm, 1.e-11), basis[:, :, 0])
            beam = lambda y: np.abs(np.einsum('na,naj->nj', u.conj(), y))**2 / beta
            pred, real = beam(est), beam(actual)
            if np.delete(pred, k, axis=-1).max() > 1.e-15:
                raise ArithmeticError('Estimated co-pilot leakage after nulling')
            metrics = np.column_stack((pred[:, k], real[:, k], np.delete(real, k, axis=1)))
            measurements[k].append(metrics)

    rows = []
    for k, info in enumerate(calc):
        ids = [j for j in range(len(v)) if j != k]
        targets = [info['projected'], info['actual'], *[calc[j]['nmse'] for j in ids]]
        keys = ['projected', 'actual', *[f'leak_to_{j}' for j in ids]]
        x = np.concatenate(measurements[k], axis=0)
        for metric, reference, values in zip(keys, targets, x.T):
            se = values.std(ddof=1) / np.sqrt(draws)
            avg = values.mean()
            err = abs(avg - reference)
            if not np.isfinite(err) or err > 6 * se + 1.e-9:
                raise ArithmeticError((k, metric, avg, reference, se))
            rows.append(dict(user=k, metric=metric, reference=reference, observed=float(avg),
                             stderr=float(se), error=float(err), draws=draws))
    return rows


def study(draws, seed):
    rows, checks = [], []
    for center in (12, 24):
        for label, powers in [('equal', [1, 1, 1]), ('near_far', [.8, .15, .05])]:
            for noise in (.001, .03, .1, .5):
                offsets = np.arange(-1, 2)
                for taps in (1, 3, 16, 64, 192):
                    coeff = leading(center, offsets, powers, noise, taps) if taps >= 3 else None
                    for spread in (0., .0001, .0002, .0005, .001, .002, .005, .01, .025, .05, .1, .15, .2, .25):
                        params = dict(center=center, spread=spread, powers=label, noise=noise, taps=taps)
                        speeds = center * (1 + spread * offsets)
                        predicted = moments(speeds, powers, noise, taps)
                        for k, item in enumerate(predicted):
                            asymptote = None if coeff is None else coeff[k] * spread**4
                            rows.append(dict(**params, **item, leading=asymptote))
                        if ((center, label, noise, taps) == (24, 'equal', .03, 64)
                                and spread in (0., .001, .01, .10, .25)) or (
                                spread == .25 and noise == .03 and (center, label, taps) in [
                                    (24, 'near_far', 64), (12, 'equal', 64), (24, 'equal', 3)]):
                            trial_seed = seed + len(checks)
                            results = monte_carlo(speeds, powers, noise, taps, 4, draws, trial_seed)
                            checks.extend(dict(**params, seed=trial_seed, **x) for x in results)
    return rows, checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--draws', type=int, default=16384)
    parser.add_argument('--seed', type=int, default=261216)
    args = parser.parse_args()
    path = args.output
    if path.exists():
        raise ValueError('Refusing to overwrite previous calculations')
    tables = dict(zip(('moments.csv', 'simulation.csv'), study(args.draws, args.seed)))
    path.mkdir(exist_ok=False, parents=True)
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    for name, rows in tables.items():
        with (path/name).open('x', newline='', encoding='utf8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    summary = dict(role='Stationary Gaussian co-pilot check, no policy data',
                   draws_per_setting=args.draws, base_seed=args.seed, antennas=4,
                   block_s=BLOCK, horizon_s=HORIZON, carrier_ghz=CARRIER, affinity=MASK,
                   scripts={n: sha(ROOT/'scripts'/n) for n in ('wcl_nulling.py', 'wcl_predict.py')},
                   hashes={name: sha(path/name) for name in tables})
    (path/'completed.json').write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf8')
    print(summary)


if __name__ == '__main__':
    main()
