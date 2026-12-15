"""Near-coincident Doppler spectra at multiple serving APs.

Stationary, common-time Gaussian estimates with a sum-norm beam constraint.
No learned policy, physical trial, validation or test result is used. An
optional empirical calculation uses only the final reported gains from each
reserved training-bank diagnostic layout.
"""
import argparse
import csv
from functools import lru_cache
import hashlib
import json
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
from scripts.wcl_nulling import BLOCK, CARRIER, HORIZON, moments, problem
from scripts.wcl_predict import isotropic


GENERIC = np.array([[1., 1., 1.], [2., .65, .12], [.08, .4, 1.9]])
PROPORTIONAL = np.array([[1., 1., 1.], [.65, .65, .65], [.4, .4, .4]])
OFFSETS = np.arange(-1, 2)
NOISE = 3 * .03 / .97
SPREADS = (0., .00005, .0001, .0002, .0005, .001, .002, .005,
           .01, .025, .05, .10, .15, .20, .25)


def gains(beta, k):
    a = np.asarray(beta, float)
    if (a.ndim != 2 or not a.shape[0] or a.shape[1] < 2 or not 0 <= k < a.shape[1]
            or not np.isfinite(a).all() or a.min() <= 0):
        raise ValueError('Expected a positive AP-by-user power matrix and a target index')
    return a


def order(beta, offsets, k):
    """First degree separating the target column from the other columns.

    The power exponent is twice the degree. Return None if the input geometry
    is unresolved after q terms. This includes exact spectral duplicates with
    indistinguishable relative gains. Ranks use an explicit numerical cutoff.
    """
    beta = gains(beta, k)
    t = np.asarray(offsets, float)
    if t.shape != (beta.shape[1],) or not np.isfinite(t).all():
        raise ValueError('Expected one finite offset per user')
    t = t / max(1., np.abs(t).max())
    cols = beta / np.linalg.norm(beta, axis=0)
    ranks = []
    for m in range(len(t)):
        ranks.append(cols * t**m)
        mat = np.concatenate(ranks, axis=0)
        rest = np.delete(mat, k, axis=1)
        if np.linalg.matrix_rank(mat, tol=1.e-11) > np.linalg.matrix_rank(rest, tol=1.e-11):
            return m
    return None


def theta(total, noise, speed, taps):
    """r^T (sum(beta) T + noise I)^-1 r for one or many APs."""
    total = np.asarray(total, float)
    if (not np.isfinite(total).all() or np.any(total <= 0)
            or not np.isfinite(noise) or noise <= 0 or not np.isfinite(speed)
            or speed < 0 or not isinstance(taps, (int, np.integer)) or taps < 1):
        raise ValueError('Nonphysical gain, pilot noise, speed or history length')
    eig, weights = spectral_terms(float(speed), int(taps))
    return np.sum(weights / (total[..., None] * eig + noise), axis=-1)


@lru_cache(maxsize=32)
def spectral_terms(speed, taps):
    idx = np.arange(taps)
    first = isotropic(speed, CARRIER, idx * BLOCK)
    r = isotropic(speed, CARRIER, idx * BLOCK + HORIZON)
    values, vec = np.linalg.eigh(first[np.abs(idx[:, None] - idx)])
    if values.min() < -1.e-10:
        raise ArithmeticError('Invalid signal covariance')
    return np.maximum(values, 0.), (vec.T @ r)**2


def bounds(beta, k, noise, speed=24., taps=64, antennas=4):
    """Equal Doppler bandwidth. Bound the expectation before normalization."""
    beta = gains(beta, k)
    if not isinstance(antennas, (int, np.integer)) or antennas < 1:
        raise ValueError('Expected positive number of antennas per AP')
    weights = theta(beta.sum(axis=1), noise, speed, taps)
    a = beta * np.sqrt(weights)[:, None]
    others = np.delete(a, k, axis=1)
    y = a[:, k]
    # Column scaling preserves the interfering span and protects near/far cases.
    lengths = np.linalg.norm(others, axis=0)
    scaled = others / np.where(lengths == 0, 1., lengths)
    coeff, _, rank, _ = np.linalg.lstsq(scaled, y, rcond=1.e-12)
    gap = float(np.linalg.norm(y - scaled @ coeff)**2)
    cap = float(y @ y)
    ratio = gap / cap if cap else 0.
    if not 0 <= ratio <= 1 + 1.e-10:
        raise ArithmeticError('Impossible residual')
    return dict(other_rank=int(rank), unprojected=antennas * cap,
                lower=(antennas - 1) * gap, upper=antennas * gap,
                retained_lower=ratio * (1 - 1 / antennas), retained_upper=ratio)


def projected(est, k):
    """Power of the best sum-unit-norm beam nulling the other estimated users."""
    if est.ndim != 3 or not 0 <= k < est.shape[-1] or est.shape[-1] < 2:
        raise ValueError('Expected batch of antenna-by-user channels and a target')
    left, sigma, _ = np.linalg.svd(np.delete(est, k, axis=2), full_matrices=False)
    selected = sigma > sigma[:, :1] * 1.e-11
    target = est[..., k]
    coeff = np.einsum('bni,bn->bi', left.conj(), target)
    residual = target - np.einsum('bni,bi->bn', left, coeff * selected)
    signal = np.sum(np.abs(residual)**2, axis=1)
    if (not np.isfinite(signal).all()
            or np.any(signal > np.sum(np.abs(target)**2, axis=1) * (1 + 1.e-10))):
        raise ArithmeticError('Nonfinite or inconsistent projection')
    return signal, selected.sum(axis=1)


def estimate_factor(v, row, noise, taps):
    """Multiply independent unit-variance complex normals by this matrix."""
    d = float(row.sum() + noise)
    _, _, root, target = problem(v, row, noise / d, taps)
    return np.sqrt(d) * np.linalg.solve(root, target)


def synthetic(draws, seed, taps=64, antennas=4):
    if draws < 2 or min(taps, antennas) < 3:
        raise ValueError('Need at least two draws and three independent dimensions')
    rng = np.random.default_rng(seed)
    # Use the same standard Gaussian innovations at every separation and for
    # nested AP sets. Archive moments and uncertainty, never select on a draw.
    shape = (3, draws, antennas, taps)
    white = (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2.)
    rows = []
    for case, beta in (('generic', GENERIC), ('proportional', PROPORTIONAL)):
        for spread in SPREADS:
            speeds = 24. * (1. + spread * OFFSETS)
            estimates, ceiling = [], 0.
            old = np.zeros(draws)
            for sites, row in enumerate(beta, 1):
                transform = estimate_factor(speeds, row, NOISE, taps)
                estimates.append(white[sites - 1] @ transform)
                ceiling += antennas * np.sum(transform[:, 1]**2)
                y, ranks = projected(np.concatenate(estimates, axis=1), 1)
                if np.min(y - old) < -1.e-10:
                    raise ArithmeticError('Additional ideal antennas cannot reduce optimal power')
                old = y
                avg, se = float(y.mean()), float(y.std(ddof=1) / np.sqrt(draws))
                b = beta[:sites]
                deg = order(b, OFFSETS, 1)
                equal = bounds(b, 1, NOISE, 24., taps, antennas)
                if spread == 0 and not equal['lower'] - 6*se - 1.e-12 <= avg <= equal['upper'] + 6*se + 1.e-12:
                    raise ArithmeticError('Inconsistent with equal-speed bounds')
                if sites == 1:
                    exact = moments(speeds, [1., 1., 1.], .03, taps, antennas)[1]['projected']
                    if abs(exact - avg) > 6*se + 1.e-12:
                        raise ArithmeticError('Inconsistent with single-site law')
                rows.append(dict(case=case, sites=sites, spread=spread, predicted_order=2*deg,
                                 draws=draws, rank_min=int(ranks.min()), rank_max=int(ranks.max()),
                                 projected=avg, stderr=se, unprojected=ceiling,
                                 retained=avg / ceiling, retained_stderr=se / ceiling,
                                 same_lower=equal['retained_lower'], same_upper=equal['retained_upper']))
    slopes = []
    for case in ('generic', 'proportional'):
        for sites in [1, 2, 3]:
            a, b = [r for r in rows if r['case'] == case and r['sites'] == sites
                    and r['spread'] in (.00005, .0001)]
            observed = float(np.log2(b['projected'] / a['projected']))
            slopes.append(dict(case=case, sites=sites, expected=a['predicted_order'],
                               observed=observed, first=a['spread'], second=b['spread']))
    return rows, slopes


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def geometry(folder):
    """Diagnostic geometries only. No action, outcome or selected weights."""
    rows, hashes = [], {}
    for layout in range(31501024, 31501152):
        file = folder / f'{layout}.npz'
        hashes[file.name] = sha(file)
        with np.load(file, allow_pickle=False) as z:
            data = z['gain']
        if data.shape != (24, 30, 30) or not np.isfinite(data).all() or data.min() <= 0:
            raise ValueError(f'Invalid diagnostic gains in {file}')
        x = data[-1].astype(float)
        for k in range(30):
            users = [k, (k + 10) % 30, (k + 20) % 30]
            stations = np.argsort(-x[k], kind='stable')[:5]
            a = x[np.ix_(users, stations)].T
            relative = float(a[0, 1:].sum() / a[0, 0])
            for sites in [3, 4, 5]:
                rows.append(dict(layout=layout, user=k, sites=sites, primary_ratio=relative,
                                 **bounds(a[:sites], 0, .2)))
    results = []
    for sites in [3, 4, 5]:
        for group in ['all', 'below_10pct', 'at_least_10pct']:
            selected = [r for r in rows if r['sites'] == sites and (
                group == 'all' or (r['primary_ratio'] >= .1) == (group == 'at_least_10pct'))]
            if not selected:
                continue
            upper = np.array([r['retained_upper'] for r in selected])
            stats = {}
            for q in (.05, .5, .95):
                key = f'p{int(100*q):02d}'
                stats[key+'_lower'] = float(np.quantile(upper * .75, q))
                stats[key+'_upper'] = float(np.quantile(upper, q))
            results.append(dict(sites=sites, group=group, users=len(selected), **stats))
    return rows, results, hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--bank', type=Path)
    parser.add_argument('--draws', type=int, default=16384)
    parser.add_argument('--seed', type=int, default=261217)
    args = parser.parse_args()
    path = args.output
    if path.exists():
        raise ValueError('Refusing to overwrite a previous calculation')
    tables = dict(zip(('gaussian.csv', 'exponents.csv'), synthetic(args.draws, args.seed)))
    hashes = {}
    if args.bank:
        rows, results, hashes = geometry(args.bank)
        tables['geometry.csv'], tables['percentiles.csv'] = rows, results
    path.mkdir(exist_ok=False, parents=True)
    for name, rows in tables.items():
        with (path/name).open('x', newline='', encoding='utf8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    meta = dict(role='Stationary synchronized pilot estimates and unconstrained branch shares',
                draws_per_setting=args.draws, seed=args.seed, antennas=4, center_mps=24, taps=64,
                noise=NOISE, generic=GENERIC.tolist(), proportional=PROPORTIONAL.tolist(),
                block_s=BLOCK, horizon_s=HORIZON, carrier_ghz=CARRIER, affinity=MASK,
                scripts={n: sha(ROOT/'scripts'/n) for n in ('wcl_clusters.py', 'wcl_nulling.py', 'wcl_predict.py')},
                bank=hashes, hashes={name: sha(path/name) for name in tables})
    (path/'completed.json').write_text(json.dumps(meta, indent=2, allow_nan=False), encoding='utf8')
    print(tables['exponents.csv'])


if __name__ == '__main__':
    main()
