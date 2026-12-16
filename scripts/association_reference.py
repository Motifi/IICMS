"""Reconstruct CAPA association counts in AlAlwani et al., Fig. 2(b).

This standalone test uses the static channel statistics of Demir et al.,
generateSetup.m. It does not simulate pilots, precoding, mobility or throughput.
"""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = 'capa-fig2b-static-v1'
N_UE, N_AP, CAPACITY = 20, 50, 5
SIDE, HEIGHT, SHADOW_SD, DECORR = 1000., 10., 4., 9.
OFFSET_DB, SLOPE = -30.5, 36.7
THETAS = (.80, .85, .90, .95, .97, .99)
ENDPOINTS = {.80: 3.9, .99: 12.5}


def distances(x, y):
    """Horizontal distances on the square torus."""
    delta = np.abs(x[:, None, :] - y[None, :, :])
    return np.linalg.norm(np.minimum(delta, SIDE - delta), axis=-1)


def large_scale_gain(users, sites, normal):
    """Linear channel gains. A common noise normalization cancels in CAPA."""
    distance = np.hypot(distances(users, sites), HEIGHT)
    # Shadowing is independent across APs and correlated across nearby users.
    cov = SHADOW_SD**2 * np.exp2(-distances(users, users) / DECORR)
    shadow_db = np.linalg.cholesky(cov) @ normal
    return 10. ** ((OFFSET_DB - SLOPE * np.log10(distance) + shadow_db) / 10.)


def sample_layout(rng):
    sites = rng.uniform(0, SIDE, (N_AP, 2))
    users = rng.uniform(0, SIDE, (N_UE, 2))
    return large_scale_gain(users, sites, rng.standard_normal((N_UE, N_AP)))


def measure(gain, matrix, theta):
    """Measure all rows, including any left uncovered by Algorithm 1."""
    if matrix.shape != gain.shape or matrix.dtype != np.bool_:
        raise ValueError('Expected a boolean UE-by-AP matrix')
    if np.any(matrix.sum(axis=0) > CAPACITY):
        raise ValueError('AP capacity exceeded')
    counts = matrix.sum(axis=1)
    alpha = (matrix * gain).sum(axis=1) / gain.sum(axis=1)
    return counts.mean(), alpha.mean(), (alpha >= theta).mean(), (counts == 0).sum()


def aggregate(rows, theta):
    # Each independent layout contributes one mean, not 20 independent users.
    ap, coverage, met, empty = np.asarray(rows).T
    mean = float(ap.mean())
    width = NormalDist().inv_cdf(.975) * ap.std(ddof=1) / np.sqrt(len(ap))
    result = dict(theta=theta, mean_aps_per_ue=mean, ci95=[mean - width, mean + width],
                  mean_coverage_ratio=coverage.mean(), target_met_fraction=met.mean(),
                  unserved_ue_rows=int(empty.sum()))
    if theta in ENDPOINTS:
        result.update(paper_approx=ENDPOINTS[theta], difference=mean - ENDPOINTS[theta])
    return result


def simulate(selector, layouts, seed):
    if layouts < 2:
        raise ValueError('At least two independent layouts are needed for the interval')
    rng = np.random.default_rng(seed)
    samples = {theta: [] for theta in THETAS}
    for _ in range(layouts):
        gain = sample_layout(rng)
        gain.setflags(write=False)
        for theta in THETAS:
            matrix = selector(gain, CAPACITY, theta)
            samples[theta].append(measure(gain, matrix, theta))
    return dict(protocol=PROTOCOL, seed=seed, layouts=layouts, ue_rows_per_theta=layouts * N_UE,
                results=[aggregate(samples[t], t) for t in THETAS])


def main():
    from utils.association import capa

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--layouts', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=640223)
    args = parser.parse_args()
    config = dict(protocol=PROTOCOL, seed=args.seed, layouts=args.layouts, numpy=np.__version__,
                  rng='numpy.random.default_rng (PCG64)', paired_thresholds=THETAS,
                  source='https://doi.org/10.1109/LWC.2025.3647585',
                  model='https://github.com/emilbjornson/cell-free-book/blob/main/code/generateSetup.m',
                  metric='Algorithm 1 and Fig. 2(b), APs per UE, no empty-row repairs',
                  ci95='Pointwise normal approximation using independent layout means',
                  users=N_UE, aps=N_AP, capacity=CAPACITY, wrap_side_m=SIDE, height_m=HEIGHT,
                  shadow_sd_db=SHADOW_SD, shadow_half_correlation_m=DECORR,
                  offset_db=OFFSET_DB, loss_db_per_decade=SLOPE)
    sources = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
               for name in ('scripts/association_reference.py', 'utils/association.py')}
    summary = simulate(capa, args.layouts, args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, value in [('config', config), ('source_sha256', sources), ('summary', summary)]:
        with (args.output / f'{name}.json').open('x', encoding='utf-8') as f:
            json.dump(value, f, indent=2, allow_nan=False)
            f.write('\n')
    print(f'{PROTOCOL} seed={args.seed} layouts={args.layouts} rows per threshold={args.layouts*N_UE}')
    print('theta  APs/UE     95% CI       mean alpha   met   empty   delta vs paper')
    for row in summary['results']:
        lo, hi = row['ci95']
        delta = f"{row['difference']:+.3f}" if 'difference' in row else ''
        print(f"{row['theta']:.2f}   {row['mean_aps_per_ue']:6.3f}  [{lo:6.3f},{hi:6.3f}]  "
              f"{row['mean_coverage_ratio']:8.3f}  {row['target_met_fraction']:6.1%} "
              f"{row['unserved_ue_rows']:6d}   {delta}")


if __name__ == '__main__':
    main()
