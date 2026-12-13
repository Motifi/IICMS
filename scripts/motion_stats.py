"""Paired deterministic speed sweeps with crossed training and layout replicates.

One CSV row per method, training seed, layout and speed. Use seed 0 once for
each deterministic control. Shares and switch rates are fractions, throughput
and discard are in Mbps. Compute all speed changes with shared bootstrap draws.
"""
import argparse
import csv
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np


CONTROLS = ('greedy', 'corrected-greedy', 'rssi-dc')
METRICS = ('mbps', 'jt', 'cb', 'nc', 'switch', 'discard')
FIELDS = ('method', 'seed', 'layout', 'speed', *METRICS)
DISPLAY = {
    'st': 'ST-MAPPO', 'mlp': 'Matched MLP', 'attention': 'Spatial TF',
    'dense': 'Spatial MLP', 'paper_gain': 'Adapted MAPPO',
    'greedy': 'Greedy', 'corrected-greedy': 'Corrected greedy',
    'rssi-dc': 'RSSI-DC', 'gru': 'GRU-MAPPO',
}


def panel(path, methods, speeds, seeds, layouts, controls=CONTROLS):
    """Validate a complete crossed design. Return method -> speed x seed x layout x metric."""
    for name, labels in [('methods', methods), ('speeds', speeds),
                         ('seeds', seeds), ('layouts', layouts)]:
        if not labels or len(labels) != len(set(labels)):
            raise ValueError(f'{name} must be nonempty and unique')
    if (not np.isfinite(speeds).all() or min(speeds) < 0 or sorted(speeds) != list(speeds)
            or min(seeds) < 1 or min(layouts) < 0):
        raise ValueError('Use ascending nonnegative speeds, positive seeds and nonnegative layouts')
    keys = {}
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames or []
        if not set(FIELDS) <= set(header) or len(set(header)) != len(header):
            raise ValueError(f'Expected unique columns including {FIELDS}')
        for row in reader:
            if None in row or row.get('execution', 'deterministic') != 'deterministic':
                raise ValueError(f'Invalid row or execution mode at line {reader.line_num}')
            key = row['method'], float(row['speed']), int(row['seed']), int(row['layout'])
            if key in keys:
                raise ValueError(f'Duplicate evaluation {key}')
            values = np.array([float(row[k]) for k in METRICS])
            if (not np.isfinite(values).all() or np.any(values < 0) or np.any(values[1:5] > 1)
                    or abs(values[1:4].sum() - 1) > 1e-5):
                raise ValueError(f'Invalid throughput, share, switch or discard at {key}')
            keys[key] = values
    result = {}
    for name in methods:
        rows = [0] if name in controls else seeds
        try:
            result[name] = np.array([[[keys.pop((name, v, s, l)) for l in layouts]
                                      for s in rows] for v in speeds])
        except KeyError as e:
            raise ValueError(f'Missing evaluation {e}') from e
    if keys:
        raise ValueError(f'Unexpected evaluation {next(iter(keys))}')
    return result


def bootstrap(rates, repetitions, seed):
    """Resample the two axes independently, retaining speed and method pairing."""
    if repetitions < 1 or seed < 0:
        raise ValueError('Expected positive repetitions and nonnegative bootstrap seed')
    n = max(x.shape[1] for x in rates.values())
    m = next(iter(rates.values())).shape[2]
    rng = np.random.default_rng(seed)
    rows = rng.multinomial(n, np.full(n, 1. / n), repetitions)
    cols = rng.multinomial(m, np.full(m, 1. / m), repetitions)
    draws = {}
    for method, x in rates.items():
        if x.shape[1] == 1:  # A fixed reference has no training-seed variability.
            draws[method] = np.einsum('bl,vl->vb', cols, x[:, 0]) / m
        else:
            draws[method] = np.einsum('bs,vsl,bl->vb', rows, x, cols) / (n*m)
    return draws


def _wins(by_layout):
    count = int(np.count_nonzero(by_layout > 0))
    return dict(layout_wins=count, n_layouts=len(by_layout), win_rate=count/len(by_layout))


def _interval(x):
    return np.percentile(x, [2.5, 97.5], axis=-1)


def statistics(data, speeds, primary, repetitions=50000, seed=261214):
    """Marginal 95% percentile intervals conditional on the common teacher bank."""
    if primary not in data or len(data) < 2:
        raise ValueError('Include the primary and at least one comparator')
    rates = {k: x[..., 0] for k, x in data.items()}
    draws = bootstrap(rates, repetitions, seed)
    means = {k: x.mean((1, 2)) for k, x in data.items()}
    summaries, gains, changes = [], [], []
    for k, x in means.items():
        lower, upper = _interval(draws[k])
        for i, v in enumerate(speeds):
            summaries.append(dict(method=k, speed=v, **dict(zip(METRICS, x[i])),
                                  lo95_mbps=lower[i], hi95_mbps=upper[i]))
    pairs = [(primary, name) for name in data if name != primary]
    for left in ('mlp', 'attention', 'paper_gain', 'greedy'):
        for right in ('greedy', 'rssi-dc'):
            if left in data and right in data and left != right and (left, right) not in pairs:
                pairs.append((left, right))
    for left, right in pairs:
        # Broadcasting a one-row reference does not add draws to the bootstrap.
        by_layout = (rates[left] - rates[right]).mean(1)
        point = by_layout.mean(1)
        diff = draws[left] - draws[right]
        lo, hi = _interval(diff)
        for i, v in enumerate(speeds):
            ref = means[right][i, 0]
            pct = 100 * point[i] / ref if ref > 0 else None
            # No silent deletion of replicates with undefined relative gains.
            pct_lo, pct_hi = (None, None)
            if np.all(draws[right][i] > 0):
                pct_lo, pct_hi = _interval(100 * diff[i] / draws[right][i])
            gains.append(dict(left=left, right=right, speed=v, gain_mbps=point[i],
                              lo95_mbps=lo[i], hi95_mbps=hi[i], gain_pct=pct,
                              lo95_pct=pct_lo, hi95_pct=pct_hi, **_wins(by_layout[i])))
        for i, j in combinations(range(len(speeds)), 2):
            ci = _interval(diff[j] - diff[i])
            changes.append(dict(left=left, right=right, speed_low=speeds[i], speed_high=speeds[j],
                                delta_gain_mbps=point[j] - point[i], lo95_mbps=ci[0],
                                hi95_mbps=ci[1], **_wins(by_layout[j] - by_layout[i])))
    return summaries, gains, changes


def figures(root, methods, speeds, primary, label, summaries, gains):
    """Two-column width vector plots. Keep frozen 0 m/s separate from moving UEs."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    palette = ('#00599c', '#ca4c12', '#007c68', '#873b92', '#96670b', '#273444',
               '#bd3060', '#617992', '#16879e', '#68871b')
    lines = ('-', '--', '-.', ':')
    markers = 'os^DvP<X>h'
    style = {k: dict(color=palette[i % len(palette)], marker=markers[i % len(markers)],
                     ls=lines[(i + i//len(palette)) % len(lines)], lw=1.6 if k == primary else 1.1,
                     ms=4.4 if k == primary else 3.8, markeredgecolor='white', markeredgewidth=.42,
                     zorder=5 if k == primary else 3) for i, k in enumerate(methods)}
    v = np.asarray(speeds)
    sep = int(v[0] == 0 and len(v) > 1)
    name = DISPLAY.get(primary, primary)
    row = {(r['method'], r['speed']): r for r in summaries}
    pair = {(r['right'], r['speed']): r for r in gains if r['left'] == primary}
    plots = [
        ('rates', 'Delivered system sum rate', [('mbps', 'Sum rate (Mbps)')]),
        ('gains', f'{name} minus each reference', [('gain_mbps', 'Gain (Mbps)'),
                                                   ('gain_pct', 'Relative gain (%)')]),
        ('modes', 'Requested mode shares', [('nc', 'NC (%)'), ('cb', 'CB (%)'), ('jt', 'JT (%)')]),
    ]
    with plt.rc_context({'font.size': 8, 'pdf.fonttype': 42, 'font.family': 'DejaVu Sans',
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.spines.left': False, 'axes.edgecolor': '#9aa9b4',
                         'text.color': '#192d40', 'axes.labelcolor': '#192d40',
                         'xtick.color': '#30465a', 'ytick.color': '#30465a'}):
        for filename, title, metrics in plots:
            keys = [k for k in methods if filename != 'gains' or k != primary]
            rows = (len(keys) + 3) // 4
            height = 2.64 + .19 * rows
            fig, axes = plt.subplots(1, len(metrics), figsize=(7.1, height), squeeze=False)
            fig.subplots_adjust(left=.082, right=.978, top=1-.4/height,
                                bottom=(.47+.19*rows)/height, wspace=.37)
            fig.text(.018, 1-.17/height, title, fontsize=9, weight='bold')
            fig.text(.98, 1-.17/height, f'{label}  |  deterministic', ha='right', fontsize=8)
            for ax, (field, axis) in zip(axes[0], metrics):
                ax.grid(axis='y', lw=.5, color='#dce4eb')
                ax.set_axisbelow(True)
                ax.yaxis.set_major_locator(MaxNLocator(5))
                ax.tick_params(length=0, pad=3)
                ax.set_xlabel('UE speed (m/s)')
                ax.set_ylabel(axis)
                if len(v) <= 9:
                    ax.set_xticks(v)
                if filename == 'gains':
                    ax.axhline(0, color='#687784', lw=.8)
                if sep:
                    ax.axvspan(-.05*v[-1], .5*v[1], color='#f0f3f6', lw=0, zorder=-1)
                    ax.set_xlim(-.05*v[-1], 1.05*v[-1])
                for k in keys:
                    src = pair if filename == 'gains' else row
                    y = np.array([src[k, speed][field] for speed in speeds], dtype=float)
                    if filename == 'modes':
                        y *= 100
                    if sep:
                        ax.plot(v[:1], y[:1], **style[k])
                    ax.plot(v[sep:], y[sep:], label=DISPLAY.get(k, k), **style[k])
            handles, labels = axes[0, 0].get_legend_handles_labels()
            fig.legend(handles, labels, ncols=min(4, len(keys)), loc='lower center',
                       frameon=False, columnspacing=1.2, handlelength=2.2, handletextpad=.55)
            fig.savefig(root/f'{filename}.pdf', metadata={'Title': f'{title} | {label} | deterministic'})
            plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--csv', type=Path, required=True)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--label', default='Development')
    p.add_argument('--primary', default='st')
    p.add_argument('--methods', nargs='+', required=True)
    p.add_argument('--controls', nargs='*', default=CONTROLS)
    p.add_argument('--speeds', type=float, nargs='+', required=True)
    p.add_argument('--seeds', type=int, nargs='+', required=True)
    p.add_argument('--layouts', type=int, nargs='+', required=True)
    p.add_argument('--repetitions', type=int, default=50000)
    p.add_argument('--bootstrap-seed', type=int, default=261214)
    args = p.parse_args(argv)
    digest = hashlib.sha256(args.csv.read_bytes()).hexdigest()
    data = panel(args.csv, args.methods, args.speeds, args.seeds, args.layouts, args.controls)
    if digest != hashlib.sha256(args.csv.read_bytes()).hexdigest():
        raise ValueError('Input CSV changed during analysis')
    summaries, gains, changes = statistics(data, args.speeds, args.primary,
                                           args.repetitions, args.bootstrap_seed)
    args.root.mkdir(parents=True, exist_ok=False)
    cfg = dict(protocol='peer-motion-crossed-v1', execution='deterministic', **vars(args),
               input_sha256=digest, ci='marginal 95% percentile, paired across methods and speeds',
               relative='100 * difference of means / reference mean, blank if undefined',
               change='higher minus lower speed, Mbps', layout_wins='strict, after seed averaging')
    (args.root/'config.json').write_text(json.dumps(cfg, indent=2, default=str), encoding='utf8')
    source = {'scripts/motion_stats.py': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (args.root/'source_sha256.json').write_text(json.dumps(source, indent=2), encoding='utf8')
    for filename, records in [('summary', summaries), ('paired_gains', gains), ('gain_changes', changes)]:
        fields = records[0].keys() if records else ('left', 'right', 'speed_low', 'speed_high',
            'delta_gain_mbps', 'lo95_mbps', 'hi95_mbps', 'layout_wins', 'n_layouts', 'win_rate')
        with (args.root/f'{filename}.csv').open('w', encoding='utf8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
    figures(args.root, args.methods, args.speeds, args.primary, args.label, summaries, gains)


if __name__ == '__main__':
    main()
