"""Plot actual rollout throughput and QoS from the four registered MAPPO fits."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'analysis_outputs/nc_switch/mappo'


def plot():
    plan = json.loads((ROOT/'configs/nc_switch_study.json').read_text())
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), layout='constrained')
    for arch, label, color in [('track_mlp', 'MLP', '#236382'), ('transformer', 'Transformer', '#a84336')]:
        for seed, style in zip(plan['mappo']['seeds'], ['-', '--']):
            with (OUT/f'{arch}_s{seed}'/'curve.csv').open() as f:
                rows = list(csv.DictReader(f))
            x = np.array([int(r['steps']) for r in rows])
            if x[-1] != plan['mappo']['budget']:
                raise ValueError('Incomplete training trajectory')
            gain = np.array([float(r['delivered_mbps']) for r in rows])
            passed = np.array([int(r['passing_steps']) for r in rows]) * 100 / plan['trajectory_steps']
            for ax, y in zip(axes, [gain, passed]):
                mean = np.convolve(y, np.ones(6)/6, 'valid')
                ax.plot(x[5:], mean, color=color, ls=style, label=f'{label}, seed {seed}', lw=1.5)
    for ax in axes:
        ax.set_xlabel('Environment steps')
        ax.grid(axis='y', alpha=.2)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Delivered sum rate (Mbps)')
    axes[1].set_ylabel('Slots meeting every UE floor (%)')
    axes[0].legend(ncol=2, frameon=False, fontsize=8)
    fig.suptitle('Stochastic training rollouts at 15 m/s · six-trajectory moving mean')
    for ext in ('pdf', 'png'):
        fig.savefig(OUT/f'training_curves.{ext}', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    plot()
