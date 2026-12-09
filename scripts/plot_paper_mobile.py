"""Plot an evaluated panel using its saved per-scenario measurements and learning curves."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np


def plot(panel, baseline_label='Reference MAPPO', treatment_label='History MAPPO'):
    data = json.loads((panel / 'summary.json').read_text())
    speed = data['speeds']
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), layout='constrained')
    for key, label in [('baseline_mbps', baseline_label), ('mobility_mbps', treatment_label)]:
        axes[0].plot(speed, data[key], 'o-', label=label)
    axes[0].legend()
    axes[0].set_ylabel('Delivered sum rate (Mbps)')
    gain = np.array(data['gain_mbps'])
    axes[1].plot(speed, gain, 'o-', color='C2')
    if 'gain_ci95' in data:
        lo, hi = np.array(data['gain_ci95']).T
        axes[1].vlines(speed, lo, hi, color='C2')
    axes[1].axhline(0, color='.5', lw=.7)
    axes[1].set_ylabel('Paired gain (Mbps)')
    for ax in axes:
        ax.set_xlabel('UE speed (m/s)')
        ax.set_xticks(speed)
    fig.suptitle('Engineering check' if data['stage'] == 'smoke' else 'Development panel')
    fig.savefig(panel / 'sum_rate_gain.png', dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout='constrained')
    for ax, v in zip(axes.flat, speed):
        for cell in sorted((panel / f'v{v}').glob('*/evaluation.json')):
            result = json.loads(cell.read_text())
            curve = Path(result['run_dir']) / 'logs' / 'curve.csv'
            with curve.open(encoding='utf-8-sig') as stream:
                rows = list(csv.DictReader(stream))
            ax.plot([int(r['environment_steps']) for r in rows],
                    [float(r['sum_rate_mbps']) for r in rows],
                    label=f"{baseline_label if result['config']['paper_actor'] == 'original' else treatment_label}, seed {result['config']['seed']}",
                    marker='.' if len(rows) < 3 else None)
        ax.set(title=f'{v} m/s', xlabel='Training environment steps', ylabel='Rollout sum rate (Mbps)')
        ax.legend(fontsize=7)
    fig.savefig(panel / 'training_curves.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('panel', type=Path)
    parser.add_argument('--baseline-label', default='Reference MAPPO')
    parser.add_argument('--treatment-label', default='History MAPPO')
    args = parser.parse_args()
    plot(args.panel, args.baseline_label, args.treatment_label)
