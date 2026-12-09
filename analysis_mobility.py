"""Paired analysis of the frozen 100-second deterministic mobility experiment."""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

from evaluate_iicms import canonical_env_config, protocol_id

SPEEDS = (0, 5, 15, 30)
TRAIN = (101, 211, 307, 419, 523)
SCENES = list(range(103000, 103020))
ACTORS = ('mlp', 'transformer', 'old_transformer', 'mlp_matched', 'mlp_current', 'transformer_current')
BASELINES = tuple(f'{policy}_{action}' for policy in ('sc', 'dc')
                  for action in ('nc', 'rssi', *(f'{mode}_l{size}' for mode in ('cb', 'jt')
                                                 for size in range(2, 6)))) + ('dc_greedy',)
METHODS = ACTORS + BASELINES


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_panel(files):
    panel = np.full((len(METHODS), len(SPEEDS), len(TRAIN), len(SCENES)), np.nan)
    shared = {}
    diagnostics = []
    for path in files:
        record = json.loads(path.read_text(encoding='utf-8-sig'))
        if 'evaluation_protocol' not in record:
            continue
        label = record['policy_label']
        cfg = record['config']
        protocol = record['evaluation_protocol']
        speed = cfg['ue_speed']
        require(label in METHODS and speed in SPEEDS, f'{path}: unregistered cell')
        actor = label in ACTORS
        for field, expected in dict(num_agents=30, num_aps=30, antennas_per_ap=4,
                                    radio_model='physical', max_ap_streams=4,
                                    rate_mapping='gap_capped', reward_mode='team_rate',
                                    obs_include_xy=1, obs_frames=4, joint_action_head='flat',
                                    cluster_action_mode='topk', slot_dt=0.5).items():
            require(cfg.get(field) == expected, f'{path}: unexpected {field}')
        source = record['source_sha256']
        require(source and all(re.fullmatch('[0-9a-f]{64}', v) for v in source.values()), f'{path}: invalid source digest')
        env = canonical_env_config(cfg)
        require(env == protocol['environment_config'], f'{path}: config mismatch')
        digests = protocol['initial_state_digests']
        require(len(digests) == len(set(digests)) == len(SCENES) and all(re.fullmatch('[0-9a-f]{64}', x) for x in digests), f'{path}: invalid initial states')
        require(record['evaluation_phase'] == protocol['phase'] == 'test' and record['deterministic']
                and record['evaluation_seeds'] == protocol['seeds'] == SCENES
                and record['horizon'] == protocol['horizon'] == 200 and record['objective_seconds'] == 100
                and protocol_id(cfg, SCENES, 200, 'test', digests) == protocol['test_protocol_id'],
                f'{path}: invalid blind protocol')
        for key, value in [('source', source), (speed, digests),
                           ('environment', {k:v for k,v in env.items() if k not in ('ue_speed','cluster_policy')})]:
            require(shared.setdefault(key, value) == value, f'{path}: paired {key} mismatch')
        require(cfg['cluster_policy'] == ('static' if label.startswith('sc_') else 'dynamic'), f'{path}: cluster policy mismatch')
        selection = record.get('checkpoint_selection')
        if selection:
            start = selection['selection_seed_start']
            require(not set(range(start, start + selection['selection_episodes'])).intersection(SCENES), f'{path}: selection overlap')
        if actor:
            require(record['independent_test'] and selection and cfg['seed'] in TRAIN and
                    record['execution_mode'] == 'deterministic' and record['checkpoint_role'] == 'best',
                    f'{path}: invalid learned checkpoint')
            require(record['actor_backbone'] == ('transformer' if 'transformer' in label else 'mlp')
                    and bool(cfg.get('actor_current_frame')) == label.endswith('current')
                    and ('transformer' not in label or bool(cfg.get('tf_temporal_readout')) == (label != 'old_transformer')),
                    f'{path}: actor label differs from architecture')
            budget = {key:cfg[key] for key in ('num_env_steps','episode_length','critic_hidden_size','critic_backbone',
                                                'validation_episodes','validation_seed_start','validation_horizon')}
            require(budget['critic_backbone'] == 'mlp' and shared.setdefault('budget',budget) == budget,
                    f'{path}: unmatched training budget or critic')
            selection_start = cfg['validation_seed_start']
            require(not set(range(selection_start, selection_start + cfg['validation_episodes'])).intersection(SCENES),
                    f'{path}: training validation overlap')
            require(bool(cfg.get('actor_token_norm')) and not cfg.get('use_recurrent_policy') and not cfg.get('use_naive_recurrent_policy'),
                    f'{path}: unexpected actor normalization or recurrence')
        else:
            mode = 'greedy' if label.endswith('greedy') else f"rssi_{cfg['cluster_policy']}" if label.endswith('rssi') else 'fixed'
            require(record['execution_mode'] == mode, f'{path}: baseline mismatch')
            if mode == 'fixed':
                action = label.split('_', 1)[1].upper()
                require(record['fixed_action'] in (action, action+'_S00'), f'{path}: fixed action mismatch')
        rows = record['scenarios']
        require([r['scenario_seed'] for r in rows] == SCENES and [r['initial_state_digest'] for r in rows] == digests
                and all(r['decision_steps'] == 200 and r['training_seed'] == (cfg['seed'] if actor else None) for r in rows),
                f'{path}: incomplete or mismatched scenario records')
        cell = panel[METHODS.index(label), SPEEDS.index(speed)]
        indices = [TRAIN.index(cfg['seed'])] if actor else list(range(len(TRAIN)))
        require(np.isnan(cell[indices]).all(), f'{path}: duplicate result')
        rates = [r['sum_rate_mbps'] for r in rows]
        require(np.isfinite(rates).all() and np.isclose(np.mean(rates), record['sum_rate_mbps']), f'{path}: inconsistent rates')
        cell[indices] = rates
        diagnostics.append(dict(label=label, speed=speed, run_dir=record.get('run_dir'), training_seed=cfg['seed'] if actor else None,
                                **{k:v for k,v in record.items() if k.startswith(('applied_mode_share','transmitting_mode_share','mode_share','cluster_size_share','fronthaul_', 'csi_age_', 'data_fronthaul', 'uplink_control', 'downlink_control'))}))
    require(np.isfinite(panel).all(), 'Missing registered method, speed, training seed or scene')
    return panel, diagnostics


def interval(value, draws, family=1):
    bounds = np.quantile(draws, [0.025 / family, 1 - 0.025 / family], axis=0)
    return dict(mean=np.asarray(value).tolist(), lower=bounds[0].tolist(), upper=bounds[1].tolist())


def summarize(panel, draws=20000, seed=44109):
    # Independent cluster resampling on each crossed dimension, shared by every contrast.
    rng = np.random.default_rng(seed)
    train = rng.multinomial(len(TRAIN), np.full(len(TRAIN), 1/len(TRAIN)), draws) / len(TRAIN)
    scenes = rng.multinomial(len(SCENES), np.full(len(SCENES), 1/len(SCENES)), draws) / len(SCENES)
    weights = (train[:, :, None] * scenes[:, None, :]).reshape(draws, -1)
    sampled = (weights @ panel.reshape(len(METHODS)*len(SPEEDS), -1).T).reshape(draws,len(METHODS),len(SPEEDS))
    means = panel.mean(axis=(2,3))
    diff = means[1] - means[0]
    sims = sampled[:,1] - sampled[:,0]
    require((sampled[:,0] > 0).all() and (means[0] > 0).all(), 'undefined MLP rate denominator')
    centered = np.array(SPEEDS) - np.mean(SPEEDS)
    slope = centered / (centered @ centered)
    gaps = np.r_[diff[0], means[0,0] - means[len(ACTORS):,0]]
    gap_draws = np.column_stack((sims[:,0], sampled[:,0,0,None] - sampled[:,len(ACTORS):,0]))
    h1 = interval(gaps, gap_draws, len(gaps))
    adjacent = interval(np.diff(diff), np.diff(sims,axis=1), len(SPEEDS)-1)
    failures = []
    for vi, speed in enumerate(SPEEDS):
        for ti,si in zip(*np.where(panel[1,vi] <= panel[0,vi])):
            failures.append(dict(speed=speed, training_seed=TRAIN[ti], scenario_seed=SCENES[si],
                                 difference_mbps=float(panel[1,vi,ti,si]-panel[0,vi,ti,si])))
    h1_failures = []
    adjacent_failures = []
    for ti, train_seed in enumerate(TRAIN):
        for si, scene_seed in enumerate(SCENES):
            pair = dict(training_seed=train_seed, scenario_seed=scene_seed)
            base = panel[len(ACTORS):, 0, ti, si]
            index = int(base.argmax())
            margin = float(panel[0, 0, ti, si] - base[index])
            if margin <= 0:
                h1_failures.append(dict(**pair, baseline=BASELINES[index], mlp_margin_mbps=margin))
            deltas = panel[1,:,ti,si] - panel[0,:,ti,si]
            for step in np.flatnonzero(np.diff(deltas) <= 0):
                adjacent_failures.append(dict(**pair, speeds=SPEEDS[step:step+2],
                                              change_mbps=float(deltas[step+1]-deltas[step])))
    ablations = {}
    for a,b in [('transformer','old_transformer'),('transformer','transformer_current'),
                ('mlp','mlp_current'),('transformer','mlp_matched'),('mlp_matched','mlp'),
                ('transformer_current','mlp_current')]:
        ia, ib = METHODS.index(a), METHODS.index(b)
        ablations[f'{a}-minus-{b}'] = interval(means[ia]-means[ib], sampled[:,ia]-sampled[:,ib])
    return dict(ablation_differences_mbps=ablations, speeds=SPEEDS, methods=METHODS, training_seeds=TRAIN, scenario_seeds=SCENES,
                mlp_nonwinning_baseline_pairs=h1_failures, nonincreasing_adjacent_pairs=adjacent_failures,
                bootstrap_draws=draws, bootstrap_seed=seed, rate_mbps=interval(means,sampled),
                delta_mbps=interval(diff,sims), relative_delta_percent=interval(100*diff/means[0],100*sims/sampled[:,0]),
                slope_mbps_per_mps=interval(diff @ slope,sims @ slope), adjacent_bonferroni95=adjacent,
                h1_contrasts=['transformer-minus-mlp']+['mlp-minus-'+b for b in BASELINES],
                h1_simultaneous_bonferroni95=h1, h1_all_lower_positive=all(x>0 for x in h1['lower']),
                adjacent_all_lower_positive=all(x>0 for x in adjacent['lower']), nonwinning_transformer_pairs=failures)


def plot_training_curves(diagnostics, output):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True)
    for speed, ax in zip(SPEEDS, axes.flat):
        for label in ACTORS:
            curves = []
            steps = None
            for record in diagnostics:
                if record['speed'] != speed or record['label'] != label:
                    continue
                path = Path(record['run_dir'])/'logs'/'curve.csv'
                with path.open(encoding='utf-8-sig', newline='') as file:
                    rows = list(csv.DictReader(file))
                x = [int(row['environment_steps']) for row in rows]
                require(x and (steps is None or steps == x), f'{path}: incompatible training log')
                steps = x
                curves.append([float(row['sum_rate_mbps']) for row in rows])
            ax.plot(steps, np.mean(curves, axis=0), label=label)
        ax.set_title(f'{speed} m/s')
    axes[0,0].legend(fontsize=8)
    fig.supxlabel('Training environment steps')
    fig.supylabel('Rollout sum rate (Mbps)')
    fig.tight_layout()
    fig.savefig(output/'training_curves.pdf')
    plt.close(fig)



def write_findings(report, output):
    def bounds(values, index=None):
        lo, hi = values['lower'], values['upper']
        if index is not None:
            lo, hi = lo[index], hi[index]
        return f'[{lo:.3f}, {hi:.3f}]'

    delta = report['delta_mbps']
    relative = report['relative_delta_percent']
    rates = np.asarray(report['rate_mbps']['mean'])
    best = len(ACTORS) + int(np.argmax(rates[len(ACTORS):, 0]))
    lines = ['# 100 秒配对盲测', '',
             '| 速度（m/s） | MLP（Mbps） | Transformer（Mbps） | Δ（Mbps），95% CI | 相对差（%），95% CI |',
             '|---:|---:|---:|---:|---:|']
    for i, speed in enumerate(SPEEDS):
        lines.append(f"| {speed} | {rates[0,i]:.3f} | {rates[1,i]:.3f} | {delta['mean'][i]:+.3f} {bounds(delta, i)} | "
                     f"{relative['mean'][i]:+.3f} {bounds(relative, i)} |")
    h1 = report['h1_simultaneous_bonferroni95']
    idx = 1 + best - len(ACTORS)
    ranking = '联合区间支持预设排序。' if report['h1_all_lower_positive'] else '联合区间未能支持完整预设排序。'
    lines.extend(['', '## 静止档排序', '', ranking,
                  f"静止档样本均值最高的基线是 {METHODS[best]}（{rates[best,0]:.3f} Mbps）。"
                  f"Transformer − MLP 为 {delta['mean'][0]:+.3f} Mbps，同时区间 {bounds(h1, 0)}。"
                  f"MLP − 该基线为 {h1['mean'][idx]:+.3f} Mbps，同时区间 {bounds(h1, idx)}。",
                  '', '## 速度趋势', ''])
    slope = report['slope_mbps_per_mps']
    trend = ('支持正向整体趋势' if slope['lower'] > 0 else
             '支持负向整体趋势' if slope['upper'] < 0 else '整体趋势的方向不确定')
    lines.append(f"斜率 {slope['mean']:+.4f} Mbps/(m/s)，95% CI {bounds(slope)}，{trend}。")
    adj = report['adjacent_bonferroni95']
    for i, (left,right) in enumerate(zip(SPEEDS[:-1], SPEEDS[1:])):
        lines.append(f"从 {left} 到 {right} m/s，Δ 的变化为 {adj['mean'][i]:+.3f} Mbps，同时区间 {bounds(adj, i)}。")
    lines.append('三个相邻增量均获得支持。' if report['adjacent_all_lower_positive'] else '尚无足够证据支持每一档都递增。')
    lines.extend(['','## 失败场景','',
                  f"Transformer 速率未超过 MLP 的配对有 {len(report['nonwinning_transformer_pairs'])} 个。"
                  f"静止档 MLP 未超过当场最高基线的配对有 {len(report['mlp_nonwinning_baseline_pairs'])} 个。"
                  f"相邻速度增量非正的配对有 {len(report['nonincreasing_adjacent_pairs'])} 个。"
                  "各配对的训练种子、场景种子、速度和差值见 paired_summary.json。",
                  '', '区间按五个训练种子与二十个场景交叉重采样。每个场景贡献一条 100 秒轨迹的均值。'])
    (output/'findings.md').write_text('\n'.join(lines)+'\n', encoding='utf8')


def main():
    import matplotlib.pyplot as plt
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path, help='dedicated blind evaluation result tree')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--training-curves', action='store_true', help='also read local training rollout logs from the recorded run directories')
    args = parser.parse_args()
    panel, diagnostics = load_panel(sorted(args.input.rglob('*.json')))
    report = summarize(panel)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.training_curves:
        plot_training_curves(diagnostics, args.out)
    write_findings(report, args.out)
    (args.out/'paired_summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    (args.out/'diagnostics.json').write_text(json.dumps(diagnostics, indent=2), encoding='utf-8')
    fig, ax = plt.subplots()
    rates = np.asarray(report['rate_mbps']['mean'])
    for name in ACTORS:
        ax.plot(SPEEDS,rates[METHODS.index(name)],marker='o',label=name)
    ax.plot(SPEEDS,rates[len(ACTORS):].max(axis=0),'k--',label='Best baseline at each speed')
    ax.set(xlabel='Speed (m/s)', ylabel='Delivered sum rate (Mbps)', xticks=SPEEDS)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.out/'rate_speed.pdf')
    plt.close(fig)
    fig, ax = plt.subplots()
    d = report['delta_mbps']
    ax.fill_between(SPEEDS,d['lower'],d['upper'],alpha=0.25,label='95% paired interval')
    ax.plot(SPEEDS,d['mean'],marker='o')
    ax.axhline(0,color='gray',linewidth=1)
    ax.set(xlabel='Speed (m/s)', ylabel='Transformer minus MLP (Mbps)', xticks=SPEEDS)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.out/'delta_speed.pdf')
    plt.close(fig)


if __name__ == '__main__':
    main()
