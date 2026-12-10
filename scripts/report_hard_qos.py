"""Combine archived-policy replays, retaining the denominators of both panels."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / 'analysis_outputs' / 'hard_qos'
SPEEDS = (0, 5, 15, 30)
SCENES = set(range(107500, 107520))
TRAINING_SEEDS = (593, 661, 743, 829, 947)


def load_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, records):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


def write_report(summary, path):
    by_key = {(r['method'], r['speed_mps']): r for r in summary}
    lines = [
        '# 旧策略的逐时隙前传与 QoS 回放',
        '',
        '场景 107500–107519，每条轨迹 200 个连续的 0.5 秒时隙。'
        '学习方法另有五个训练种子。各算法使用相同轨迹，百分比是观测频率。',
        '',
        '实际交付满足每个 UE 的速率需求，且每个 AP 的实际负载满足容量约束，才算一个可行时隙。'
        '整条轨迹须连续 200 步可行。系统速率计入全部时隙，对 JT 交付去重。'
        '前传触发限速指任一 AP 的请求负载超过容量，AP×时隙占比则以全部 AP 为分母。',
        '',
        '| 策略 | 速度 m/s | 轨迹数 | 全员达标步 / 总步 | 可行轨迹 | 前传限速步 % | 超载请求 AP×时隙 % | 空口全员达标步 | 给定动作可分配达标步 | 限速损失 Mbps | 实际交付 Mbps |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|'
    ]
    for (method, speed), r in by_key.items():
        lines.append(f"| {method} | {speed} | {r['trajectories']}/{r['expected_trajectories']} "
                     f"| {r['all_qos_steps']} / {r['steps']} | {r['feasible_trajectories']} "
                     f"| {r['offered_over_step_pct']:.2f} | {r['offered_over_ap_step_pct']:.2f} "
                     f"| {r['air_all_qos_steps']} | {r['fixed_action_floor_feasible_steps']} "
                     f"| {r['lost_mbps']:.2f} | {r['delivered_mbps']:.2f} |")
    lines.extend(['', '给定动作可分配达标要求每个 UE 的空口速率足够，而且把所有用户的保底速率'
                  '分摊到其服务 AP 后，各 AP 的负载均在预算内。这是固定动作、固定空口下可重新分配速率的步数。'
                  '限速损失是在相同动作及信道上逐 UE 比较限速前后的速率。'])
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def plot_full_panel(summary, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    methods = dict(transformer='MAPPO Transformer', track_mlp='Matched MAPPO MLP',
                   original='Paper MAPPO', planner='Causal planner', CB_L5='Fixed CB-L5',
                   NC='Fixed NC', JT_L2='Fixed JT-L2')
    by_key = {(r['method'], r['speed_mps']): r for r in summary}
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.5), sharey=True, layout='constrained')
    for ax, field, title, palette in zip(axes, ('offered_over_step_pct', 'all_qos_pct'),
            ('At least one AP throttles', 'All 30 UEs meet their floors'), ('Blues', 'Greens')):
        values = np.array([[by_key[m, v][field] for v in SPEEDS] for m in methods])
        colors = ax.imshow(values, aspect='auto', vmin=0, vmax=max(values.max(), 1), cmap=palette)
        for i, row in enumerate(values):
            for j, value in enumerate(row):
                ax.text(j, i, f'{value:.3f}'.rstrip('0').rstrip('.') + '%',
                        ha='center', va='center', color='white' if colors.norm(value) > .65 else 'black')
        ax.set(xticks=range(len(SPEEDS)), xticklabels=SPEEDS, xlabel='Speed (m/s)',
               yticks=range(len(methods)), yticklabels=list(methods.values()), title=title)
        ax.tick_params(length=0)
    fig.suptitle('Share of 0.5 s decision slots under the original capacity and QoS settings')
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--partial', action='store_true', help='Allow an incomplete planner panel and label it.')
    args = parser.parse_args()
    groups = defaultdict(list)
    identities = defaultdict(set)
    for row in load_csv(AUDIT / 'learned/scenarios.csv'):
        key = row['method'], int(row['speed'])
        identities[key].add((int(row['training_seed']), int(row['scenario'])))
        groups[key].append(dict(
            n=int(row['steps']), rate=float(row['sum_rate_mbps']), loss=float(row['throttle_loss_mbps']),
            good=int(row['all_qos_actual_ap_steps']), any_clip=int(row['any_offered_over_steps']),
            ap_clip=int(row['offered_over_ap_steps']), air_ok=int(row['all_air_qos_steps']),
            attainable=int(row['air_and_required_ap_fit_steps']), complete=int(row['trajectory_feasible']),
            violations=int(row['actual_over_ap_steps'])))
    for method in ('NC', 'CB_L5', 'JT_L2', 'planner'):
        for speed in SPEEDS:
            for path in sorted((AUDIT / 'baselines' / method / f'v{speed}').glob('[0-9]*.json')):
                r = json.loads(path.read_text())
                if (r['policy'], r['speed'], r['scene']) != (method, speed, int(path.stem)):
                    raise ValueError(f'Scene identity mismatch in {path}')
                identities[method, speed].add((None, r['scene']))
                if r['settled_budget_violations_gt_1e_9_mbps']:
                    raise ValueError(f'Inspect settled AP loads in {path}')
                groups[method, speed].append(dict(
                    n=r['steps'], rate=r['sum_rate_mbps'], loss=r['delivery_loss_mbps'],
                    good=r['all_ue_qos_slots'], any_clip=r['offered_overload_slots'],
                    ap_clip=r['offered_overloaded_ap_slots'], air_ok=r['all_air_above_q_slots'],
                    attainable=r['both_air_and_min_copy_pass_slots'], complete=int(r['all_qos_trajectory']),
                    violations=r['settled_budget_violations_gt_1e_9_mbps']))
    summary = []
    for (method, speed), rows in sorted(groups.items()):
        seeds = TRAINING_SEEDS if method in ('transformer', 'track_mlp', 'original') else (None,)
        panel = {(s, scene) for s in seeds for scene in SCENES}
        observed = identities[method, speed]
        if len(observed) != len(rows) or not observed <= panel:
            raise ValueError(f'Duplicate or unregistered trajectories for {method} at {speed}')
        expected = len(panel)
        if observed != panel and not (args.partial and method == 'planner'):
            raise ValueError(f'Missing trajectories for {method} at {speed}')
        total = lambda key: sum(row[key] for row in rows)
        steps = total('n')
        assert steps == 200 * len(rows)
        rate = mean(r['rate'] for r in rows)
        loss = mean(r['loss'] for r in rows)
        summary.append(dict(method=method, speed_mps=speed, trajectories=len(rows),
            expected_trajectories=expected, steps=steps, all_qos_steps=total('good'),
            all_qos_pct=100*total('good')/steps, feasible_trajectories=total('complete'),
            offered_over_steps=total('any_clip'), offered_over_step_pct=100*total('any_clip')/steps,
            offered_over_ap_step_pct=100*total('ap_clip')/(30*steps), settled_ap_violations=total('violations'),
            air_all_qos_steps=total('air_ok'), fixed_action_floor_feasible_steps=total('attainable'),
            delivered_mbps=rate, uncapped_same_actions_mbps=rate+loss, lost_mbps=loss,
            lost_pct=100*loss/(rate+loss)))
    if len(summary) != 28 and not args.partial:
        raise ValueError('Incomplete method panel')
    target = AUDIT / ('combined-partial.csv' if args.partial else 'combined.csv')
    write_csv(target, summary)
    write_report(summary, target.with_suffix('.md'))
    if not args.partial:
        plot_full_panel(summary, target.with_suffix('.png'))
    print(target)


if __name__ == '__main__':
    main()
