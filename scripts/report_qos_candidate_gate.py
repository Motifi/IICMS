"""Audit development trajectories and summarize the pre-PPO comparison by paired scene."""
from argparse import ArgumentParser
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.collect_qos_candidates import CONFIG, OUT, SPLITS, STEPS


def audit_collection():
    summary = {}
    xi = json.loads(CONFIG.read_text())['environment']['paper_xi']
    for split, (first, count) in SPLITS.items():
        totals = dict(sampled_slots=0, base_fail=0, single_repairable=0, pair_repairable=0,
                      union_repairable=0, base_safe_single_damage_possible=0, max_identity_error=0.,
                      base_fronthaul_limited_slots=0, base_air_failure_slots=0,
                      base_projection_only_failure_slots=0)
        total_throttled_mbps = 0.
        overloaded_ap_steps = 0
        total_ap_steps = 0
        for sid in range(first, first + count):
            with np.load(OUT / split / f's{sid}.npz', allow_pickle=False) as data:
                np.testing.assert_array_equal(data['step'], STEPS)
                if int(data['scenario']) != sid:
                    raise ValueError(f'Unexpected scenario at {split}/{sid}')
                failed = data['base_fail']
                req = data['req_mbps']
                np.testing.assert_array_equal(failed, (data['base_rates_mbps'] < req).any(axis=1))
                anchor = data['action_names'].tolist().index('CB_L5')
                air = data['single_air_mbps'][:, anchor]
                air_fails = (air < req).any(axis=1)
                if (air_fails & ~failed).any():
                    raise ValueError('Projection produced a rate exceeding the air limit')
                congested = data['single_ap_offered_mbps'][:, anchor] > data['cap_mbps'] / xi + 1e-8
                totals['base_fronthaul_limited_slots'] += int(congested.any(axis=1).sum())
                totals['base_air_failure_slots'] += int(air_fails.sum())
                totals['base_projection_only_failure_slots'] += int((failed & ~air_fails).sum())
                total_throttled_mbps += float((air - data['base_rates_mbps']).sum())
                overloaded_ap_steps += int(congested.sum())
                total_ap_steps += congested.size
                can_repair = {}
                for menu in ('single', 'pair'):
                    rates = data[f'{menu}_rates_mbps']
                    ratio = (rates / req).min(axis=-1)
                    exact = data[f'{menu}_ap_weakest_ratio']
                    np.testing.assert_allclose(exact, ratio, atol=1e-12, rtol=1e-12)
                    can_pass = (rates >= req).all(axis=-1)
                    np.testing.assert_array_equal(data[f'{menu}_feasible'], can_pass)
                    can_repair[menu] = failed & can_pass.any(axis=-1)
                    totals[f'{menu}_repairable'] += int(can_repair[menu].sum())
                    totals['max_identity_error'] = max(totals['max_identity_error'], float(abs(exact-ratio).max()))
                    if menu == 'single':
                        totals['base_safe_single_damage_possible'] += int((~failed & ~can_pass.all(axis=-1)).sum())
                totals['sampled_slots'] += len(failed)
                totals['base_fail'] += int(failed.sum())
                totals['union_repairable'] += int((can_repair['single'] | can_repair['pair']).sum())
        totals['base_mean_throttled_mbps'] = total_throttled_mbps / totals['sampled_slots']
        totals['base_offered_ap_overload_fraction'] = overloaded_ap_steps / total_ap_steps
        summary[split] = totals
    (OUT / 'collection_audit.json').write_text(json.dumps(summary, indent=2, allow_nan=False))


def save_source_manifest():
    paths = {CONFIG, ROOT / 'configs/qos_focus_protocol.json', ROOT / 'scripts/qos_candidate_radio.py'}
    paths.update((ROOT / 'scripts').glob('*qos*.py'))
    paths.update(ROOT / path for path in ('envs/env_iicms_mobile.py', 'envs/paper_downlink.py',
                 'envs/physical_downlink.py', 'envs/paper_torch.py', 'envs/env_wrappers.py',
                 'scripts/probe_paper_causal_channel_search.py', 'config.py', 'train_main.py',
                 'runner/shared/env_runner.py', 'runner/shared/base_runner.py', 'utils/shared_buffer.py',
                 'algorithms/algorithm/r_actor_critic.py', 'algorithms/algorithm/r_mappo.py',
                 'algorithms/algorithm/rMAPPOPolicy.py'))
    paths.update((ROOT / 'algorithms/utils').glob('*.py'))
    hashes = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}
    (OUT / 'source_sha256.json').write_text(json.dumps(hashes, indent=2))


def summarize_method(group):
    arrays = []
    traces = []
    for sid in range(SPLITS['dev'][0], sum(SPLITS['dev'])):
        with np.load(group / f's{sid}.npz', allow_pickle=False) as file:
            values = file['metrics']
            if values.shape != (200, 5) or not np.isfinite(values).all():
                raise ValueError(f'Invalid trajectory in {group}, scene {sid}')
            if np.any(values[:, 4] > 1e-8):
                raise ValueError(f'AP budget violation in {group}, scene {sid}')
            arrays.append(values)
            traces.append(str(file['trace']))
    measurements = np.stack(arrays)
    passing = measurements[:, :, 1] >= 0
    return (measurements[:, :, 0].mean(axis=1), passing.mean(axis=1),
            passing.all(axis=1), traces)


def paired_interval(delta, draws):
    low, high = np.quantile(delta[draws].mean(axis=1), [.025, .975])
    return [float(delta.mean()), float(low), float(high)]


def speed_contrasts(csv_path, draws):
    with csv_path.open(newline='', encoding='utf8') as stream:
        data = {(int(r['scenario']), int(r['speed']), r['method']): float(r['sum_mbps'])
                for r in csv.DictReader(stream) if int(r['aps']) == 30}
    first, n = SPLITS['dev']
    speeds = np.array([0, 5, 15, 30])
    def matrix(method):
        return np.array([[data[scene, v, method] for v in speeds]
                         for scene in range(first, first+n)])
    control = matrix('current_mlp')
    delta = matrix('history_transformer') - control
    result = []
    for i, speed in enumerate(speeds):
        reference = control[:, i]
        gain = delta[:, i]
        ratios = 100 * gain[draws].mean(1) / reference[draws].mean(1)
        result.append(dict(speed=int(speed), delta_mbps=paired_interval(gain, draws),
                           relative_pct=[float(100 * gain.mean()/reference.mean()),
                                         *np.quantile(ratios, [.025, .975]).tolist()]))
    centered = speeds-speeds.mean()
    slope = delta @ centered / (centered @ centered)
    adjacent = np.diff(delta, axis=1)
    intervals = {}
    for i in range(len(speeds)-1):
        changes = adjacent[:, i]
        limits = np.quantile(changes[draws].mean(1), [.025/3, 1-.025/3])
        intervals[f'{speeds[i]}_to_{speeds[i+1]}'] = dict(
            delta_mbps=paired_interval(changes, draws), bonferroni_95_family_ci=limits.tolist())
    return dict(scope='development transfer of fixed predictors; uncertainty conditional on frozen models',
                reference='current_mlp',method='history_transformer',scenes=n,
                paired_scene_draws=len(draws),per_speed=result,adjacent=intervals,
                linear_slope_mbps_per_mps=paired_interval(slope,draws))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--sweep-dir', type=Path, default=OUT / 'transfer_sweeps',
                        help='Directory containing the frozen AP/speed transfer trajectories.')
    args = parser.parse_args()
    audit_collection()
    rng = np.random.default_rng(516214)
    n = SPLITS['dev'][1]
    draws = rng.integers(n, size=(10000, n))
    rows = []
    panels = OUT / 'closed_loop/dev'
    for folder in sorted(panels.glob('ap*')):
        ap_count = int(folder.name[2:])
        reference_rate, reference_slots, reference_full, traces = summarize_method(folder/'current_mlp')
        for group in sorted(p for p in folder.iterdir() if p.is_dir()):
            if len(list(group.glob('s*.npz'))) != n:
                continue
            rate, slots, full, method_traces = summarize_method(group)
            if method_traces != traces:
                raise ValueError(f'Unpaired physical traces in {group}')
            common = full & reference_full
            rows.append(dict(
                aps=ap_count, method=group.name, n=n, mean_mbps=float(rate.mean()),
                passing_steps=round(200*slots.sum()), passing_scenes=int(full.sum()),
                paired_mbps=paired_interval(rate-reference_rate,draws),
                paired_passing_step_fraction=paired_interval(slots-reference_slots,draws),
                paired_passing_trajectory_fraction=paired_interval(
                    full.astype(float)-reference_full,draws),
                jointly_passing_scenes=int(common.sum()),
                joint_passing_delta_mbps=float((rate-reference_rate)[common].mean()) if common.any() else None))
    required={'threshold','current_mlp','history_mlp','history_transformer','greedy','greedy_pair','CB_L5'}
    for ap in (10,20,30,40,50):
        if not required <= {r['method'] for r in rows if r['aps']==ap}:
            raise RuntimeError(f'Incomplete AP sweep at {ap} APs')
    with (OUT/'closed_paired.json').open('w',encoding='utf8') as stream:
        json.dump(dict(reference='current_mlp',interval='mean, pointwise paired-scene 2.5% and 97.5% bootstrap quantiles',
                       draws=len(draws),results=rows),stream,indent=2,allow_nan=False)
    with (OUT/'predictive_metrics.csv').open(newline='') as stream:
        offline={r['method']:r for r in csv.DictReader(stream)
                 if r['split']=='dev' and r['gate']=='validation_fpr'}
    for method in ('current_mlp','history_transformer'):
        closed=next(r for r in rows if r['aps']==30 and r['method']==method)
        print(method, 'open-loop rescues', offline[method]['rescued'], 'complete feasible scenes',
              closed['passing_scenes'], 'mean delivered Mbps', round(closed['mean_mbps'],2))
    sweep = args.sweep_dir / 'trajectories.csv'
    if sweep.is_file():
        (sweep.parent / 'speed_contrasts.json').write_text(
            json.dumps(speed_contrasts(sweep, draws), indent=2, allow_nan=False))
    save_source_manifest()


if __name__=='__main__':
    main()
