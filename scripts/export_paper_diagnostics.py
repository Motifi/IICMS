#!/usr/bin/env python
"""Export per-scenario paper diagnostics from completed evaluation panels.

The exporter is a reporting tool for finished experiments. It never trains,
never re-runs evaluation and never inspects model weights; it only reads the
``evaluation.json`` files that the completed panels already store.

Discovery
---------
* learned cells: every ``**/evaluation.json`` below ``--panel`` whose parent
  directory is not named ``evaluation`` (so a copied ``evaluation/run1.json``
  or ``evaluation/evaluation.json`` is never counted twice);
* heuristics: optional ``--heuristic-panel`` directories, reading
  ``heuristic_*/run*.json`` only.

Rows
----
One row per (panel file, strategy, training seed, speed, scenario). A strategy
is derived from ``config.paper_actor``, ``config.paper_share_actor``,
``config.paper_peer_baseline`` (or legacy ``peer_baseline``) and
``policy_type``; heuristics carry ``is_heuristic`` and their own label.

Units are kept exactly as stored and are named in the column (``_mbps``,
``_ms``, seconds, fractions). Missing data is written as an empty field.
Action shares are computed per scene from ``joint_action_counts`` divided by
the observed UE decisions, and the observed total is verified against
``decision_steps * num_agents``.

Aggregation
-----------
``summary.csv`` averages per strategy and speed. Learned rows average over
training seeds and scenes; fixed/greedy rows count every scenario exactly once
(duplicate files for the same scenario are deduplicated with a warning).

The tool warns (stderr and ``manifest.json``) about imbalanced strategy/speed
groups and about unexpected duplicate scenario keys or duplicate cell files.

Usage
-----
    python scripts/export_paper_diagnostics.py --panel PANEL --output OUT \\
        [--heuristic-panel FORMAL_PANEL ...] [--strict]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

JOINT_ACTIONS = ('JT_L2', 'JT_L3', 'JT_L4', 'JT_L5', 'CB_L2', 'CB_L3', 'CB_L4', 'CB_L5', 'NC')
MODES = {'JT': ('JT_L2', 'JT_L3', 'JT_L4', 'JT_L5'),
         'CB': ('CB_L2', 'CB_L3', 'CB_L4', 'CB_L5')}
CLUSTER_SIZES = (2, 3, 4, 5)
HEURISTIC_TYPES = ('fixed_action', 'rssi_threshold', 'causal_coordinate_greedy')

COLUMN_UNITS = {
    'sum_rate_mbps': 'Mbps (delivered system sum rate, time-averaged over the scene)',
    'decision_steps': 'decision steps (200 for 100 s at 0.5 s)',
    'num_agents': 'UEs',
    'decision_total_expected': 'UE decisions (decision_steps x num_agents)',
    'decision_total_observed': 'UE decisions (sum of joint_action_counts)',
    'share_JT_L2..share_NC': 'fraction of UE decisions',
    'share_JT/share_CB/share_NC': 'fraction of UE decisions',
    'cb_share_L2..cb_share_L5': 'fraction of CB decisions',
    'jt_share_L2..jt_share_L5': 'fraction of JT decisions',
    'fronthaul_mbps': 'Mbps (data fronthaul payload of the scene)',
    'fronthaul_service_utilization': 'fraction 0-1 of fronthaul service capacity',
    'downlink_control_mbps/uplink_control_mbps/coordination_mbps/telemetry_mbps/downlink_csi_mbps/uplink_csi_mbps': 'Mbps',
    'dl_extra_overhead_mbps': 'Mbps (total downlink control, including CSI)',
    'ul_extra_overhead_mbps': 'Mbps (total uplink control, including CSI)',
    'csi_age_p95_ms': 'ms (95th percentile CSI age)',
    'decision_seconds': 's (policy decision wall time of the scene)',
    'decision_ms_per_step': 'ms per decision step (1000 x decision_seconds / decision_steps)',
}


def read_json(path: Path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def as_number(value):
    if isinstance(value, bool) or value is None:
        return ''
    if isinstance(value, (int, float)):
        return value
    return ''


def find_learned_files(panel: Path, warnings: list) -> list[Path]:
    files: list[Path] = []
    seen: dict[Path, Path] = {}
    for path in sorted(panel.rglob('evaluation.json')):
        if path.parent.name == 'evaluation':
            # canonical cell JSON only; do not re-read copied evaluation/run*.json
            continue
        resolved = path.resolve()
        if resolved in seen:
            warnings.append(f'duplicate evaluation file ignored: {resolved} (first seen as {seen[resolved]})')
            continue
        seen[resolved] = resolved
        files.append(resolved)
    return files


def find_heuristic_files(panels: list[Path], warnings: list) -> list[Path]:
    files: list[Path] = []
    seen: set[Path] = set()
    for panel in panels:
        if not panel.exists():
            warnings.append(f'heuristic panel does not exist: {panel}')
            continue
        for path in sorted(panel.rglob('run*.json')):
            if not path.parent.name.startswith('heuristic_'):
                continue
            resolved = path.resolve()
            if resolved in seen:
                warnings.append(f'duplicate heuristic file ignored: {resolved}')
                continue
            seen.add(resolved)
            files.append(resolved)
    return files


def policy_type_of(evaluation: dict, is_heuristic: bool) -> str:
    policy_type = evaluation.get('policy_type')
    if isinstance(policy_type, str) and policy_type:
        return policy_type
    return 'heuristic' if is_heuristic else 'learned'


def is_heuristic_file(evaluation: dict, path: Path) -> bool:
    policy_type = str(evaluation.get('policy_type') or '')
    if policy_type in HEURISTIC_TYPES or policy_type.startswith('heuristic'):
        return True
    if policy_type == 'learned':
        return False
    if 'heuristic' in path.parts:
        return True
    if evaluation.get('fixed_action') is not None or evaluation.get('baseline_policy') is not None:
        return True
    return False


def strategy_of(evaluation: dict, path: Path, is_heuristic: bool) -> str:
    config = evaluation.get('config') or {}
    label = str(evaluation.get('policy_label') or '')
    if is_heuristic:
        detail = evaluation.get('fixed_action') or label or evaluation.get('experiment_name') or path.stem
        return f'heuristic:{policy_type_of(evaluation, True)}:{detail}'
    actor = str(config.get('paper_actor') or label or '')
    share = config.get('paper_share_actor', config.get('paper_share', ''))
    peer = config.get('paper_peer_baseline', config.get('peer_baseline', ''))
    return f'learned:{actor}:share={share}:peer={peer}'


def speed_of(evaluation: dict, path: Path):
    config = evaluation.get('config') or {}
    value = config.get('ue_speed')
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value
    for part in path.parts:
        match = re.fullmatch(r'v(\d+(?:\.\d+)?)', part)
        if match:
            return float(match.group(1))
    return ''


def training_seed_of(evaluation: dict):
    config = evaluation.get('config') or {}
    value = config.get('seed')
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, str) and value.isdigit():
        return int(value)
    return ''


def conditional_shares(counts: dict, prefix: str, mode_total: float, names: tuple):
    if not mode_total:
        return {size: '' for size in CLUSTER_SIZES}
    return {size: counts.get(f'{prefix}_L{size}', 0) / mode_total for size in CLUSTER_SIZES}


def selected_strategy_fields(evaluation: dict):
    config = evaluation.get('config') or {}
    return {
        'paper_actor': config.get('paper_actor', ''),
        'paper_share_actor': config.get('paper_share_actor', config.get('paper_share', '')),
        'paper_peer_baseline': config.get('paper_peer_baseline', config.get('peer_baseline', '')),
    }


def build_rows(path: Path, panel: Path, warnings: list) -> list[dict]:
    try:
        evaluation = read_json(path)
    except (OSError, json.JSONDecodeError) as error:
        warnings.append(f'unreadable evaluation file skipped: {path} ({error})')
        return []
    if not isinstance(evaluation, dict) or not isinstance(evaluation.get('scenarios'), list):
        warnings.append(f'not an evaluation snapshot, skipped: {path}')
        return []
    heuristic = is_heuristic_file(evaluation, path)
    strategy = strategy_of(evaluation, path, heuristic)
    policy_type = policy_type_of(evaluation, heuristic)
    policy_label = evaluation.get('policy_label', '')
    config = evaluation.get('config') or {}
    speed = speed_of(evaluation, path)
    seed = training_seed_of(evaluation)
    num_agents = config.get('num_agents')
    joint_names = tuple(config.get('joint_action_names') or JOINT_ACTIONS)
    if len(joint_names) != 9:
        joint_names = JOINT_ACTIONS
    rows = []
    for position, scene in enumerate(evaluation['scenarios']):
        if not isinstance(scene, dict):
            warnings.append(f'scene {position} of {path} is not an object, skipped')
            continue
        steps = as_number(scene.get('decision_steps'))
        counts_raw = scene.get('joint_action_counts') or {}
        counts = {name: int(counts_raw.get(name, 0) or 0) for name in joint_names}
        observed = sum(counts.values()) if counts_raw else ''
        expected = ''
        ok = ''
        if steps != '' and isinstance(num_agents, int) and not isinstance(num_agents, bool):
            expected = int(steps) * int(num_agents)
            if observed != '':
                ok = observed == expected
        total = observed or 0
        share = {name: (counts[name] / total if total else '') for name in joint_names}
        mode_totals = {mode: sum(counts[name] for name in names) for mode, names in MODES.items()}
        cb_l = conditional_shares(counts, 'CB', mode_totals['CB'], CLUSTER_SIZES)
        jt_l = conditional_shares(counts, 'JT', mode_totals['JT'], CLUSTER_SIZES)
        decision_seconds = as_number(scene.get('decision_seconds'))
        decision_ms = (1000.0 * decision_seconds / float(steps)
                       if decision_seconds != '' and steps not in ('', 0) else '')
        rows.append({
            'panel': str(panel),
            'source_file': str(path),
            'strategy': strategy,
            'is_heuristic': bool(heuristic),
            'policy_type': policy_type,
            'policy_label': policy_label,
            **selected_strategy_fields(evaluation),
            'training_seed': seed,
            'speed': speed,
            'scenario_seed': as_number(scene.get('scenario_seed')),
            'decision_steps': steps,
            'num_agents': num_agents if isinstance(num_agents, int) else '',
            'sum_rate_mbps': as_number(scene.get('sum_rate_mbps')),
            'decision_total_expected': expected,
            'decision_total_observed': observed,
            'decision_total_ok': ok,
            **{f'share_{name}': share[name] for name in joint_names},
            'share_JT': (sum(counts[name] for name in MODES['JT']) / total if total else ''),
            'share_CB': (sum(counts[name] for name in MODES['CB']) / total if total else ''),
            'share_NC': (counts.get('NC', 0) / total if total else ''),
            **{f'cb_share_L{size}': cb_l[size] for size in CLUSTER_SIZES},
            **{f'jt_share_L{size}': jt_l[size] for size in CLUSTER_SIZES},
            'fronthaul_mbps': as_number(scene.get('data_fronthaul_mbps')),
            'fronthaul_service_utilization': as_number(
                scene.get('fronthaul_service_utilization')),
            'downlink_control_mbps': as_number(scene.get('downlink_control_mbps')),
            'uplink_control_mbps': as_number(scene.get('uplink_control_mbps')),
            'coordination_mbps': as_number(scene.get('coordination_mbps')),
            'telemetry_mbps': as_number(scene.get('telemetry_mbps')),
            'downlink_csi_mbps': as_number(scene.get('downlink_csi_mbps')),
            'uplink_csi_mbps': as_number(scene.get('uplink_csi_mbps')),
            'dl_extra_overhead_mbps': as_number(scene.get('downlink_control_mbps')),
            'ul_extra_overhead_mbps': as_number(scene.get('uplink_control_mbps')),
            'csi_age_p95_ms': as_number(scene.get('csi_age_p95_ms')),
            'decision_seconds': decision_seconds,
            'decision_ms_per_step': decision_ms,
        })
        if steps == '' or observed == '':
            warnings.append(f'missing action counts or steps in {path} scene {position}')
    return rows


def dedupe_rows(rows: list[dict], warnings: list) -> list[dict]:
    unique = []
    seen: dict[tuple, str] = {}
    cell_sources = defaultdict(set)
    for row in rows:
        key = (row['strategy'], bool(row['is_heuristic']), row['training_seed'],
               row['speed'], row['scenario_seed'])
        if row['is_heuristic']:
            key = (row['strategy'], True, '', row['speed'], row['scenario_seed'])
        cell_sources[(row['strategy'], bool(row['is_heuristic']), row['training_seed'], row['speed'])].add(
            row['source_file'])
        if key in seen:
            warnings.append('duplicate scenario entry dropped: ' + ' | '.join(
                f'{name}={value}' for name, value in zip(
                    ('strategy', 'is_heuristic', 'training_seed', 'speed', 'scenario_seed'), key))
                + f' | kept {seen[key]} | dropped {row["source_file"]}')
            continue
        seen[key] = row['source_file']
        unique.append(row)
    for (strategy, heuristic, seed, speed), sources in sorted(cell_sources.items()):
        if len(sources) > 1:
            warnings.append(f'multiple evaluation files for one cell: strategy={strategy} '
                            f'heuristic={heuristic} seed={seed} speed={speed} files={sorted(sources)}')
    return unique


def imbalance_warnings(rows: list[dict], warnings: list) -> None:
    scene_sets = defaultdict(set)
    for row in rows:
        if row['speed'] == '':
            continue
        scene_sets[(row['strategy'], row['is_heuristic'], row['speed'], row['training_seed'])].add(
            row['scenario_seed'])
    per_strategy_speed = defaultdict(dict)
    for (strategy, heuristic, speed, seed), scenes in scene_sets.items():
        per_strategy_speed[(strategy, heuristic, speed)][seed] = scenes
    for (strategy, heuristic, speed), by_seed in sorted(per_strategy_speed.items(), key=lambda item: str(item[0])):
        sets = list(by_seed.values())
        if any(scenes != sets[0] for scenes in sets[1:]):
            warnings.append(f'imbalanced scenes across training seeds: strategy={strategy} '
                            f'is_heuristic={heuristic} speed={speed} '
                            f'seeds={sorted(by_seed)} counts={[len(scenes) for scenes in sets]}')
    strategies = defaultdict(dict)
    for (strategy, heuristic, speed), by_seed in per_strategy_speed.items():
        reference = next(iter(by_seed.values()))
        strategies[(strategy, heuristic)][str(speed)] = len(reference)
    for (strategy, heuristic), by_speed in sorted(strategies.items(), key=lambda item: str(item[0])):
        if len(set(by_speed.values())) > 1:
            warnings.append(f'imbalanced scenes across speeds: strategy={strategy} '
                            f'is_heuristic={heuristic} counts={by_speed}')


def numeric(values):
    return [value for value in values if isinstance(value, (int, float)) and not isinstance(value, bool)]


def mean(values):
    numbers = numeric(values)
    if not numbers:
        return ''
    return float(sum(numbers) / len(numbers))


def pooled_cluster_shares(group, mode):
    valid = [r for r in group if isinstance(r['decision_total_observed'], (int,float))
             and r['decision_total_observed'] > 0]
    totals = {size:sum(r['decision_total_observed'] * r[f'share_{mode}_L{size}'] for r in valid)
              for size in CLUSTER_SIZES}
    mode_total = sum(totals.values())
    return {f'mean_{mode.lower()}_share_L{size}': (n/mode_total if mode_total else '')
            for size,n in totals.items()}


def summarize(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[(row['strategy'], bool(row['is_heuristic']), row['speed'])].append(row)
    summary = []
    for (strategy, heuristic, speed), group in sorted(groups.items(), key=lambda item: str(item[0])):
        first = group[0]
        seeds = sorted({row['training_seed'] for row in group if row['training_seed'] != ''})
        if heuristic:
            scenes = {(row['scenario_seed'],) for row in group}
        else:
            scenes = {(row['training_seed'], row['scenario_seed']) for row in group}
        summary.append({
            'strategy': strategy,
            'is_heuristic': heuristic,
            'policy_type': first['policy_type'],
            'paper_actor': first['paper_actor'],
            'paper_share_actor': first['paper_share_actor'],
            'paper_peer_baseline': first['paper_peer_baseline'],
            'speed': speed,
            'training_seeds': len(seeds) if not heuristic else 0,
            'scenes': len(scenes),
            'mean_mbps': mean([row['sum_rate_mbps'] for row in group]),
            'mean_share_JT': mean([row['share_JT'] for row in group]),
            'mean_share_CB': mean([row['share_CB'] for row in group]),
            'mean_share_NC': mean([row['share_NC'] for row in group]),
            **pooled_cluster_shares(group,'CB'),
            **pooled_cluster_shares(group,'JT'),
            'mean_fronthaul_mbps': mean([row['fronthaul_mbps'] for row in group]),
            'mean_fronthaul_service_utilization': mean(
                [row['fronthaul_service_utilization'] for row in group]),
            'mean_dl_extra_overhead_mbps': mean([row['dl_extra_overhead_mbps'] for row in group]),
            'mean_ul_extra_overhead_mbps': mean([row['ul_extra_overhead_mbps'] for row in group]),
            'mean_csi_age_p95_ms': mean([row['csi_age_p95_ms'] for row in group]),
            'mean_decision_ms_per_step': mean([row['decision_ms_per_step'] for row in group]),
        })
    return summary


SCENARIO_COLUMNS = [
    'panel', 'source_file', 'strategy', 'is_heuristic', 'policy_type', 'policy_label',
    'paper_actor', 'paper_share_actor', 'paper_peer_baseline', 'training_seed', 'speed',
    'scenario_seed', 'decision_steps', 'num_agents', 'sum_rate_mbps',
    'decision_total_expected', 'decision_total_observed', 'decision_total_ok',
    'share_JT_L2', 'share_JT_L3', 'share_JT_L4', 'share_JT_L5',
    'share_CB_L2', 'share_CB_L3', 'share_CB_L4', 'share_CB_L5', 'share_NC',
    'share_JT', 'share_CB', 'cb_share_L2', 'cb_share_L3', 'cb_share_L4', 'cb_share_L5',
    'jt_share_L2', 'jt_share_L3', 'jt_share_L4', 'jt_share_L5',
    'fronthaul_mbps', 'fronthaul_service_utilization',
    'downlink_control_mbps', 'uplink_control_mbps', 'coordination_mbps', 'telemetry_mbps',
    'downlink_csi_mbps', 'uplink_csi_mbps', 'dl_extra_overhead_mbps', 'ul_extra_overhead_mbps',
    'csi_age_p95_ms', 'decision_seconds', 'decision_ms_per_step',
]

SUMMARY_COLUMNS = [
    'strategy', 'is_heuristic', 'policy_type', 'paper_actor', 'paper_share_actor',
    'paper_peer_baseline', 'speed', 'training_seeds', 'scenes', 'mean_mbps',
    'mean_share_JT', 'mean_share_CB', 'mean_share_NC',
    'mean_cb_share_L2', 'mean_cb_share_L3', 'mean_cb_share_L4', 'mean_cb_share_L5',
    'mean_jt_share_L2', 'mean_jt_share_L3', 'mean_jt_share_L4', 'mean_jt_share_L5',
    'mean_fronthaul_mbps', 'mean_fronthaul_service_utilization',
    'mean_dl_extra_overhead_mbps', 'mean_ul_extra_overhead_mbps',
    'mean_csi_age_p95_ms', 'mean_decision_ms_per_step',
]


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf8') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def run_export(panel, output, heuristic_panels=(), strict=False) -> int:
    panel = Path(panel).resolve()
    output = Path(output).resolve()
    heuristic_panels = [Path(path).resolve() for path in heuristic_panels]
    if not panel.is_dir():
        raise SystemExit(f'[export] panel directory does not exist: {panel}')

    warnings: list[str] = []
    learned_files = find_learned_files(panel, warnings)
    heuristic_files: list[Path] = []
    rows: list[dict] = []
    for path in learned_files:
        rows.extend(build_rows(path, panel, warnings))
    for heuristic_panel in heuristic_panels:
        for path in find_heuristic_files([heuristic_panel], warnings):
            heuristic_files.append(path)
            rows.extend(build_rows(path, heuristic_panel, warnings))
    rows = dedupe_rows(rows, warnings)
    imbalance_warnings(rows, warnings)
    mismatched = [row for row in rows
                  if row['decision_total_ok'] is False]
    if mismatched:
        warnings.append(f'{len(mismatched)} scene(s) have decision totals that disagree with '
                        'decision_steps x num_agents')
    summary = summarize(rows)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'scenarios.csv', rows, SCENARIO_COLUMNS)
    write_csv(output / 'summary.csv', summary, SUMMARY_COLUMNS)
    manifest = {
        'tool': 'scripts/export_paper_diagnostics.py',
        'panel': str(panel),
        'heuristic_panels': [str(path) for path in heuristic_panels],
        'learned_files': [str(path) for path in learned_files],
        'heuristic_files': [str(path) for path in heuristic_files],
        'scenario_rows': len(rows),
        'summary_rows': len(summary),
        'strategies': sorted({row['strategy'] for row in rows}),
        'warnings': warnings,
        'strict': bool(strict),
        'dedupe': {'learned_key': '(strategy, is_heuristic, training_seed, speed, scenario_seed)',
                   'heuristic_key': '(strategy, is_heuristic, speed, scenario_seed)',
                   'policy': 'first occurrence kept; every duplicate is reported in warnings'},
        'column_units': COLUMN_UNITS,
        'notes': [
            'Learned rows are the canonical evaluation.json cells only; evaluation/run*.json copies are ignored.',
            'Heuristic rows come from optional heuristic_*/run*.json files and are averaged with one count per scene.',
            'Missing values are exported as empty fields, never as zero.',
            'Action shares use observed UE decisions (sum of joint_action_counts) and the observed total is '
            'verified against decision_steps x num_agents.',
        ],
    }
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n',
                                          encoding='utf8')
    for warning in warnings:
        print(f'[export] WARNING: {warning}', file=sys.stderr)
    print(f'[export] panel={panel}')
    print(f'[export] learned_files={len(learned_files)} heuristic_files={len(heuristic_files)} '
          f'scenario_rows={len(rows)} summary_rows={len(summary)} warnings={len(warnings)}')
    if strict and warnings:
        return 1
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='Export per-scenario paper diagnostics from finished panels.')
    parser.add_argument('--panel', required=True, help='panel directory with canonical evaluation.json cells')
    parser.add_argument('--output', required=True, help='output directory for scenarios.csv/summary.csv/manifest.json')
    parser.add_argument('--heuristic-panel', action='append', default=[],
                        help='optional formal panel with heuristic_*/run*.json baselines (repeatable)')
    parser.add_argument('--strict', action='store_true', help='return non-zero when warnings are reported')
    arguments = parser.parse_args(argv)
    return run_export(arguments.panel, arguments.output, arguments.heuristic_panel, arguments.strict)


if __name__ == '__main__':
    raise SystemExit(main())
