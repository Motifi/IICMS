import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    'export_paper_diagnostics', ROOT / 'scripts' / 'export_paper_diagnostics.py')
exporter = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(exporter)

ACTIONS = list(exporter.JOINT_ACTIONS)
DEV_SEEDS = list(range(90500, 90502))
ONE_STEP_PANEL = ROOT / 'analysis_outputs' / 'paper_mobile' / 'one_step_dev_9600_45c83a00c8d9'


def counts_from(**counts):
    values = {name: 0 for name in ACTIONS}
    values.update(counts)
    return values


def make_scenarios(seed_start, rate, steps=200, agents=2, counts=None, digest_prefix='a'):
    counts = counts or counts_from(CB_L5=steps * agents)
    scenes = []
    for index, seed in enumerate(range(seed_start, seed_start + 2)):
        scenes.append({
            'scenario_seed': seed,
            'initial_state_digest': f'{digest_prefix}{seed:0>63d}',
            'decision_steps': steps,
            'sum_rate_mbps': rate + index,
            'joint_action_counts': dict(counts),
            'decision_seconds': 0.25,
            'data_fronthaul_mbps': 900.0,
            'fronthaul_service_utilization': 0.5,
            'downlink_control_mbps': 2.0,
            'uplink_control_mbps': 1.0,
            'coordination_mbps': 0.5,
            'telemetry_mbps': 0.4,
            'downlink_csi_mbps': 0.3,
            'uplink_csi_mbps': 0.2,
            'csi_age_p95_ms': 7.5,
        })
    return scenes


def make_cell(actor='track_mlp', share=0, peer=1, seed=137, speed=0, policy_type='learned',
              label='track_mlp', counts=None, rate=1000.0, scenarios=None):
    return {
        'policy_type': policy_type,
        'policy_label': label,
        'config': {
            'paper_actor': actor, 'paper_share_actor': share, 'paper_peer_baseline': peer,
            'seed': seed, 'ue_speed': speed, 'num_env_steps': 9600, 'num_agents': 2,
            'joint_action_names': list(ACTIONS),
        },
        'scenarios': scenarios if scenarios is not None else make_scenarios(90500, rate, counts=counts),
    }


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf8')


def read_csv(path: Path):
    with path.open(encoding='utf8', newline='') as stream:
        import csv
        return list(csv.DictReader(stream))


class ExportSampleTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.panel = self.base / 'panel'
        self.heuristics = self.base / 'formal'
        self.output = self.base / 'out'

    def build_balanced_panel(self):
        panel = self.panel
        write_json(panel / 'v0' / 'track_mlp_s137' / 'evaluation.json',
                   make_cell(seed=137, rate=1000.0,
                             counts=counts_from(JT_L2=40, CB_L5=240, NC=120)))
        write_json(panel / 'v0' / 'track_mlp_s251' / 'evaluation.json',
                   make_cell(seed=251, rate=1100.0,
                             counts=counts_from(JT_L2=40, CB_L5=240, NC=120)))
        write_json(panel / 'v5' / 'transformer_s137' / 'evaluation.json',
                   make_cell(actor='transformer', share=1, seed=137, speed=5, label='transformer',
                             rate=1200.0, counts=counts_from(CB_L5=400)))
        # copied evaluation snapshots must never be counted as extra cells
        write_json(panel / 'v0' / 'track_mlp_s137' / 'evaluation' / 'evaluation.json',
                   make_cell(seed=137))
        write_json(panel / 'v0' / 'track_mlp_s137' / 'evaluation' / 'run1.json',
                   make_cell(seed=137))

    def test_discovers_canonical_cells_only(self):
        self.build_balanced_panel()
        code = exporter.run_export(self.panel, self.output)
        self.assertEqual(code, 0)
        rows = read_csv(self.output / 'scenarios.csv')
        self.assertEqual(len(rows), 6)  # 3 cells x 2 scenes; copies ignored
        manifest = json.loads((self.output / 'manifest.json').read_text(encoding='utf8'))
        self.assertEqual(len(manifest['learned_files']), 3)

    def test_action_shares_and_decision_totals(self):
        self.build_balanced_panel()
        exporter.run_export(self.panel, self.output)
        rows = read_csv(self.output / 'scenarios.csv')
        row = next(item for item in rows if item['strategy'].startswith('learned:track_mlp')
                   and item['scenario_seed'] == '90500')
        self.assertEqual(row['decision_total_expected'], '400')
        self.assertEqual(row['decision_total_observed'], '400')
        self.assertEqual(row['decision_total_ok'], 'True')
        self.assertAlmostEqual(float(row['share_JT']), 0.1, places=9)
        self.assertAlmostEqual(float(row['share_CB']), 0.6, places=9)
        self.assertAlmostEqual(float(row['share_NC']), 0.3, places=9)
        self.assertAlmostEqual(float(row['share_JT_L2']) + float(row['share_JT_L3'])
                               + float(row['share_JT_L4']) + float(row['share_JT_L5']), 0.1, places=9)
        self.assertAlmostEqual(float(row['cb_share_L5']), 1.0, places=9)
        self.assertAlmostEqual(float(row['cb_share_L2']), 0.0, places=9)
        self.assertAlmostEqual(float(row['jt_share_L2']), 1.0, places=9)
        total = sum(float(row[f'share_{name}']) for name in ACTIONS)
        self.assertAlmostEqual(total, 1.0, places=9)

    def test_units_missing_fields_and_decision_latency(self):
        self.build_balanced_panel()
        write_json(self.panel / 'v5' / 'transformer_s251' / 'evaluation.json',
                   {'policy_type': 'learned', 'policy_label': 'transformer',
                    'config': {'paper_actor': 'transformer', 'paper_share_actor': 1,
                               'seed': 251, 'ue_speed': 5, 'num_env_steps': 9600, 'num_agents': 2,
                               'joint_action_names': list(ACTIONS)},
                    'data_fronthaul_mbps': 12345,
                    'scenarios': [{'scenario_seed': 90500, 'initial_state_digest': 'b' * 64,
                                   'decision_steps': 200, 'sum_rate_mbps': 999.5,
                                   'decision_seconds': 0.25,
                                   'joint_action_counts': counts_from(NC=400)}]})
        exporter.run_export(self.panel, self.output)
        rows = read_csv(self.output / 'scenarios.csv')
        row = next(item for item in rows if item['strategy'].startswith('learned:track_mlp'))
        self.assertEqual(row['fronthaul_mbps'], '900.0')
        self.assertEqual(row['fronthaul_service_utilization'], '0.5')
        self.assertAlmostEqual(float(row['dl_extra_overhead_mbps']), 2.0, places=9)
        self.assertAlmostEqual(float(row['ul_extra_overhead_mbps']), 1.0, places=9)
        self.assertEqual(row['csi_age_p95_ms'], '7.5')
        self.assertAlmostEqual(float(row['decision_ms_per_step']), 1.25, places=9)
        missing = next(item for item in rows if item['scenario_seed'] == '90500'
                       and item['training_seed'] == '251'
                       and 'transformer' in item['strategy'])
        for column in ('fronthaul_mbps', 'csi_age_p95_ms', 'uplink_control_mbps',
                       'coordination_mbps', 'telemetry_mbps'):
            self.assertEqual(missing[column], '')
        self.assertAlmostEqual(float(missing['decision_ms_per_step']), 1.25, places=9)

    def test_decision_total_mismatch_is_reported(self):
        write_json(self.panel / 'v0' / 'track_mlp_s137' / 'evaluation.json',
                   make_cell(seed=137, counts=counts_from(NC=399)))
        code = exporter.run_export(self.panel, self.output)
        self.assertEqual(code, 0)
        rows = read_csv(self.output / 'scenarios.csv')
        self.assertTrue(all(row['decision_total_ok'] == 'False' for row in rows))
        manifest = json.loads((self.output / 'manifest.json').read_text(encoding='utf8'))
        self.assertTrue(any('decision totals' in warning for warning in manifest['warnings']))

    def test_duplicate_and_imbalance_warnings_and_strict(self):
        self.build_balanced_panel()
        extra = self.base / 'second_panel'
        write_json(extra / 'v0' / 'track_mlp_s137' / 'evaluation.json',
                   make_cell(seed=137, counts=counts_from(CB_L5=400)))
        write_json(self.panel / 'v5' / 'track_mlp_s137' / 'evaluation.json',
                   make_cell(seed=137, speed=5, counts=counts_from(CB_L5=400)))
        write_json(self.panel / 'v5' / 'track_mlp_s251' / 'evaluation.json',
                   make_cell(seed=251, speed=5, counts=counts_from(CB_L5=400),
                             scenarios=make_scenarios(90500, 1000.0)[:1]))
        code = exporter.run_export(self.panel, self.output, strict=True)
        self.assertEqual(code, 1)
        manifest = json.loads((self.output / 'manifest.json').read_text(encoding='utf8'))
        joined = ' | '.join(manifest['warnings'])
        self.assertIn('imbalanced scenes across training seeds', joined)
        exporter.run_export(extra, self.base / 'out2', strict=False)
        rows = read_csv(self.base / 'out2' / 'scenarios.csv')
        self.assertEqual(len(rows), 2)

    def test_duplicate_scenario_across_files_is_counted_once(self):
        cell = make_cell(seed=137, counts=counts_from(CB_L5=400))
        write_json(self.panel / 'v0' / 'track_mlp_s137' / 'evaluation.json', cell)
        write_json(self.base / 'second' / 'v0' / 'track_mlp_s137' / 'evaluation.json', cell)
        # duplicate key requires both files in the same export: use the heuristic path
        write_json(self.heuristics / 'heuristic_greedy' / 'run1.json',
                   {'policy_type': 'causal_coordinate_greedy', 'policy_label': 'greedy',
                    'config': {'ue_speed': 0, 'num_agents': 2, 'joint_action_names': list(ACTIONS)},
                    'scenarios': make_scenarios(90500, 1000.0)})
        write_json(self.heuristics / 'heuristic_greedy' / 'run2.json',
                   {'policy_type': 'causal_coordinate_greedy', 'policy_label': 'greedy',
                    'config': {'ue_speed': 0, 'num_agents': 2, 'joint_action_names': list(ACTIONS)},
                    'scenarios': make_scenarios(90500, 1000.0)})
        code = exporter.run_export(self.panel, self.output, [self.heuristics])
        self.assertEqual(code, 0)
        rows = read_csv(self.output / 'scenarios.csv')
        heuristic_rows = [row for row in rows if row['is_heuristic'] == 'True']
        self.assertEqual(len(heuristic_rows), 2)  # duplicate run2 dropped
        manifest = json.loads((self.output / 'manifest.json').read_text(encoding='utf8'))
        self.assertTrue(any('duplicate scenario entry dropped' in warning
                            for warning in manifest['warnings']))

    def test_summary_learned_over_seeds_and_heuristic_once(self):
        self.build_balanced_panel()
        write_json(self.heuristics / 'heuristic_greedy' / 'run1.json',
                   {'policy_type': 'causal_coordinate_greedy', 'policy_label': 'greedy',
                    'config': {'ue_speed': 0, 'num_agents': 2, 'joint_action_names': list(ACTIONS)},
                    'scenarios': make_scenarios(90500, 800.0)})
        write_json(self.heuristics / 'heuristic_greedy' / 'run2.json',
                   {'policy_type': 'causal_coordinate_greedy', 'policy_label': 'greedy',
                    'config': {'ue_speed': 0, 'num_agents': 2, 'joint_action_names': list(ACTIONS)},
                    'scenarios': make_scenarios(90500, 800.0)})
        exporter.run_export(self.panel, self.output, [self.heuristics])
        summary = read_csv(self.output / 'summary.csv')
        learned = next(row for row in summary
                       if row['strategy'].startswith('learned:track_mlp') and row['speed'] == '0')
        self.assertEqual(learned['training_seeds'], '2')
        self.assertEqual(learned['scenes'], '4')
        self.assertAlmostEqual(float(learned['mean_mbps']), (1000.0 + 1001.0 + 1100.0 + 1101.0) / 4,
                               places=9)
        heuristic = next(row for row in summary if row['is_heuristic'] == 'True')
        self.assertEqual(heuristic['scenes'], '2')
        self.assertAlmostEqual(float(heuristic['mean_mbps']), 800.5, places=9)

    def test_cli_writes_outputs(self):
        self.build_balanced_panel()
        code = exporter.main(['--panel', str(self.panel), '--output', str(self.output),
                              '--heuristic-panel', str(self.heuristics)])
        self.assertEqual(code, 0)
        for name in ('scenarios.csv', 'summary.csv', 'manifest.json'):
            self.assertTrue((self.output / name).exists())
        manifest = json.loads((self.output / 'manifest.json').read_text(encoding='utf8'))
        self.assertIn('sum_rate_mbps', manifest['column_units'])


@unittest.skipUnless(ONE_STEP_PANEL.exists(), 'completed one_step_dev_9600 panel is not available')
class OneStepDevSmokeTests(unittest.TestCase):
    def test_completed_development_panel_exports(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / 'export'
            code = exporter.run_export(ONE_STEP_PANEL, output)
            self.assertEqual(code, 0)
            rows = read_csv(output / 'scenarios.csv')
            self.assertEqual(len(rows), 16 * 8)
            manifest = json.loads((output / 'manifest.json').read_text(encoding='utf8'))
            self.assertEqual(len(manifest['learned_files']), 16)
            self.assertEqual(manifest['warnings'], [])
            self.assertTrue(all(row['decision_total_ok'] == 'True' for row in rows))
            for row in rows:
                total = sum(float(row[f'share_{name}']) for name in ACTIONS)
                self.assertAlmostEqual(total, 1.0, places=9)
            summary = read_csv(output / 'summary.csv')
            self.assertEqual(len(summary), 8)  # 2 strategies x 4 speeds


if __name__ == '__main__':
    unittest.main()
