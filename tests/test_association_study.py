from pathlib import Path
import tempfile
import unittest
import numpy as np

from scripts.association_report import check_trace, paired
from scripts.association_sensitivity import late_requests, matched_table
from scripts.association_study import PLAN, affinity, build, experiment


class TestAssociationStudy(unittest.TestCase):
    def test_peer_deadline_depends_on_other_ues_and_slowest_upload(self):
        x = np.eye(30, dtype=bool)[None, :, :]
        x[0, :4, 5] = True
        caps = np.full(30, 100.e6)
        # At 100 Mbps a receiver can exchange with up to three peers per block.
        mask = late_requests(x, caps, 4, PLAN['radio'])
        np.testing.assert_array_equal(mask[0], np.arange(30) < 4)
        x[0, 3, 5] = False
        self.assertFalse(late_requests(x, caps, 4, PLAN['radio']).any())
        # One slow uploader delays the shared bundle for every partner at AP 5.
        caps[0] = 50.e6
        np.testing.assert_array_equal(late_requests(x, caps, 4, PLAN['radio'])[0], np.arange(30) < 3)

    def test_fixed_bits_and_matched_random_streams(self):
        reference = None
        for p in PLAN['sensitivity']['profiles']:
            env, cfg = build(640298, 15, 2, p)
            self.addCleanup(env.close)
            r = env.env._radio
            self.assertNotEqual(cfg['episode_seed'], cfg['seed'])
            self.assertNotIn('fronthaul_buffer_s', cfg)
            np.testing.assert_array_equal(r.payload.capacity, np.full(30, 16.e6))
            self.assertAlmostEqual(r.ready_s * 1000, .53575)
            self.assertAlmostEqual(r.burst_s * 1000, 1.60725)
            self.assertAlmostEqual(r.latency * 1000, .25 if p == 'delay250' else .1)
            if p != 'mixed':
                rate = {'c100': 100, 'c400': 400, 'c1000': 1000}.get(p, 200)
                np.testing.assert_array_equal(r.capacity, np.full(30, rate * 1e6))
            scenario = (env.env.aps_xy, env.env.users_xy, env.env._waypoints,
                        r.fading.coefficients, r.fading.frequency)
            if reference is None:
                reference = scenario
            for a, b in zip(reference, scenario):
                np.testing.assert_array_equal(a, b)

    def test_sweep_rejects_missing_duplicate_and_unpaired_traces(self):
        cfg = dict(PLAN, layouts=[1], speeds=[3], methods=['top1', 'top2'])
        rows = [dict(profile=p, seed=1, speed=3, method=m, scenario='a', links=p)
                for p in cfg['sensitivity']['profiles'] for m in cfg['methods']]
        self.assertEqual(len(matched_table(rows, cfg)), len(rows))
        for bad in [rows[1:], rows + rows[:1], rows[1:] + rows[1:2],
                    rows[1:] + [dict(rows[0], scenario='b')],
                    rows[1:] + [dict(rows[0], links='altered')]]:
            with self.assertRaises(ValueError):
                matched_table(bad, cfg)

    def test_reject_impossible_age_and_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'delay250'
            row = experiment(640298, 15, 'top2', 2, out, 'delay250')
            cfg = dict(PLAN, windows=2, affinity=affinity())
            check_trace(out, row, cfg, 'delay250')
            self.assertGreater(row['older_fraction'], .95)
            with np.load(out / 'trace.npz') as trace:
                original = dict(trace)
            for field in ('capacity', 'busy_fraction', 'inactive_blocks', 'age_histogram'):
                altered = original[field].copy()
                altered.flat[-1] += 2
                np.savez_compressed(out / 'trace.npz', **(original | {field: altered}))
                with self.assertRaisesRegex(ValueError, 'Invalid transport'):
                    check_trace(out, row, cfg, 'delay250')

    def test_paired_layout_averaging(self):
        diff = np.array([[2., 4., 6.], [-9., -3., 0.]])
        stats = paired(diff, np.array([[0, 0], [1, 1], [0, 1]]))
        self.assertEqual(stats['wins'], 1)
        self.assertEqual(stats['wins_by_speed'], [1, 1, 1])
        self.assertEqual(stats['delta'], 0.)
        np.testing.assert_allclose(stats['ci95'], [-3.8, 3.8])

    def test_replay_and_detect_wrong_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            cfg = dict(PLAN, windows=2, affinity=affinity())
            runs = {}
            for name in ('hybrid', 'hybrid-size', 'top1'):
                runs[name] = experiment(640298, 15, name, 2, out / name)
            self.assertEqual(len({r['scenario'] for r in runs.values()}), 1)
            self.assertAlmostEqual(runs['top1']['flow_mbps']['fronthaul_csi_dl_bits'], 0.)
            self.assertAlmostEqual(runs['top1']['flow_mbps']['fronthaul_delivered_copies_bits'],
                                   runs['top1']['mbps'])
            sizes = {n: check_trace(out / n, row, cfg) for n, row in runs.items()}
            np.testing.assert_array_equal(sizes['hybrid'], sizes['hybrid-size'])
            trace = out / 'top1' / 'trace.npz'
            with np.load(trace) as f:
                data = dict(f)
            data['requested'][0, 0] = np.roll(data['requested'][0, 0], 1)
            np.savez_compressed(trace, **data)
            with self.assertRaisesRegex(ValueError, 'Unexpected request'):
                check_trace(out / 'top1', runs['top1'], cfg)
