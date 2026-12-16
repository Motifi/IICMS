from pathlib import Path
import tempfile
import unittest
import numpy as np

from scripts.association_report import check_trace, paired
from scripts.association_study import PLAN, affinity, experiment


class TestAssociationStudy(unittest.TestCase):
    def test_paired_layout_averaging(self):
        diff = np.array([[2., 4., 6.], [-9., -3., 0.]])
        stats = paired(diff, np.array([[0, 0], [1, 1], [0, 1]]))
        self.assertEqual(stats['wins'], 1)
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
