import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from scripts import motion_stats as stats


METHODS = ('st', 'mlp', 'greedy', 'rssi-dc')
SPEEDS = (3, 15, 30)
SEEDS = (827, 137, 431)
LAYOUTS = (70, 71)


def rows():
    # Crossed row, column and common speed effects; the last one cancels in gain changes.
    for i, v in enumerate(SPEEDS):
        for j, layout in enumerate(LAYOUTS):
            ref = (10, 90)[j]
            for method in METHODS:
                for k, seed in enumerate((0,) if method in stats.CONTROLS else SEEDS):
                    effect = {'st': 3*k + 20*j + 2*i, 'mlp': 3*k + 20*j,
                              'greedy': 0, 'rssi-dc': -2}[method]
                    yield [method, seed, layout, v, ref+effect, .3, .1, .6, .15, 10]


class TestMotionStats(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / 'panel.csv'
        self.write(list(rows())[::-1])

    def write(self, records, header=stats.FIELDS):
        with self.path.open('w', newline='', encoding='utf8') as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(records)

    def load(self):
        return stats.panel(self.path, METHODS, SPEEDS, SEEDS, LAYOUTS)

    def test_crossed_distribution_paired_changes_and_ratio_of_means(self):
        data = self.load()
        self.assertEqual(data['greedy'].shape, (3, 1, 2, 6))
        result = stats.statistics(data, SPEEDS, 'st', repetitions=12000, seed=7)
        self.assertEqual(result, stats.statistics(data, SPEEDS, 'st', repetitions=12000, seed=7))
        summary, gains, changes = result
        self.assertEqual(summary[0]['mbps'], 63)
        pairs = {(x['speed'], x['left'], x['right']): x for x in gains}
        # Min 0 has mass 1/108, values <=1 have mass 4/108. Max 26 is symmetric.
        p = pairs[3, 'st', 'greedy']
        self.assertEqual((p['lo95_mbps'], p['hi95_mbps']), (1, 25))
        self.assertEqual(p['gain_pct'], 26)
        self.assertEqual(pairs[3, 'greedy', 'rssi-dc']['lo95_mbps'], 2)
        self.assertEqual(pairs[3, 'st', 'mlp']['hi95_mbps'], 0)
        self.assertEqual(pairs[3, 'st', 'mlp']['layout_wins'], 0)
        self.assertEqual(pairs[30, 'st', 'mlp']['win_rate'], 1.)
        self.assertEqual(len(changes), 6*3)
        p = next(r for r in changes if r['left'] == 'st' and r['right'] == 'greedy'
                 and r['speed_low'] == 3 and r['speed_high'] == 30)
        self.assertEqual((p['delta_gain_mbps'], p['lo95_mbps'], p['hi95_mbps']), (4, 4, 4))

    def test_strict_wins_and_undefined_relative_gains(self):
        data = self.load()
        data['st'][..., 0] = data['mlp'][..., 0] + [[-1, -1], [-1, 1], [4, 0]]
        data['greedy'][..., 0] = 0
        data['rssi-dc'][..., 0] = data['st'][..., 0].mean(1, keepdims=True) / 2
        _, gains, _ = stats.statistics(data, SPEEDS, 'st', repetitions=100)
        p = {x['right']: x for x in gains if x['left'] == 'st'}
        self.assertEqual(p['mlp']['layout_wins'], 1)
        self.assertIsNone(p['greedy']['gain_pct'])
        self.assertIsNone(p['greedy']['lo95_pct'])
        self.assertEqual(p['rssi-dc']['gain_pct'], 100.)
        self.assertLess(p['rssi-dc']['lo95_pct'], 100.)
        self.assertGreater(p['rssi-dc']['hi95_pct'], 100.)

    def test_rejects_incomplete_or_invalid_input(self):
        values = list(rows())
        for bad in (values[:-1], values+values[:1]):
            self.write(bad)
            with self.assertRaises(ValueError):
                self.load()
        for index, value in ((1, 0), (2, 5), (3, 33), (4, float('nan')), (5, .5),
                             (6, -.1), (8, 1.1), (9, -1)):
            bad = list(rows())
            bad[0][index] = value
            self.write(bad)
            with self.subTest(index=index), self.assertRaises(ValueError):
                self.load()
        self.write([r+['stochastic'] for r in values], (*stats.FIELDS, 'execution'))
        with self.assertRaisesRegex(ValueError, 'execution'):
            self.load()

    def test_cli_vector_plots_and_fresh_root(self):
        root = self.path.parent/'new'
        args = ['--csv', str(self.path), '--root', str(root), '--methods', *METHODS,
                '--speeds', *map(str, SPEEDS), '--layouts', *map(str, LAYOUTS),
                '--seeds', *map(str, SEEDS), '--repetitions', '100']
        stats.main(args)
        for name in ('rates', 'gains', 'modes'):
            pdf = (root/f'{name}.pdf').read_bytes()
            self.assertTrue(pdf.startswith(b'%PDF'))
            self.assertIn(b'/FontFile2', pdf)
            self.assertNotIn(b'/Subtype /Image', pdf)
        self.assertEqual(json.loads((root/'config.json').read_text())['execution'], 'deterministic')
        self.assertTrue((root/'source_sha256.json').exists())
        for name in ('summary', 'paired_gains', 'gain_changes'):
            self.assertTrue((root/f'{name}.csv').is_file())
        with self.assertRaises(FileExistsError):
            stats.main(args)


if __name__ == '__main__':
    unittest.main()
