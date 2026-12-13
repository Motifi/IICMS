import json
import unittest

import numpy as np

from scripts.peer_paired import paired_statistics


def panel(light='paper_load'):
    base = np.array([10., 90.])
    varying = base + np.array([[1.], [2.], [3.]])
    return {'attention': varying + 2, 'dense': varying + 4, light: varying,
            'greedy': base, 'corrected-greedy': base + 12, 'rssi-dc': base - 1}


class TestPeerPaired(unittest.TestCase):
    def test_paired_controls_and_ratio_of_means(self):
        result = paired_statistics(panel(), 'paper_load', repetitions=1000)
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)
        self.assertEqual(result['primary_pairs'], [
            'attention_vs_paper_load', 'paper_load_vs_greedy',
            'greedy_vs_rssi-dc',
        ])
        self.assertEqual(set(result['methods']), set(panel()))
        pairs = result['comparisons']
        self.assertEqual(set(pairs), set(result['primary_pairs']) | {
            'attention_vs_dense', 'attention_vs_greedy', 'attention_vs_corrected-greedy',
            'paper_load_vs_corrected-greedy', 'dense_vs_greedy',
        })
        self.assertEqual(pairs['attention_vs_paper_load']['ci95_mbps'], [2., 2.])
        self.assertEqual(pairs['greedy_vs_rssi-dc']['ci95_mbps'], [1., 1.])
        self.assertIsNone(pairs['greedy_vs_rssi-dc']['by_seed_delta_mbps'])
        self.assertIsNone(result['methods']['greedy']['by_seed_mbps'])
        self.assertEqual(result['methods']['attention']['by_seed_mbps'], [53., 54., 55.])
        self.assertEqual(result['methods']['attention']['by_layout_mbps'], [14., 94.])
        mixed = pairs['paper_load_vs_greedy']
        self.assertEqual(mixed['by_seed_delta_mbps'], [1., 2., 3.])
        self.assertEqual(mixed['by_layout_delta_mbps'], [2., 2.])
        self.assertEqual(mixed['gain_pct'], 4.)
        self.assertEqual(mixed['ci95_mbps'], [1., 3.])
        self.assertLess(pairs['attention_vs_corrected-greedy']['mean_delta_mbps'], 0)
        self.assertLess(pairs['attention_vs_dense']['mean_delta_mbps'], 0)
        self.assertTrue(result['primary_means_positive'])
        self.assertTrue(result['primary_lower_bounds_positive'])

    def test_layout_wins_after_seed_averaging_and_strict_checks(self):
        rates = panel('paper_gain')
        rates['attention'] = rates['paper_gain'] + [[-1, 0], [-1, -1], [5, 1]]
        result = paired_statistics(rates, 'paper_gain', repetitions=2000)
        comparison = result['comparisons']['attention_vs_paper_gain']
        self.assertEqual(comparison['layout_wins'], 1)
        self.assertEqual(comparison['by_layout_delta_mbps'], [1., 0.])
        self.assertTrue(result['primary_means_positive'])
        self.assertFalse(result['primary_lower_bounds_positive'])
        rates['rssi-dc'] = rates['greedy'].copy()
        result = paired_statistics(rates, 'paper_gain', repetitions=100)
        self.assertFalse(result['primary_means_positive'])
        self.assertFalse(result['primary_lower_bounds_positive'])

    def test_crossed_bootstrap_matches_discrete_distribution_and_repeats(self):
        rates = panel()
        rates['attention'] = rates['paper_load'] + [[0, 20], [3, 23], [6, 26]]
        # For independent resampling of 3 rows and 2 columns, the minimum 0
        # occurs with probability 1/108, and P(mean <= 1) is 4/108.
        # The distribution is symmetric about 13. Flattening the cells differs.
        first = paired_statistics(rates, 'paper_load', repetitions=12_000, seed=7)
        self.assertEqual(first, paired_statistics(rates, 'paper_load', repetitions=12_000, seed=7))
        self.assertEqual(first['comparisons']['attention_vs_paper_load']['ci95_mbps'], [1., 25.])

    def test_single_layout_and_zero_denominator(self):
        rates = {k: v[..., :1].tolist() for k, v in panel().items()}
        rates['rssi-dc'] = [0.]
        result = paired_statistics(rates, 'paper_load', repetitions=50)
        self.assertIsNone(result['comparisons']['greedy_vs_rssi-dc']['gain_pct'])
        self.assertEqual(result['comparisons']['greedy_vs_rssi-dc']['ci95_mbps'], [10., 10.])

    def test_invalid_inputs(self):
        for method, value in (
                ('attention', []), ('dense', [[1, 2]]), ('paper_load', [1, 2]),
                ('greedy', [1]), ('greedy', [[1, 2]] * 3), ('rssi-dc', [-1, 2]),
                ('rssi-dc', [np.inf, 2]), ('rssi-dc', [1, np.nan]),
                ('rssi-sc', [7, 87]),
                ('corrected-greedy', ['0', '1']), ('typo', [1, 2])):
            with self.subTest(method=method, value=value), self.assertRaises(ValueError):
                paired_statistics(panel() | {method: value}, 'paper_load')
        for method in panel():
            with self.subTest(missing=method), self.assertRaises(ValueError):
                paired_statistics({k:v for k,v in panel().items() if k != method}, 'paper_load')
        with self.assertRaises(ValueError):
            paired_statistics(panel(), 'paper_gain')
        with self.assertRaises(ValueError):
            paired_statistics(panel(), 'dense')
        for kwargs in ({'repetitions': 0}, {'repetitions': 1.5}, {'seed': -1}, {'seed': True}):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                paired_statistics(panel(), 'paper_load', **kwargs)


if __name__ == '__main__':
    unittest.main()
