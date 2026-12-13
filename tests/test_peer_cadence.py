from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts import peer_cadence as cadence
from scripts.peer_study import rollout, source_hashes


class PeerCadenceTest(unittest.TestCase):
    def test_holds_per_user_decisions_and_recomputes_from_live_state(self):
        seed = cadence.CONF['engineering_seeds'][0]
        with TemporaryDirectory() as tmp:
            base, out = Path(tmp)/'baseline', Path(tmp)/'cadence'
            ref = rollout(('main', seed, 'greedy', 'matrix', 6, base, source_hashes()))
            with patch.object(cadence, 'DEFAULT', base), patch.object(cadence, 'HORIZON', 6):
                for period, expected in ((6, 1), (5, 2), (1, 6)):
                    with patch.object(cadence, 'choose_actions', wraps=cadence.choose_actions) as policy:
                        run = cadence.evaluate((out, 'main', seed, period))
                    self.assertEqual(policy.call_count, expected)
                    self.assertEqual(run['scenario'], ref['scenario'])
                    if period == 1:
                        self.assertAlmostEqual(run['mean_mbps'], ref['sum_rate_mbps'])
                    with np.load(out/'main'/str(period)/str(seed)/'trace.npz') as ar:
                        self.assertTrue(np.all(ar['actions'][:period] == ar['actions'][0]))
                        self.assertGreater(len(set(ar['actions'][0])), 1)


if __name__ == '__main__':
    unittest.main()
