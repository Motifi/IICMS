"""Registration and panel safety checks use synthetic rates only."""
import unittest
from pathlib import Path

import numpy as np
from scripts import motion_gate as g


class GateTests(unittest.TestCase):
    def test_one_failed_speed_blocks_freeze(self):
        data = {k:np.full((3,3,4,1), 500.) for k in ('st','mlp','paper_gain','attention','greedy')}
        data['st'][:] += 2.
        self.assertTrue(g.status(data)['passed'])
        data['mlp'][2] += 2.
        self.assertFalse(g.status(data)['passed'])
        data['mlp'][2] -= 2.
        data['attention'][1] += 9.
        self.assertFalse(g.status(data)['passed'])

    def test_retired_or_partial_layout_panel_rejected_before_weight_access(self):
        for layouts in ([26121301],[27610005],[27600201],[27630000]):
            a = g.settings(Path('unread'), Path('unused'), 1)
            a.layouts = layouts
            a.methods = ['greedy']
            with self.assertRaises(ValueError):
                g.ev.plan(a)

    def test_no_heldout_overlap(self):
        a = g.settings(Path('unused'),Path('unused'),1)
        self.assertEqual(a.layouts, list(range(27630000,27630020)))
        self.assertFalse(set(a.layouts).intersection(g.VALID))
        self.assertEqual(a.steps, 10000)
        self.assertEqual(a.methods, ['st','mlp',*g.ev.OLD,*g.ev.CONTROLS])


if __name__ == '__main__':
    unittest.main()
