"""Registration and panel safety checks without an archived experiment."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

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

    def test_no_heldout_overlap(self):
        a = g.settings(Path('unused'),Path('unused'),1)
        self.assertEqual(a.layouts, list(range(27630000,27630020)))
        self.assertFalse(set(a.layouts).intersection(g.VALID))
        self.assertEqual(a.steps, 10000)
        self.assertEqual(a.methods, ['st','mlp',*g.ev.OLD,*g.ev.CONTROLS])


class LayoutPlanTests(unittest.TestCase):
    """Exercise the real identity and panel checks without loading learned policies."""

    def setUp(self):
        super().setUp()
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.archive = Path(temp.name)
        credit = self.archive / 'credit.bin'
        credit.write_bytes(b'synthetic credit model identity')
        g.write(self.archive / 'config.json', dict(
            model=str(credit), model_sha256=g.digest(credit), candidates=[], panel='main',
            period=10, rssi={}, execution='deterministic', margin=0.))
        g.write(self.archive / 'source_sha256.json', {})
        g.write(self.archive / 'frozen.json', {
            name: g.digest(self.archive / name) for name in ('config.json', 'source_sha256.json')})

    def greedy_plan(self, layout):
        a = g.settings(Path('unread'), Path('unused'), 1)
        a.layouts = [layout]
        a.methods = ['greedy']
        with patch.object(g.ev, 'CHECKS', self.archive):
            return g.ev.plan(a)

    def test_retired_or_partial_layout_panel_rejected_for_greedy(self):
        for layout in (26121301, 27610005, 27600201, 27630000):
            reason = 'Invalid blind protocol' if layout == 27630000 else 'Use registered development'
            with self.subTest(layout=layout), self.assertRaisesRegex(ValueError, reason):
                self.greedy_plan(layout)

    def test_motion_layout_check_accepts_development_with_intact_archive(self):
        cfg = self.greedy_plan(27620000)
        self.assertEqual(cfg['layouts'], [27620000])
        self.assertEqual(cfg['actors'], {})

    def test_archive_guard_is_distinct_from_layout_rejection(self):
        (self.archive / 'credit.bin').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'Credit drift'):
            self.greedy_plan(27620000)
        g.write(self.archive / 'config.json', {})
        with self.assertRaisesRegex(ValueError, 'Historical freeze changed'):
            self.greedy_plan(27620000)

if __name__ == '__main__':
    unittest.main()
