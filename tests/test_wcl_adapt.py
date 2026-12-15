"""The adapted MAPPO control must see the same training panel and decision budget."""
import unittest
from collections import Counter

from scripts.wcl_adapt import schedule
from scripts.wcl_data import SPEEDS


class Adaptation(unittest.TestCase):
    def test_seed_changes_order_but_not_budget_or_panel(self):
        layouts = [(31500000+i,SPEEDS[i%8]) for i in range(1024)]
        first = schedule(layouts,827)
        self.assertNotEqual(first,schedule(layouts,137))
        self.assertEqual(first,schedule(layouts,827))
        self.assertEqual(len(first)*8*24,49152)
        self.assertEqual(Counter(t for g in first for t in g),Counter(layouts*2))
        for group in first:
            self.assertEqual(group[::2],group[1::2])
            self.assertEqual(len({i for i,v in group}),4)
        for i in range(0,len(first),2):
            block = first[i]+first[i+1]
            self.assertEqual(sorted(v for _,v in block[::2]),SPEEDS)

    def test_reject_nontraining_or_malformed_panel(self):
        good = [[31500000+i,v] for i,v in enumerate(SPEEDS)]
        for bad in ([],good[:-1],good*2,[[31520000,0]]+good[1:],[[31500000,30]]+good[1:]):
            with self.assertRaises(ValueError):
                schedule(bad,137)
