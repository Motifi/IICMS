import unittest
import numpy as np
from scripts import nc_switch_same_speed as sweep

class SameSpeedChecks(unittest.TestCase):
    def test_paired_constant_effect_and_irregular_speed_trend(self):
        rng=np.random.default_rng(39)
        ref=rng.uniform(100,200,(4,2,20));speed=np.asarray(sweep.SPEEDS)
        rows=sweep.boot_arrays(ref,ref+speed[:,None,None]*.5+1)
        delta=[r for r in rows if r['contrast']=='TF_minus_MLP_Mbps']
        for i,r in enumerate(delta):
            for name in ('estimate','ci95_lo','ci95_hi'):self.assertAlmostEqual(r[name],1+speed[i]*.5,places=10)
        self.assertAlmostEqual(rows[-1]['estimate'],.5,places=12)
        self.assertEqual(len([r for r in rows if r['contrast']=='adjacent_delta_difference_Mbps']),3)

    def test_seeds_are_disjoint_and_prior_runs_read_from_original_paths(self):
        self.assertEqual(len(sweep.CASES),20)
        for panel in ('training_scenarios','validation_scenarios'):
            lo,hi=sweep.STUDY[panel]
            self.assertFalse(set(range(lo,hi+1)) & set(sweep.CASES))
        self.assertTrue(sweep.path_for(15,'track_mlp',137).is_relative_to(sweep.OUT.parent/'mappo'))
        self.assertTrue(sweep.path_for(0,'track_mlp',137).is_relative_to(sweep.OUT/'v0'))
