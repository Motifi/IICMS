"""Recorder passivity and separation of design, data and validation checks."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scripts.wcl_adapt import schedule
from scripts.wcl_audit import check_assignments
from scripts.wcl_data import SPEEDS
from scripts.wcl_diagnostics import Recorder, task, twins
from scripts.wcl_window import REFERENCE, Radio, StudyWindow


class Evidence(unittest.TestCase):
    def test_assignment_and_pair_identity(self):
        sites = [(31500000+i,SPEEDS[i%8]) for i in range(16)]
        groups = schedule(sites,827)
        check_assignments(groups,sites)
        bad = deepcopy(groups)
        bad[0][1],bad[1][1] = bad[1][1],bad[0][1]
        with self.assertRaises(ValueError):
            check_assignments(bad,sites)
        with self.assertRaises(ValueError):
            check_assignments(groups[:-1],sites)
        with self.assertRaises(ValueError):
            task(('pilot',31530000,15,'base',None,50,4,None))

    def test_offline_scoring_does_not_perturb_rollout(self):
        a = StudyWindow('main',87501,40,15.,Radio(64,REFERENCE))
        b = StudyWindow('main',87501,40,15.,Radio(64,REFERENCE))
        self.addCleanup(a.close)
        self.addCleanup(b.close)
        errors = Recorder(a).measure(4)
        for _ in range(4):
            b.step(np.full(30,8))
        self.assertEqual(a.scenario(),b.scenario())
        self.assertEqual(a.air,b.air)
        self.assertEqual(a.copies,b.copies)
        self.assertEqual(a.side_bits,b.side_bits)
        np.testing.assert_array_equal(a.peaks,b.peaks)
        np.testing.assert_array_equal(a.radio.payload.pending,b.radio.payload.pending)
        self.assertEqual(errors['adaptive'].shape,(40,3))
        np.testing.assert_allclose(errors['adaptive'],errors['common'],rtol=1e-6)
        self.assertTrue(all(np.isfinite(x).all() and np.min(x)>=0. for x in errors.values()))

    def test_conditional_noise_variance_identity(self):
        with TemporaryDirectory() as tmp:
            row = twins(31510141,15,Path(tmp),3)[0]
            self.assertIn(row['changed'],[1,2])
            self.assertAlmostEqual(row['independent_var']-2*row['covariance'],row['paired_var'],places=9)
            with np.load(next(Path(tmp).glob('*.npz')),allow_pickle=False) as f:
                self.assertEqual(f['mbps'].shape,(3,2,30))
                self.assertEqual(f['actions'].shape,(2,30))
