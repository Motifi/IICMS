"""Direct consequences of paired ranking and stratified diagnostics."""
import unittest
import numpy as np

from scripts.wcl_pair_stats import compare, ranking, resample


class PairDiagnostics(unittest.TestCase):
    def test_regret_bound_including_ties(self):
        x = np.array([1.,-1.,0.,2.,-4.])
        y = np.array([0.,-.1,3.,2.,1.])
        s = ranking(x,y)
        np.testing.assert_array_equal(s['gain'],[0.,0.,0.,2.,-4.])
        np.testing.assert_array_equal(s['regret'],[1.,0.,0.,0.,4.])
        self.assertTrue((s['regret']<=s['absolute_error']).all())
        with self.assertRaises(ValueError):
            ranking(x,np.array([np.nan]*5))

    def test_all_speed_strata_and_seed_weights_are_shared(self):
        x = np.tile(np.arange(8),(3,4))
        a,b = resample(x,x+2.,101,2000)
        np.testing.assert_allclose(a,3.5)
        np.testing.assert_allclose(b,5.5)
        z = np.ones((3,16,24))
        result = compare({'fit2':ranking(z,z),'mse2':ranking(z,-z)},draws=100)
        by = {r['metric']:r for r in result}
        self.assertEqual(by['delta_rmse']['difference'],-2.)
        self.assertEqual(by['gain']['difference_lo'],1.)
