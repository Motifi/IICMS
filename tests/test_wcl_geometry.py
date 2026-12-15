"""The pilot geometry is a stationary diagnostic, independent of the controller."""
import unittest
from types import SimpleNamespace

import numpy as np

from scripts.wcl_geometry import paired_nmse, stationary
from scripts.wcl_heterogeneous import group_filters, individual_exact_filters
from scripts.wcl_predict import isotropic


class PilotGeometry(unittest.TestCase):
    def test_equal_speeds_and_one_sample_cannot_separate_users(self):
        for n in (1,3,16,64):
            x = stationary([12.,12.,12.],[2.,1.,.5],.03,n)
            self.assertEqual(x['rank'],1)
            np.testing.assert_allclose(x['mixture'],x['individual'],atol=1.e-12)
            np.testing.assert_allclose(x['mixture'],x['common'],atol=1.e-12)
        s = stationary([12.,18.,24.],[1.,1.,1.],.03,1)
        self.assertEqual(s['rank'],1)
        self.assertEqual(s['separation'],0.)
        np.testing.assert_allclose(s['individual'],s['mixture'])
        self.assertEqual(stationary([12.,12.,24.],[1.,1.,1.],.03,64)['rank'],2)

    def test_full_rank_and_two_excess_error_formulas(self):
        a = stationary([18.,24.,30.],[1.,1.,1.],.03,64)
        self.assertEqual(a['rank'],3)
        self.assertGreater(a['separation'],.4)
        self.assertGreater(a['excess'][1],.2)
        np.testing.assert_allclose(a['individual']-a['mixture'],a['residual_check'],atol=1.e-9)
        self.assertGreater(a['individual'][1],a['mixture'][1])
        b = stationary([18.,24.,30.],[1.,1.,1.],.03,3)
        self.assertEqual(b['rank'],3)
        self.assertLess(b['separation'],.05)
        self.assertTrue((a['mixture']<=b['mixture']).all())

    def test_agreement_with_the_two_implemented_mixture_controls(self):
        n = 64
        speeds = (18.,24.,30.)
        buf = SimpleNamespace(taps=n,pilots=1,carrier=1.9,block=.0025,delay=.0010715,floor=.001)
        p = np.array([.8,.15,.05])
        f = .1
        noise = f/(1.-f)
        reference = stationary(speeds,p,f,n)
        t = np.arange(n)
        corr = [isotropic(v,buf.carrier,buf.block*t) for v in speeds]
        r = np.stack([isotropic(v,buf.carrier,buf.block*t+buf.delay) for v in speeds])
        c = (1.-f)*(p@np.stack(corr))[np.abs(t[:,None]-t)]+f*np.eye(n)
        for key,fn in [('individual',individual_exact_filters),('mixture',group_filters)]:
            w = fn(p[:,None],noise,speeds,buf,n)[0][0,0].astype(float)
            risk = 1.+p*(1.-f)*(np.sum(w*(w@c),axis=1)-2.*np.sum(r*w,axis=1))
            np.testing.assert_allclose(reference[key],risk,atol=1.e-6)

    def test_development_layout_draws_keep_all_ranks_together(self):
        values = np.arange(36).reshape(12,3)
        data = {('base',10):np.stack([values+.2,values],axis=1)}
        rows = paired_nmse(['single','adaptive'],data,draws=100)
        for row in rows:
            expected = .2 if row['processor']=='single' else 0.
            for k in ['gap','gap_lo','gap_hi']:
                self.assertAlmostEqual(row[k],expected)
            self.assertEqual(row['wins'],12 if expected else 0)
        with self.assertRaises(ValueError):
            stationary([1.,2.],[1.],.1)
        with self.assertRaises(ValueError):
            stationary([1.,2.],[1.,1.],0.)
