"""Pilot-only speed mismatch checks, including locality and causal timing."""
import unittest
import numpy as np

from scripts.wcl_calibration import (CalibratedHistory, calibration_loss,
                                      candidates, doppler_offset)
from scripts.wcl_heterogeneous import configure
from scripts.wcl_predict import NOISE_FRACTIONS, PilotHistory
from scripts.wcl_window import StudyWindow, Radio, rule


class PilotChecks(unittest.TestCase):
    def test_reference_sum_and_access_point_isolation(self):
        rng = np.random.default_rng(42)
        z = (rng.normal(size=(40,4,3,2))+1j*rng.normal(size=(40,4,3,2))).astype('F')
        f = rng.uniform(.001,.4,(4,3))
        _,bank = candidates(15.,1.9,.0025,.001)
        loss = calibration_loss(z,f,bank)
        ref = np.zeros_like(loss)
        for p,a in np.ndindex(f.shape):
            w = bank[np.abs(NOISE_FRACTIONS-f[p,a]).argmin()]*(1.-f[p,a])
            for i in range(8):
                err = w.T@z[i+1:i+33,p,a]-z[i,p,a]
                ref[a] += (abs(err)**2).sum(1)*(1.-f[p,a])
        np.testing.assert_allclose(loss,ref,rtol=1e-6)
        z[:,:,0] *= 3.
        f[:,0] = .99
        np.testing.assert_array_equal(loss[1:],calibration_loss(z,f,bank)[1:])

    def test_prefix_timing_and_batching(self):
        rng = np.random.default_rng(340)
        z = rng.normal(size=(142,2,3,2))+1j*rng.normal(size=(142,2,3,2))
        beta = rng.uniform(.01,1.,(len(z),6,3))
        def run(width):
            buf = CalibratedHistory(2,2,3,.0025,.0010715,1.9,64)
            buf.speed = 15.
            calls = [buf.predict(z[i:i+width],beta[i:i+width],.01) for i in range(0,len(z),width)]
            return tuple(np.concatenate(x) for x in zip(*calls))
        whole = run(len(z))
        for width in (13,4,1):
            for x,y in zip(whole,run(width)):
                np.testing.assert_allclose(x,y,rtol=1e-6,atol=1e-6)
        z[93:] += 100.
        beta[93:] *= 2.
        for x,y in zip(whole,run(len(z))):
            np.testing.assert_array_equal(x[:93],y[:93])

    def test_corrected_filter_is_a_collection_of_independent_site_filters(self):
        rng = np.random.default_rng(756)
        z = rng.normal(size=(71,2,3,2))+1j*rng.normal(size=(71,2,3,2))
        beta = rng.uniform(.01,1.,(len(z),6,3))
        buf = CalibratedHistory(2,2,3,.0025,.0010715,1.9,64)
        buf.predict(z[:40],beta[:40],.01)
        buf.speed = buf.fitted_speed = 11.
        buf.until_check = 40
        buf.correction = np.array([11.,10.,12.])
        result = buf.predict(z[40:],beta[40:],.01)
        for site,v in enumerate(buf.correction):
            ref = PilotHistory(2,2,1,.0025,.0010715,1.9,64)
            ref.speed = v
            expected = ref.predict(z[:,:,site:site+1],beta[:,:,site:site+1],.01)
            for x,y in zip(result,expected):
                np.testing.assert_allclose(x[:,:,site],y[40:,:,0],rtol=1e-6,atol=1e-6)
        with self.assertRaises(ValueError):
            CalibratedHistory(2,2,3,.0025,.0010715,1.9,32)

    def test_positive_mismatch_changes_propagation_only_and_requires_no_extra_bits(self):
        a = StudyWindow('main',87519,50,29.,Radio())
        b = StudyWindow('main',87519,50,29.,Radio())
        self.addCleanup(a.close)
        self.addCleanup(b.close)
        for sim,kind in [(a,'common'),(b,'calibrated')]:
            configure(sim,87519,29.,'offset-plus',kind)
            self.assertTrue(np.all(sim.c._speed==29.))
            np.testing.assert_allclose(sim.radio.fading.doppler,30.*1.9e9/299792458.)
        a0,b0 = a.step(rule(a.c,'greedy')),b.step(rule(b.c,'greedy'))
        for x,y in zip(a0,b0):
            np.testing.assert_array_equal(x,y)
        for _ in range(4):
            for sim in (a,b):
                sim.step(rule(sim.c,'greedy'))
        self.assertEqual(a.scenario(),b.scenario())
        self.assertEqual(a.side_bits,b.side_bits)
        predictor = b.radio.forecast.predictor
        self.assertEqual(predictor.speed,29.)
        self.assertGreaterEqual((predictor.correction==30.).mean(),.9)
        with self.assertRaises(ValueError):
            doppler_offset(a,29.,-1.)
