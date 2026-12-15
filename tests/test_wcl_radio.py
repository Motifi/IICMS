"""Physical assumptions that distinguish the optional research processors."""
from types import SimpleNamespace
import unittest

import numpy as np

from scripts.peer_control import Window
from scripts.wcl_beams import Precoders, PriceUpdate, directions, amplitudes, exposure_codes
from scripts.wcl_predict import PilotHistory, ReportSpeed, filters, isotropic
from scripts.wcl_window import StudyWindow, Radio, NATIVE, rule


class CausalHistory(unittest.TestCase):
    def test_long_history_quadrature_matches_dense_angular_integral(self):
        t = np.array([0, .0010715, .034, .1985, .3225, .5165])
        phase = 2*np.pi * 30 * 1.9e9 / 299792458. * t
        grid = np.cos(2*np.pi*np.arange(16384)/16384)
        np.testing.assert_allclose(isotropic(30,1.9,t), np.cos(phase[:,None]*grid).mean(1), atol=2e-14)

    def test_one_tap_matches_analytical_mmse_for_reused_pilot(self):
        beta = np.array([[[2.],[1.]]])
        noise = 1.
        y = np.array([[[[1.+2j]]]])
        bank = PilotHistory(1,1,1,.0025,.0010715,1.9,1)
        bank.speed = 30.
        h, e = bank.predict(y,beta,noise)
        rho = float(isotropic(30.,1.9,.0010715))
        np.testing.assert_allclose(h[...,0], y[0,0,0,0]*beta*rho/4, rtol=1e-6)
        np.testing.assert_allclose(e, beta - beta**2*rho**2/4, rtol=1e-6)
        self.assertAlmostEqual(h[0,0,0,0]/h[0,1,0,0],2.)

    def test_future_pilots_and_future_slow_gains_do_not_affect_output(self):
        rng = np.random.default_rng(4)
        beta = rng.uniform(.01,1.,size=(17,6,3))
        y = rng.normal(size=(17,2,3,4))+1j*rng.normal(size=(17,2,3,4))
        def run(pilots,gains,batch):
            bank = PilotHistory(2,4,3,.0025,.0010715,1.9,6)
            bank.speed = 15.
            outputs = [bank.predict(pilots[i:i+batch],gains[i:i+batch],.1) for i in range(0,len(y),batch)]
            return [np.concatenate(a) for a in zip(*outputs)]
        h,e = run(y,beta,17)
        for actual,ref in zip(run(y,beta,1),(h,e)):
            np.testing.assert_array_equal(actual,ref)
        y[9:] *= 20
        beta[9:] *= .01
        for actual,ref in zip(run(y,beta,4),(h,e)):
            np.testing.assert_array_equal(actual[:9],ref[:9])
        self.assertTrue((e >= 0.).all())

    def test_static_common_spectrum_averages_noise(self):
        w, gain = filters(0.,1.9,.0025,.0010715,8,.001)
        np.testing.assert_allclose(w[5], np.full(8,1/(8*.75+.25)),rtol=1e-6)
        self.assertAlmostEqual(gain[5], 8/(8*.75+.25))

    def test_speed_uses_arrived_displacement_only(self):
        speed = ReportSpeed()
        report = lambda t,x: SimpleNamespace(measured_at=t, xy=np.array([[x,0],[x,0],[0,0]]))
        self.assertIsNone(speed(report(0,0)))
        self.assertEqual(speed(report(.1,1.51)),15.)
        self.assertEqual(speed(report(.1,1.51)),15.)
        with self.assertRaises(ValueError):
            speed(report(0,0))


class PricedRadio(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(31)
        self.h = rng.normal(size=(3,2,4)) + 1j*rng.normal(size=(3,2,4))
        self.e = np.full((3,2),.01)
        self.s = np.array([[1,1],[1,0],[0,1]],bool)
        self.p = np.array([[0,0],[0,0],[1,0]],bool)
        self.price = np.array([.5,2.,4.])

    def test_local_regularized_direction_and_protection(self):
        unit = directions(self.h,self.e,self.s,self.p,{},.2,.1,Precoders(),self.price)
        for k,a in zip(*np.nonzero(self.s)):
            active = self.s[:,a] | self.p[:,a]
            active[k] = False
            H = self.h[active,a].T
            gram = .25*np.eye(4)+(H*self.price[active]) @ H.conj().T
            expected = np.linalg.solve(gram,self.h[k,a])
            np.testing.assert_allclose(unit[k,a], expected/np.linalg.norm(expected),atol=1e-13)
        np.testing.assert_array_equal(unit[~self.s],0)

    def test_joint_uses_only_exchanged_estimates_for_its_direction_and_score(self):
        joint = {0:(self.h,self.e)}
        def processing(local):
            unit = directions(local,self.e,self.s,self.p,joint,.2,.1,Precoders(),self.price)
            return unit, amplitudes(unit,local,self.e,self.s,joint,.2,Precoders(),self.price)
        u,amp = processing(self.h)
        h = self.h.copy()
        h[0] *= 10
        v,_ = processing(h)
        np.testing.assert_array_equal(u[0],v[0])
        np.testing.assert_allclose(np.sum(abs(u*amp)**2,axis=(0,2)),.2,atol=1e-14)
        np.testing.assert_array_equal(amp[~self.s],0)
        # Holding all directions fixed isolates the branch scoring operation.
        np.testing.assert_array_equal(amplitudes(u,h,self.e,self.s,joint,.2,Precoders(),self.price),amp)

    def test_signal_order_quantization_and_cost(self):
        w = StudyWindow('main',87501,20,30,Radio())
        try:
            update = PriceUpdate(Precoders())
            r = w.radio
            update.announce(r,w.c._radio_report)
            self.assertEqual(update.bits, 30 * 76 * 8)
            t,codes = update.pending
            self.assertGreater(t, r.latency + r.processing)
            update.apply(t-1e-6)
            self.assertIsNone(update.price)
            update.apply(t)
            np.testing.assert_allclose(update.price, np.exp2(-codes.astype(float)/256))
            self.assertEqual(codes.dtype,np.int16)
            with self.assertRaises(ValueError):
                exposure_codes(np.zeros((2,2)),0,.1)
        finally:
            w.close()

    def test_native_path_parity_and_exact_twin(self):
        a = Window('main',87501,20,speed=30)
        b = StudyWindow('main',87501,20,30,NATIVE)
        c = StudyWindow('main',87501,20,30,Radio())
        self.addCleanup(a.close)
        self.addCleanup(b.close)
        self.addCleanup(c.close)
        for t in range(2):
            act = rule(a.c,'greedy')
            ra,_,la = a.advance(act,10)
            rb,lb = b.step(act)
            np.testing.assert_array_equal(ra,rb)
            np.testing.assert_array_equal(la,lb)
            twin = c.fork()
            self.addCleanup(twin.close)
            updated = c.step(act)
            paired = twin.step(act)
            for x,y in zip(updated,paired):
                np.testing.assert_array_equal(x,y)
            self.assertEqual(a.scenario(),b.scenario())
            self.assertEqual(c.scenario(),twin.scenario())
            self.assertEqual(c.scenario(),a.scenario())
        self.assertEqual(c.side_bits,30*(2*76+17)*8)
        self.assertEqual(b.side_bits,0)
        self.assertLessEqual(c.peaks[0],.200001)
        self.assertLessEqual(c.peaks[1],4)
        self.assertLessEqual(c.peaks[2],1.000001)
        self.assertLessEqual(c.peaks[3],1.000001)
        self.assertLessEqual(c.peaks[4],.001)
