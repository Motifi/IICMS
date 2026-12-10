import unittest
from types import SimpleNamespace
import numpy as np
from scripts.nc_switch_window import bridge_prob,integrate
from envs.physical_downlink import Schedule

class WindowChecks(unittest.TestCase):
    def test_bridge_matches_matrix_powers_and_native_endpoint(self):
        z=4
        hold=.9**(1/8)
        T=hold*np.eye(z)+(1-hold)/z
        np.testing.assert_allclose(np.linalg.matrix_power(T,8),.9*np.eye(z)+.1/z)
        for t in range(1,8):
            for a in range(z):
                for b in range(z):
                    prob=bridge_prob(np.array(a),np.array(b),z,hold,t)
                    expected=T[a]*np.linalg.matrix_power(T,t)[:,b]/np.linalg.matrix_power(T,t+1)[a,b]
                    np.testing.assert_allclose(prob,expected)

    def test_per_block_front_haul_settlement_precedes_averaging(self):
        radio=SimpleNamespace(power=1.,noise=1.,bandwidth=1e6,capacity=np.array([4e6]),params=SimpleNamespace(paper_xi=1))
        schedule=Schedule.from_clusters(np.array([2]),[np.array([0])],1)
        h=np.array([[[np.sqrt(1023.)+0j]]]);zero=np.zeros_like(h)
        values,frac=integrate(radio,schedule,[(h,h),(h,zero)])
        self.assertAlmostEqual(values[4].item()/1e6,5)
        self.assertAlmostEqual(values[5].item()/1e6,2)
        self.assertAlmostEqual(frac,.5)
        self.assertGreater(min(radio.capacity[0],values[4].item()),values[5].item())
