import unittest
import numpy as np
from scripts.nc_switch_control_cost import charge
from envs.paper_downlink import feasible_rates

class RequestChargeTests(unittest.TestCase):
    def test_bidirectional_control_uses_target_shared_capacity(self):
        S=np.array([[1,0],[0,1]],bool);P=np.array([[0,1],[0,0]],bool)
        cap=np.array([1000.,1000.]);air=np.array([1000.,1000.])
        rate,_,_,_,load,dl,ul,excess=charge(air,S,P,cap,1.,.5,(32,16))
        np.testing.assert_array_equal(dl,[0,512])
        np.testing.assert_array_equal(ul,[0,256])
        np.testing.assert_array_equal(rate,[1000,232])
        np.testing.assert_array_equal(load+dl+ul,cap)
        self.assertTrue((excess<=0).all())

    def test_zero_cost_reproduces_projection_and_oversized_control_fails(self):
        S=np.array([[1,1],[0,1]],bool);P=np.array([[0,0],[1,0]],bool)
        cap=np.array([1000.,800.]);air=np.array([720.,585.])
        actual=charge(air,S,P,cap,1.1,.5,(0,0))[0]
        np.testing.assert_equal(actual,feasible_rates(air,S,cap,1.1)[0])
        with self.assertRaises(ValueError):charge(air,S,P,cap,1.1,.5,(1000,1000))

    def test_idle_requested_ap_cannot_tax_unrelated_stream(self):
        S=np.array([[1,0],[1,0]],bool);P=np.array([[0,1],[0,1]],bool)
        rate,_,_,_,_,dl,ul,_=charge(np.array([4.,4.]),S,P,np.array([8.,3000.]),1.,.5,(32,16))
        np.testing.assert_equal(rate,[4,4]);np.testing.assert_equal(dl+ul,[0,1536])
