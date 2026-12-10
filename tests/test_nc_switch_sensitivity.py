import unittest
import numpy as np
from scripts.nc_switch_sensitivity import FIELDS,diagnostics

class SensitivityChecks(unittest.TestCase):
    def classify(self,air,rate,req,cap,gain):
        return dict(zip(FIELDS,diagnostics(np.array(air),np.array(rate),np.ones((2,1),bool),
                   np.array([cap]),np.array(req),np.array(gain).reshape(2,1),1.,1.,1e6)))

    def test_disjoint_failure_causes_and_throttle(self):
        d=self.classify([3.,.1],[2.,.08],[1.,.5],3,[4.,4.])
        self.assertEqual((d['air_fail'],d['projection_only'],d['pass_all']),(True,False,False))
        d=self.classify([2.,2.],[.75,.75],[1.,1.],1.5,[4.,4.])
        self.assertEqual((d['air_fail'],d['projection_only'],d['pass_all']),(False,True,False))
        self.assertTrue(d['limited_slot'] and d['cap_floor_impossible'])
        d=self.classify([4.,4.],[2.,2.],[1.,1.],4.,[4.,4.])
        self.assertTrue(d['limited_slot'] and d['pass_all'])
        self.assertFalse(d['cap_floor_impossible'])

    def test_optimistic_mandatory_power_accounts_for_other_ues(self):
        d=self.classify([.5,.5],[.5,.5],[1.,1.],100.,[1.5,1.5])
        self.assertTrue(d['power_floor_impossible'])
        d=self.classify([.5,.5],[.5,.5],[1.,1.],100.,[3.,3.])
        self.assertFalse(d['power_floor_impossible'])
