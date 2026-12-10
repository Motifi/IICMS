import unittest
from types import SimpleNamespace
import numpy as np
from scripts.nc_switch_data import menu, labelled, MENU_NAMES
from envs.physical_downlink import Schedule


class NCSwitchTests(unittest.TestCase):
    def setUp(self):
        self.names=['NC','CB_L2','CB_L3','CB_L4','CB_L5','JT_L2','JT_L3','JT_L4','JT_L5']
        self.x=np.zeros((30,4,16))
        self.x[:,-1,0]=np.linspace(.01,.3,30)
        self.x[:,-1,11:]=1+(np.arange(30)[:,None]+np.arange(5)[None,:])%15
        self.req=np.ones(30)
        self.cap=np.full(15,200.)

    def test_shapes_budget_and_identities(self):
        a,n=menu(self.x,self.req,self.cap,self.names)
        self.assertEqual(tuple(n),MENU_NAMES)
        np.testing.assert_array_equal(np.count_nonzero(a!=0,axis=1),[0,1,3,6,12,1,3,6,12,1,1,1])
        self.assertEqual(a[9,0],1)
        self.assertEqual(a[10,0],5)

    def test_history_does_not_change_menu(self):
        expected=menu(self.x,self.req,self.cap,self.names)[0]
        self.x[:,:-1]=np.nan
        np.testing.assert_equal(expected,menu(self.x,self.req,self.cap,self.names)[0])
        # Reorder the AP labels and capacities together. This does not change UE choices.
        self.x[:,-1,11:]=16-self.x[:,-1,11:]
        np.testing.assert_equal(expected,menu(self.x,self.req,self.cap[::-1],self.names)[0])

    def test_current_capacity_pressure_can_change_strong_rank(self):
        self.x[:,-1,0]=.1
        self.x[:,-1,6]=1.
        a,_=menu(self.x,self.req,self.cap,self.names)
        ue=np.flatnonzero(a[1])[0]
        self.cap[int(self.x[ue,-1,11])-1]=1.
        b,_=menu(self.x,self.req,self.cap,self.names)
        self.assertFalse(np.array_equal(a[1],b[1]))

    def test_same_channel_identity_with_active_cap(self):
        rng=np.random.default_rng(6)
        h=rng.normal(size=(3,6,2))+1j*rng.normal(size=(3,6,2))
        cap=np.full(6,1e6)
        radio=SimpleNamespace(power=1.,noise=.05,bandwidth=2e6,capacity=cap,params=SimpleNamespace(paper_xi=1.))
        core=SimpleNamespace(backhaul_caps=cap,_rate_req_mbps=np.ones(3)*.12,_radio=radio,paper_parameters=radio.params)
        schedules=[Schedule.from_clusters(np.array([0,1,2]),[[0,1],[1,2],[1]],6)]
        values,rates,air,error=labelled(core,schedules,h,h)
        self.assertLess(error,1e-12)
        self.assertTrue(values['ap_limited'][0])
        self.assertTrue((rates<=air).all())
        self.assertLessEqual(values['max_ap_excess_mbps'][0],1e-8)
