import unittest
from types import SimpleNamespace
import numpy as np
from envs.physical_downlink import Schedule
from envs.paper_downlink import paper_beams
from scripts.nc_switch_equivalence import signature,build_schedules,score,evaluate,NAMED


class GeometryCertificate(unittest.TestCase):
    def setUp(self):
        self.names=list(NAMED)
        self.order=np.array([[0,2,3,4,1],[1,4,3,2,0],[2,0,3,4,1],[0,3,1,4,2]])
        self.radio=SimpleNamespace(power=.15,noise=.1,bandwidth=20e6,capacity=np.arange(10,15)*1e6,
                                   params=SimpleNamespace(paper_xi=1.1))

    def test_single_cb_sizes_identical_but_nc_may_differ(self):
        # UE 3 shares UE 0's primary, leading to a nonempty Gram neighbor even on an NC background.
        actions=np.zeros((5,4),int);actions[:,0]=np.arange(5)
        s=build_schedules(self.order,actions,self.names,5)
        self.assertEqual(len({signature(k) for k in s[1:]}),1)
        self.assertNotEqual(signature(s[0]),signature(s[1]))
        rng=np.random.default_rng(345)
        for _ in range(15):
            estimate=rng.normal(size=(4,5,4))+1j*rng.normal(size=(4,5,4))
            actual=rng.normal(size=(4,5,4))+1j*rng.normal(size=(4,5,4))
            for sch in s[2:]:
                for x,y in zip(score(s[1],estimate,actual,self.radio),score(sch,estimate,actual,self.radio)):
                    np.testing.assert_array_equal(x,y)

    def test_empty_cb_neighbors_equivalent_and_mutual_coupling_changes_neighbors(self):
        order=self.order[:2]
        a=np.array([[0,0],[1,0],[4,0],[1,1],[4,4]])
        s=build_schedules(order,a,self.names,5)
        self.assertEqual(signature(s[0]),signature(s[1]))
        self.assertEqual(signature(s[1]),signature(s[2]))
        self.assertEqual(signature(s[1]),signature(s[3]))
        self.assertNotEqual(signature(s[3]),signature(s[4]))
        h=np.ones((2,5,2),complex);h[1,:,-1]=1j
        np.testing.assert_allclose(paper_beams(h,s[0],1,.3),paper_beams(h,s[1],1,.3),rtol=1e-14,atol=1e-14)
        self.assertFalse(np.allclose(paper_beams(h,s[3],1,.3),paper_beams(h,s[4],1,.3)))

    def test_serving_identity_required_and_cache_not_shared_between_channels(self):
        a=np.zeros((3,4),int);a[:,0]=[0,5,6]
        schedules=build_schedules(self.order,a,self.names,5)
        self.assertEqual(len(set(map(signature,schedules))),3)
        rng=np.random.default_rng(321)
        h=rng.normal(size=(4,5,2))+1j*rng.normal(size=(4,5,2))
        out,count=evaluate(a,self.order,self.names,self.radio,h,h)
        self.assertEqual(count,3)
        other,_=evaluate(a,self.order,self.names,self.radio,h,h*.2)
        self.assertFalse(np.array_equal(out[0],other[0]))
        for x,y in zip(other,evaluate(a,self.order,self.names,self.radio,h,h*.2,False)[0]):
            np.testing.assert_allclose(x,y)
