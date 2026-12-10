import unittest
import numpy as np
from scripts.probe_joint_switches import switches


class JointSwitchTests(unittest.TestCase):
    def test_union_of_anchor_and_proposed_ap_sets(self):
        order=np.array([[0,1],[2,1],[3,4],[4,3]])
        scores=np.array([[0.,4.],[0.,3.],[0.,2.],[1.,1.]])
        for sizes in ([1,2],[2,1]):
            independent,top,n=switches(scores,0,order,sizes)
            np.testing.assert_array_equal(independent,[1,0,1,0])
            np.testing.assert_array_equal(top,[1,1,0,0])
            self.assertEqual(n,3)
    def test_zero_and_tied_margins(self):
        order=np.array([[0],[0]])
        for scores,expected in (([[0,0],[1,0]],[0,0]),([[0,2],[0,2]],[1,0])):
            independent,top,_=switches(np.asarray(scores),0,order,[1,1])
            np.testing.assert_array_equal(top,expected)
            np.testing.assert_array_equal(independent,expected)
