import unittest
import numpy as np
from scripts.train_sequential_credit import branches
from scripts.probe_sequential_ppo_actor import decode


class SequentialCreditTests(unittest.TestCase):
    def test_forced_actions_change_only_their_suffix(self):
        order=np.array([[0,1],[1,0],[1,0]])
        serve=np.array([[[1,0],[0,1],[0,1]],[[1,1],[1,1],[1,1]]],bool)
        menu=(None,serve,np.zeros_like(serve))
        ap=np.ones((3,2,5))
        base=np.tile([1.,0.],(3,1))
        peer=np.zeros((8,2))
        peer[0,1]=30
        seq=[0,2,1]
        adapter=np.zeros((8,2))
        expected,_=decode(menu,order,ap,0,seq,base_score=base,context_weights=peer)
        greedy,_,_=branches(menu,order,ap,0,seq,base,peer,adapter)
        np.testing.assert_array_equal(greedy[0],expected)
        profiles,_,_=branches(menu,order,ap,0,seq,base,peer,adapter,np.full(3,.5),[0,2])
        np.testing.assert_array_equal(profiles[1],profiles[0])
        self.assertEqual(profiles[2,2],1)
        self.assertEqual(profiles[4,0],profiles[0,0])
        self.assertEqual(profiles[4,2],1)
