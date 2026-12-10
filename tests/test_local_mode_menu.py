import unittest
import numpy as np

from scripts.evaluate_sparse_focal_reranking import local_menu


class LocalModeMenuTests(unittest.TestCase):
    def test_competing_users_share_primary_and_cover_nine_modes(self):
        ranks=np.array([[2,0],[0,1],[2,3],[4,5]])
        modes=np.array([0,0,0,0,1,1,1,1,2])
        initial=np.array([4,2,8,1])
        logits=np.tile(np.arange(9),(4,1))
        menu,default=local_menu(initial,logits,ranks,0,modes,True)
        np.testing.assert_array_equal(menu[default],initial)
        np.testing.assert_array_equal(menu[:,[1,3]],np.tile(initial[[1,3]],(9,1)))
        self.assertEqual(len(set(zip(modes[menu[:,0]],modes[menu[:,2]]))),9)
        self.assertEqual(set(menu[:,0]),{4,3,8})
        single,default=local_menu(initial,logits,ranks,0,modes,False)
        np.testing.assert_array_equal(single[default],initial)
        np.testing.assert_array_equal(single[:,0],np.arange(9))
