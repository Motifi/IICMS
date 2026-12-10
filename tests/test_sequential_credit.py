import unittest
import numpy as np
from scripts.train_sequential_credit import branches
from scripts.probe_sequential_ppo_actor import decode


class SequentialCreditTests(unittest.TestCase):
    def test_power_context_excludes_own_stream_and_preserves_zero_adapter(self):
        order=np.array([[0,1],[1,0],[1,0]])
        serve=np.array([[[1,0],[0,1],[0,1]],[[1,1],[1,1],[1,1]]],bool)
        menu=(None,serve,np.zeros_like(serve))
        ap=np.ones((3,2,5))
        base=np.tile([1.,0.],(3,1))
        peer=np.zeros((8,2))
        args=(menu,order,ap,0,[0,1,2],base,peer)
        ordinary=branches(*args,np.zeros((8,2)),focal=[0])
        powered=branches(*args,np.zeros((12,2)),focal=[0])
        np.testing.assert_array_equal(powered[0],ordinary[0])
        np.testing.assert_array_equal(powered[2],ordinary[2])
        np.testing.assert_allclose(powered[1][0,-4:],[1,1/3,0,1/6])
        np.testing.assert_allclose(powered[1][1,-4:],[1/2,1/2,1/2,1/2])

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
        forced,_,_=branches(menu,order,ap,0,seq,base,peer,adapter,focal=[0,2])
        np.testing.assert_array_equal(forced[1],expected)
        np.testing.assert_array_equal(forced[3],expected)
        self.assertEqual(forced[2,2],1)
        self.assertEqual(forced[4,0],expected[0])
        profiles,_,_=branches(menu,order,ap,0,seq,base,peer,adapter,np.full(3,.5),[0,2])
        np.testing.assert_array_equal(profiles[1],profiles[0])
        self.assertEqual(profiles[2,2],1)
        self.assertEqual(profiles[4,0],profiles[0,0])
        self.assertEqual(profiles[4,2],1)

    def test_centered_action_scores_remove_only_common_intercepts(self):
        import torch
        from scripts.train_sequential_credit import centered_score
        model = torch.nn.Linear(2, 3, dtype=torch.float64)
        obs = torch.tensor([[2., 1.], [0., 3.]], dtype=torch.float64)
        bank = torch.tensor([[1., 2.], [3., 4.], [2., 2.]], dtype=torch.float64)
        before = centered_score(model, obs, bank)
        with torch.no_grad():
            model.bias.add_(torch.tensor([5., -8., 20.]))
        after = centered_score(model, obs, bank)
        torch.testing.assert_close(before, after)
        after.square().sum().backward()
        torch.testing.assert_close(model.bias.grad, torch.zeros_like(model.bias.grad))
        self.assertGreater(model.weight.grad.norm().item(), 0)
