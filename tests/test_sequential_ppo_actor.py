import unittest
import numpy as np
from scripts.probe_sequential_ppo_actor import decode


class SequentialActorTests(unittest.TestCase):
    def test_unprocessed_actions_do_not_affect_prefix(self):
        order=np.array([[0,1],[1,0],[1,0]])
        serve=np.array([[[1,0],[0,1],[0,1]],[[1,1],[1,1],[1,1]]],bool)
        menu=(None,serve,np.zeros_like(serve))
        ap=np.ones((3,2,5))
        seq=[0,2,1]
        _,ctx=decode(menu,order,ap,0,seq,teacher=[1,0,0])
        _,changed=decode(menu,order,ap,0,seq,teacher=[1,1,0])
        np.testing.assert_array_equal(ctx,changed)
        np.testing.assert_array_equal(ctx[0],np.zeros(8))
        np.testing.assert_array_equal(ctx[2,:2],[1,0])
        _,ablated=decode(menu,order,ap,0,seq,teacher=[1,0,0],update=False)
        np.testing.assert_array_equal(ablated,np.zeros_like(ctx))

    def test_centering_and_deployment_repeat_the_same_frame(self):
        import torch
        from scripts.probe_sequential_ppo_actor import RepeatCurrentFrame, repeat_latest
        from utils.paper_observation import FRAME
        raw = np.arange(3 * 4 * FRAME, dtype=np.float32).reshape(3, -1)
        np.testing.assert_array_equal(RepeatCurrentFrame()(torch.from_numpy(raw)).numpy(), repeat_latest(raw))
