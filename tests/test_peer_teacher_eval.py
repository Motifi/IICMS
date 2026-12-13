import unittest
import numpy as np
import torch

from scripts.peer_control import Window, baseline
from scripts.peer_teacher_eval import corrected


class TeacherDeploymentTest(unittest.TestCase):
    def test_respects_native_action_ids_and_uses_strict_margin(self):
        env = Window('main',86004,10)
        self.addCleanup(env.close)
        core = env.c
        ref = baseline(core,'greedy')
        candidates = torch.tensor([8,4,0,1])
        gains = torch.ones(30,4)
        gains[::2,1] = 1.25
        state = env.scenario()
        result = corrected(core,lambda x:gains,candidates,1.)
        np.testing.assert_array_equal(result[::2],4)
        np.testing.assert_array_equal(result[1::2],ref[1::2])
        self.assertEqual(state,env.scenario())
        with self.assertRaises(ValueError):
            corrected(core,lambda x:gains[:,1:],candidates,1.)
        gains[0,0] = float('nan')
        with self.assertRaises(ValueError):
            corrected(core,lambda x:gains,candidates,1.)
