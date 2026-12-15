"""Offline teacher, numerics and the fast student policy."""
import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch

from scripts.peer_control import digest
from scripts.wcl_data import context
from scripts.wcl_distill import Policy
from scripts.wcl_predict import ReportSpeed
from scripts.wcl_student import inputs, Student
from scripts.wcl_teacher import Batch
from scripts.wcl_value import State
from scripts.wcl_window import StudyWindow, Radio


class SearchLabels(unittest.TestCase):
    def setUp(self):
        self.w = StudyWindow('main',87520,20,30,Radio())
        self.addCleanup(self.w.close)
        self.obs = context(self.w.c,ReportSpeed())

    def test_small_external_interference_survives_large_primary(self):
        self.obs['gain'] = np.eye(30)*1.e12 + np.full((30,30),.012)
        s = State(self.obs)
        a = np.full(30,8)
        f = s.features(a)
        np.testing.assert_allclose(np.expm1(f[0,:,13]),25*.012,atol=1e-6)

    def test_batch_of_states_and_joint_trials_matches_cpu(self):
        other = dict(self.obs, speed=30., gain=self.obs['gain']*1.7)
        obs = {k:np.stack([self.obs[k],other[k]]) for k in self.obs}
        state = State(obs)
        a = np.random.default_rng(1).integers(9,size=(2,11,30))
        actual = Batch(state,'cpu').features(torch.as_tensor(a))
        expect = np.stack([State(self.obs).features(a[0]),State(other).features(a[1])])
        np.testing.assert_allclose(actual.numpy(),expect,atol=3e-5,rtol=1.e-5)

    def test_labels_optimize_simple_joint_preference(self):
        b = Batch(State(self.obs),'cpu')
        # Preference for large L under CB. JT has higher friendly links
        # but no advantage under this intentionally simple surrogate.
        def utility(x):
            return x[...,4]-2*x[...,3]
        a,delta = b.label(utility,[0,1,4,7,8],3)
        np.testing.assert_array_equal(a.numpy(),7)
        self.assertEqual(delta.amax().item(),0.)

    def test_numpy_export_and_input_permutation(self):
        torch.manual_seed(27)
        x,idx = inputs(State(self.obs))
        x = x.clip(-6.,6.)
        perm = np.random.default_rng(213).permutation(30)
        sizes = []
        with tempfile.TemporaryDirectory() as folder:
            for kind in ('graph','dense'):
                net = Policy(kind,6).eval()
                sizes.append(sum(w.numel() for w in net.parameters()))
                ref = net(torch.tensor(x),torch.tensor(idx)).detach().numpy()
                params = dict(mean=np.zeros(x.shape[-1],'f'),std=np.ones(x.shape[-1],'f'),
                              choices=np.array([0,1,4,5,7,8]),taps=64)
                for k,layer in net.layers.items():
                    params[k+'_w'] = layer.weight.detach().numpy().T
                    params[k+'_b'] = layer.bias.detach().numpy()
                path = Path(folder)/f'{kind}.npz'
                np.savez(path,**params)
                actor = Student(path,digest(path))
                np.testing.assert_allclose(actor.logits(x[0],idx[0]),ref[0],atol=1e-6)
                np.testing.assert_allclose(actor.logits(x[0,perm],idx[0,perm]),ref[0,perm],atol=1e-6)
                with self.assertRaises(ValueError):
                    Student(path,'changed')
        self.assertLess(max(sizes)/min(sizes),1.05)
