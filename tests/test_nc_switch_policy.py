import unittest
import numpy as np
import torch
from scripts.nc_switch_data import menu
from scripts.nc_switch_policy import METHODS, CandidateModel, candidate_features, choose, read_split


class TestNCSwitchPolicy(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(43)
        self.obs=rng.random((30,4,16))
        for u in range(30):
            for t in range(4):
                self.obs[u,t,11:]=rng.choice(np.arange(1,31),5,replace=False)
        self.req=np.linspace(.1,.5,30)
        self.cap=np.linspace(150.,300.,30)
        self.names=[f'{m}_L{n}' for m in ('JT','CB') for n in range(2,6)]+['NC']
        self.actions=menu(self.obs,self.req,self.cap,self.names)[0]

    def features(self,obs,cap):
        return candidate_features(obs,self.req,cap,self.actions,self.names)

    def test_ap_reindex_and_history_rank_permutations(self):
        expected=self.features(self.obs,self.cap)
        remapped=self.obs.copy()
        remapped[...,11:]=31-remapped[...,11:]
        np.testing.assert_allclose(self.features(remapped,self.cap[::-1]),expected,atol=1e-6)
        shuffled=self.obs.copy()
        for offset in (1,6,11):
            shuffled[:,:3,offset:offset+5]=self.obs[:,:3,offset:offset+5][...,::-1]
        np.testing.assert_array_equal(self.features(shuffled,self.cap),expected)

    def test_equal_capacity_current_model_cannot_read_past(self):
        x=torch.from_numpy(self.features(self.obs,self.cap))
        models=[CandidateModel(m,x.shape[-1]).eval() for m in METHODS]
        self.assertEqual({sum(p.numel() for p in model.parameters()) for model in models},{6076})
        other=x.clone()
        other[:,:,:-1]+=50
        with torch.no_grad():
            torch.testing.assert_close(models[0](x),models[0](other))
            self.assertEqual(models[2](x).shape,(1,12,4))

    def test_frozen_gate_and_panel_boundary(self):
        predictions=np.zeros((1,12,4))
        predictions[0,2]=[3,-.5,0,.1]
        predictions[0,3]=[2,1,0,.1]
        self.assertEqual(choose(predictions,.4)[0],3)
        self.assertEqual(choose(predictions,0.)[0],0)
        with self.assertRaises(ValueError):
            read_split('test')
