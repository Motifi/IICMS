import unittest

import numpy as np
import torch

from scripts import nc_switch_mappo as study
from scripts.nc_switch_data import menu


class NCSwitchMAPPOTest(unittest.TestCase):
    def test_nomination_and_deployment_use_identical_mask_and_log_probability(self):
        torch.set_num_threads(1)
        env, reports = study.scene(520835)
        try:
            core = env.env
            req, cap = core._rate_req_mbps, core.backhaul_caps / 1e6
            names = core.action_names
            nc = names.index('NC')
            profiles, labels = menu(reports, req, cap, names)
            inputs = study.actor_inputs(reports, req, cap)
            np.testing.assert_array_equal(inputs.reshape(reports.shape)[...,11:],reports[...,11:])
            for count in (0,1,3,6,12):
                allowed = study.eligibility(profiles,labels,count,nc,len(names))
                self.assertEqual((allowed.sum(-1)>1).sum(), count)
                self.assertTrue(allowed[:,nc].all())
            allowed = study.eligibility(profiles,labels,3,nc,len(names))
            for backbone in study.REG['architectures']:
                args, space, policy = study.build(backbone,137,env,torch.device('cpu'))
                self.assertEqual(space.n,9)
                state = np.zeros((30,args.recurrent_N,args.hidden_size),dtype=np.float32)
                masks = np.ones((30,1),dtype=np.float32)
                action, logp, _ = policy.actor(inputs,state,masks,allowed)
                evaluated,_ = policy.actor.evaluate_actions(inputs,state,action,masks,allowed)
                torch.testing.assert_close(evaluated,logp)
                self.assertTrue(allowed[np.arange(30),action.detach().numpy().ravel()].all())
                forced = allowed.sum(-1)==1
                torch.testing.assert_close(logp[forced],torch.zeros_like(logp[forced]))
        finally:
            env.close()

    def test_actor_scales_only_reported_load_and_observed_delivery(self):
        obs = np.zeros((1,4,16),dtype=np.float32)
        obs[...,0] = .25
        obs[...,1:6] = .7
        obs[...,6:11] = .5
        obs[...,11:] = [1,2,3,4,0]
        cap = np.array([100,200,400,250])
        before = obs.copy()
        x = study.actor_inputs(obs,[.25],cap).reshape(obs.shape)
        np.testing.assert_array_equal(before,obs)
        np.testing.assert_allclose(x[0,-1,0],np.log1p(100))
        np.testing.assert_allclose(x[0,-1,6:11],[.5,.25,.125,.2,0])
