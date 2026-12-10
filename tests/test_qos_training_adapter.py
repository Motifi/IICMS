import unittest
import numpy as np
import torch
from scripts.train_qos_mappo import QoSEnv, settings, settlement
from algorithms.algorithm.rMAPPOPolicy import RMAPPOPolicy


class TestQoSTrainingAdapter(unittest.TestCase):
    def test_backbones_use_same_data_and_critic_and_nine_actions(self):
        sizes=[]
        for name in ('track_mlp','transformer'):
            args,tol=settings(name,551337,200)
            env=QoSEnv(args,None,tol)
            args.joint_num_actions=len(env.joint_action_names)
            args.joint_valid_action_indices=env.joint_action_indices
            policy=RMAPPOPolicy(args,env.observation_space[0],env.share_observation_space[0],
                                env.action_space[0],device=torch.device('cpu'))
            self.assertEqual(env.reset().shape,(30,64))
            self.assertEqual(args.joint_num_actions,9)
            self.assertEqual(policy.actor.base.track_transformer is not None,name=='transformer')
            sizes.append([(k,tuple(v.shape)) for k,v in policy.critic.named_parameters()])
            env.close()
        self.assertEqual(*sizes)

    def test_hard_feasibility_both_limits(self):
        def check(rates,capacity):
            bps=np.array(rates)*1e6
            return settlement(dict(rate=bps,rate_pre=bps,served_by_ap=np.ones((2,1))),np.ones(2),
                              np.array([capacity]),1.,1e-8)
        valid=check([1,4],5)
        ue_failure=check([.999,90],100)
        ap_failure=check([2,4],5)
        self.assertEqual((valid['feasible'],ue_failure['failed_ues'],ap_failure['overloaded_aps']),(1,1,1))
        self.assertLess(max(ue_failure['reward'],ap_failure['reward']),valid['reward'])
