import unittest
import numpy as np
from scripts.fit_qos_physics import BASE, inputs, membership, score_components, single_actions
from scripts.qos_candidate_radio import ap_weakest_ratio


class PhysicsCandidatesTest(unittest.TestCase):
    def setUp(self):
        self.obs=np.zeros((3,4,16))
        ids=[[1,5,2,3,6],[2,4,6,1,5],[4,3,1,5,2]]
        self.obs[:,:,11:]=np.array(ids)[:,None]
        self.obs[:,:,1:6]=np.array(ids)[:,None]/10
        self.obs[:,:,6:11]=np.array(ids)[:,None]/15
        self.obs[:,:,0]=.1
        self.req=np.ones(3)
        self.cap=np.arange(7)+100
        self.joint=single_actions(3,1)

    def test_permuted_old_slots_still_align_by_identity(self):
        order=[3,1,2,4,0]
        reordered=self.obs.copy()
        for start in [1,6,11]:
            reordered[:,:3,start:start+5]=self.obs[:,:3,start:start+5][...,order]
        ref=inputs(self.obs,self.req,self.cap,self.joint,True)
        obs=inputs(reordered,self.req,self.cap,self.joint,True)
        for old,new in zip(ref,obs):
            np.testing.assert_allclose(old,new)

    def test_current_features_ignore_all_older_frames(self):
        obs=self.obs.copy()
        obs[:,:3]=0
        ref=inputs(self.obs,self.req,self.cap,self.joint,False)
        got=inputs(obs,self.req,self.cap,self.joint,False)
        for old,new in zip(ref,got):
            np.testing.assert_equal(old,new)
        altered=inputs(obs,self.req,self.cap,self.joint,True)
        self.assertFalse(np.array_equal(got[0],altered[0]))
        joint=single_actions(3,1,[0,8,1])
        self.assertTrue((joint[:,0]==0).all() and (joint[:,2]==1).all())
        _,_,_,serving,protect=membership(obs[:,-1],self.cap,joint)
        self.assertTrue(serving[BASE,1,1] and protect[BASE,1,3] and not serving[BASE,1,3])

    def test_perfect_labels_reconstruct_physical_choice(self):
        _,_,_,serving,_=membership(self.obs[:,-1],self.cap,self.joint)
        air=np.arange(27).reshape(9,3)/4
        offered=(air[...,None]*serving).sum(1)
        caps=np.array([4,2.5,7,8,5,2,10])
        m,total,choice=score_components(air,air,offered,offered,serving,self.req,caps)
        np.testing.assert_allclose(m,ap_weakest_ratio(air,serving,self.req,caps))
        self.assertEqual(choice,np.where(m>=1,total,-np.inf).argmax())


class TemporalHeadTest(unittest.TestCase):
    def test_last_frame_reads_observed_history_and_preserves_batch_axes(self):
        import torch
        from scripts.fit_qos_physics import TemporalHead
        torch.manual_seed(452)
        net=TemporalHead(7)
        data=torch.randn(2,3,4,7,requires_grad=True)
        y=net(data)
        self.assertEqual(y.shape,(2,3,2))
        y.sum().backward()
        self.assertTrue((data.grad.abs().sum(dim=(0,1,3))>0).all())

    def test_aligned_sequences_hold_explicit_frames(self):
        fixture=PhysicsCandidatesTest()
        fixture.setUp()
        fixture.obs[:,0,0]=.3
        u,a,_,_=inputs(fixture.obs,fixture.req,fixture.cap,fixture.joint,'attention')
        self.assertEqual(u.shape,(9,3,4,43))
        self.assertEqual(a.shape,(9,7,4,7))
        np.testing.assert_allclose(u[0,0,:,0],np.log1p([30,10,10,10]),rtol=1e-6)
        before=fixture.obs.copy()
        for j in [1,6,11]:
            before[:,0,j:j+5]=fixture.obs[:,0,j:j+5][:,::-1]
        v,b,_,_=inputs(before,fixture.req,fixture.cap,fixture.joint,'attention')
        np.testing.assert_allclose(u,v)
        np.testing.assert_allclose(a,b)
