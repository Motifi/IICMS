import unittest
from types import SimpleNamespace
import numpy as np
from scripts.paper_feedback_channel import nc_projection_scale,apply_scale,condition_on_previous_pilot


class FeedbackChannelTests(unittest.TestCase):
    def test_pilot_retention_keeps_innovation_and_separates_direction_from_norm(self):
        est=np.array([1j,0j,1+0j,0j]).reshape(2,1,1,2)
        past=np.array([0j,2j]).reshape(1,1,2)
        actual=.5*est+3
        retained=np.array([True,False]).reshape(2,1,1)
        for norm_only in (True,False):
            new,tx=condition_on_previous_pilot(est,actual,past,retained,np.array([.25]),norm_only=norm_only)
            np.testing.assert_array_equal(new[0,0,0],[2j,0j] if norm_only else [0j,2j])
            np.testing.assert_array_equal(new[1],est[1])
            np.testing.assert_allclose(tx-.5*new,actual-.5*est)

    def test_only_leakage_from_single_nc_beam_updates_nonserved_links(self):
        serving=np.array([[1,1,0],[0,1,0],[0,0,1]],bool)
        gain=np.ones((3,3))
        metrics=dict(served_by_ap=serving,applied_mode=np.array([2,2,1]),ap_power=np.ones(3),
                     ap_interference=np.full((3,3),5.),csi_age_ms=np.ones(3),rho2=np.ones(3))
        report=SimpleNamespace(gain=gain,metrics=metrics)
        scale=nc_projection_scale(report,gain,4,.5,1.,16)
        expected=np.ones((3,3))
        expected[1:,0]=np.sqrt(2.)
        np.testing.assert_allclose(scale,expected)
        metrics["rho2"][:]=0
        np.testing.assert_array_equal(nc_projection_scale(report,gain,4,.5,1.,16),np.ones((3,3)))

    def test_shared_innovation_is_unchanged(self):
        est=np.ones((2,3,4,2),dtype=complex)*(1+2j)
        rho2=np.array([1.,.25,0.])
        rho=np.sqrt(rho2)[None,:,None,None]
        actual=rho*est+3j
        first,second=apply_scale(est,actual,np.full((3,4),1.4),rho2)
        np.testing.assert_allclose(second-rho*first,actual-rho*est)
