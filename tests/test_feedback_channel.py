import unittest
from types import SimpleNamespace
import numpy as np
from scripts.paper_feedback_channel import nc_projection_scale,apply_scale


class FeedbackChannelTests(unittest.TestCase):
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
