import unittest
from types import SimpleNamespace
import numpy as np
from scripts.probe_link_feedback_credit import feedback,features
from scripts.diagnose_sequential_credit_ranking import select_with_default


class FeedbackCreditTests(unittest.TestCase):
    def test_policy_keeps_current_focal_action_on_numeric_tie(self):
        scores=np.array([[2.,2.+1e-9,0.],[1.,2.,3.]])
        np.testing.assert_array_equal(select_with_default(scores,np.array([0,1])),[0,2])

    def test_unavailable_and_future_measurements(self):
        report=SimpleNamespace(ready_at=0.,metrics={})
        core=SimpleNamespace(_radio_report=report,_radio=SimpleNamespace(time=0.,noise=1.),agent_num=3)
        np.testing.assert_array_equal(feedback(core),np.zeros((3,9)))
        report.ready_at=.5
        with self.assertRaises(ValueError):
            feedback(core)

    def test_history_ablation_uses_latest_measurement(self):
        x=np.array([[2.],[3.]])
        h=np.arange(16).reshape(2,4,2)
        np.testing.assert_array_equal(features(x,h,0),x)
        np.testing.assert_array_equal(features(x,h,1)[:,1:],h[:,-1])
        np.testing.assert_array_equal(features(x,h,4)[:,1:],h.reshape(2,-1))
