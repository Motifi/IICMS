import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scripts.train_paper_interference_feedback import information


class InterferenceFeatureTests(unittest.TestCase):
    def test_reported_ap_identity_and_missing_report(self):
        order=np.array([[2,0],[1,2]])
        leakage=np.array([[10,20,30],[40,50,60]])
        report=SimpleNamespace(ready_at=2,metrics={"ap_interference":leakage})
        core=SimpleNamespace(_radio_report=report,_radio=SimpleNamespace(time=2,noise=2),
                             _candidate_ap_order=lambda: order,ap_num=3)
        obs=np.zeros((2,64))
        with (patch("scripts.train_paper_interference_feedback.observed",return_value=obs),
              patch("scripts.train_paper_interference_feedback.report_features",return_value=order)):
            _,features=information(core,obs)
            np.testing.assert_allclose(features,np.log1p([[15,5],[25,30]]))
            report.metrics={}
            np.testing.assert_array_equal(information(core,obs)[1],np.zeros_like(order))
            report.ready_at=3
            with self.assertRaisesRegex(ValueError,"not arrived"):
                information(core,obs)
