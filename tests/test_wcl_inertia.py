"""A previous NC earns its score bonus for any equivalent raw CB label."""
import unittest
import numpy as np
from scripts.wcl_inertia import stable_choice, validate


class Inertia(unittest.TestCase):
    def test_raw_labels_and_ties(self):
        choices = np.array([0,1,4,5,7,8])
        x = np.array([[1.,.4,1.,.3,.5,.6],[.4,.5,.1,.8,.7,0.],[.3,.1,1.,.8,.3,.3]])
        prev = np.array([8,1,1])
        np.testing.assert_array_equal(stable_choice(x,choices,None,1.),[0,8,8])
        np.testing.assert_array_equal(stable_choice(x,choices,prev,0.),[0,8,8])
        np.testing.assert_array_equal(stable_choice(x,choices,prev,.4),[8,1,8])
        np.testing.assert_array_equal(stable_choice(x,choices,prev,1.),[8,1,1])
        # History affects mode and cluster size only, never the AP ordering.
        with self.assertRaises(ValueError):
            stable_choice(x,choices,prev[:-1],1.)

    def test_restrictions(self):
        item = dict(name='direct',start='student/model/graph',suppress_cb=True,inertia=.5)
        validate(item)
        for bad in [dict(response='fit'),dict(start='greedy'),dict(suppress_cb=False),
                    dict(inertia=-1.),dict(inertia=True),dict(inertia=np.nan)]:
            with self.assertRaises(ValueError):
                validate(item|bad)
