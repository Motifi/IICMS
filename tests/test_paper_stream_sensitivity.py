from types import SimpleNamespace
import unittest

import numpy as np

from envs.physical_downlink import Schedule,admit_streams,downlink_links
from envs.paper_downlink import feasible_rates,paper_beams
from scripts.audit_paper_stream_limit import limited_slot


class PaperAdmissionReplayTests(unittest.TestCase):
    def test_grouped_rotations_match_explicit_jt_admission(self):
        rng=np.random.default_rng(498)
        channel=rng.normal(size=(6,3,2))+1j*rng.normal(size=(6,3,2))
        radio=SimpleNamespace(power=.2,noise=.01,bandwidth=20e6,capacity=np.full(3,1e8),
                              params=SimpleNamespace(paper_xi=1.))
        schedule=Schedule.from_clusters([0,2,1,0,2,2],[[0,1],[0],[0,2],[0,2],[0],[1]],3)
        for blocks in (3,6,11):
            actual,peak,fraction=limited_slot(radio,schedule,(channel,channel),5,blocks,2)
            expected=np.zeros(6)
            admitted_count=0
            for k in range(blocks):
                active=admit_streams(schedule.serving,np.ones(6,dtype=bool),2,(k+5)%6)
                sub=Schedule(schedule.mode[active],schedule.serving[active],schedule.protect[active])
                h=channel[active]
                beams=paper_beams(h,sub,radio.power,radio.noise)
                _,_,sinr,_=downlink_links(h,beams,radio.noise,"power")
                rates,*_=feasible_rates(radio.bandwidth*np.log2(1+sinr),sub.serving,radio.capacity,1)
                expected[active]+=rates/(blocks*1e6)
                admitted_count+=active.sum()
            np.testing.assert_allclose(actual,expected)
            self.assertLessEqual(peak,2)
            self.assertEqual(fraction,admitted_count/(blocks*6))
