"""Transport invariants and causal controls for physical-peer-csi-v1."""
import unittest
from types import SimpleNamespace

import numpy as np

from envs.peer_csi import exchange, protection_weights, quantize_iq
from envs.physical_downlink import PhysicalParameters, PhysicalDownlink, Schedule


def radio(s, kind='matrix', capacity=100e6, dt=.01, **changes):
    p = PhysicalParameters(**(dict(radio_block_ms=2.5, peer_csi=kind, peer_equal_power=1,
        peer_prefetch_ms=20, traffic_mbps=80, ap_phase_std_deg=0) | changes))
    k, m = s.serving.shape
    return PhysicalDownlink(p,np.full(m,capacity),4,np.full(k,15.),1.9,20e6,.2,dt,
                            True,.1,True,s,np.random.default_rng(151))


def mixed():
    # 0--1 shared by CB and JT, 1--2 shared by two CB users. No edge 0--2.
    return Schedule.from_clusters(np.array([1,0,1,1,2]),
                                [[0,1],[0,1],[1,2],[2,1],[2]],3)


class TestPeerCSI(unittest.TestCase):
    def test_star_clique_union_and_no_duplicate_ue_charges(self):
        s=mixed()
        r=radio(s)
        group, ready, edges=exchange(s,'matrix',r.pilot_s,r)
        self.assertTrue(np.isfinite(ready[1]))
        self.assertEqual(group.sum(),2)
        np.testing.assert_array_equal(np.isfinite(edges),
            [[False,True,False],[True,False,True],[False,True,False]])
        packet=8*(16+5*4*4)
        np.testing.assert_allclose(r.uplink.usage(np.array([0.,.0025]))[0],np.full(3,packet))
        np.testing.assert_allclose(r.downlink.usage(np.array([0.,.0025]))[0],[packet,2*packet,packet])

    def test_full_payload_formats(self):
        for kind, nbytes in [('matrix',496),('pilot',176)]:
            for mode, fanout in [(1,[4,1,1,1,1]),(0,[4]*5)]:
                s=Schedule.from_clusters(np.array([mode]+[2]*29),[list(range(5))]+[[0]]*29,5)
                r=radio(s,kind)
                exchange(s,kind,r.pilot_s,r)
                t=np.array([0.,.0025])
                np.testing.assert_allclose(r.uplink.usage(t)[0],8*nbytes*np.ones(5))
                np.testing.assert_allclose(r.downlink.usage(t)[0],8*nbytes*np.asarray(fanout))

    def test_idle_and_disconnected_aps(self):
        s=Schedule.from_clusters(np.array([2,2]),[[0],[1]],2)
        r=radio(s)
        self.assertIsNone(exchange(s,'matrix',0,r))
        self.assertFalse(r.uplink.transmissions)
        s=mixed()
        r=radio(s,capacity=0)
        _,ready,edges=exchange(s,'matrix',0,r)
        self.assertFalse(np.isfinite(ready).any())
        self.assertFalse(np.isfinite(edges).any())

    def test_aging_deadlines_and_local_fallback(self):
        s=Schedule.from_clusters(np.array([1,2]),[[0,1],[1]],2)
        beta=np.full((2,2),1e-9)
        slow=radio(s,dt=.0025,fronthaul_latency_ms=.65)
        fast=radio(s,dt=.0025)
        x=slow.advance(s,beta,beta)
        y=fast.advance(s,beta,beta)
        self.assertEqual(x['peer_cb_requests'],1)
        self.assertEqual(x['peer_cb_ready'],0)
        self.assertEqual(y['peer_cb_ready'],1)
        self.assertEqual(x['cb_active_fraction'][0],0)
        z=slow.advance(s,beta,beta)
        self.assertEqual(z['peer_cb_ready'],1)
        self.assertGreater(z['peer_cb_age_sum_ms'],2.5)
        expired=radio(s,dt=.0025,fronthaul_latency_ms=.65,csi_max_age_ms=1.)
        for _ in range(3):
            self.assertEqual(expired.advance(s,beta,beta)['peer_cb_ready'],0)

    def test_remote_channel_used_and_limit_enforced(self):
        s=Schedule.from_clusters(np.array([1,1,2]),[[0,2],[1,2],[2]],3)
        r=radio(s,peer_max_protections=1)
        r.aging=False
        h=np.ones((3,3,4),dtype=np.complex64)
        h[2,2]=[1,0,0,0]
        fake=SimpleNamespace(edges=np.zeros((3,3)),sample_time=0.,estimate=h)
        r.joint_csi=[fake]
        def weights():
            return protection_weights(r,s,s.serving,s.protect,.001,1,np.zeros_like(h))[0]
        h[0,0]*=.01
        self.assertGreater(weights()[0,2],0)
        h[0,0]*=10000
        self.assertEqual(weights()[0,2],0)
        self.assertGreater(weights()[1,2],0)
        fake.edges[:]=.002
        self.assertFalse(weights().any())

    def test_per_ap_iq_scale_and_zero_channels(self):
        v=np.array([[[[1+2j,1e-7j],[0,0],[1e-8j,0]]]],dtype=np.complex64)
        q=quantize_iq(v)
        self.assertEqual(q[0,0,0,1],0)
        self.assertEqual(q[0,0,1,0],0)
        self.assertAlmostEqual(abs(q[0,0,2,0])/1e-8,1,places=5)
        self.assertTrue(np.isfinite(q).all())

    def test_copies_queue_and_reconfiguration(self):
        s=mixed()
        nc=Schedule.from_clusters(np.full(5,2),[[0],[1],[1],[2],[2]],3)
        beta=np.full((5,3),1e-9)
        for kind in ('matrix','pilot','local'):
            r=radio(s,kind,pilot_symbols=2)
            for a in [s,nc,s,s]:
                m=r.advance(a,beta,beta)
                b=r.payload
                self.assertLessEqual((b.pending+b.at_radio).max(),1.6e6+1e-6)
                self.assertLessEqual(m['max_ap_power'].max(),.200001)
                self.assertLessEqual(m['max_ap_streams'].max(),4)
                self.assertTrue((m['fronthaul_served_bits']+m['fronthaul_dl_control_bits']
                                 <=m['fronthaul_service_capacity_bits']+1e-5).all())
                self.assertTrue((m['fronthaul_ul_control_bits']<=m['fronthaul_ul_service_capacity_bits']+1e-5).all())
                np.testing.assert_allclose(m['fronthaul_arrival_bits']+m['fronthaul_buffered_before_bits'],
                    m['fronthaul_queue_bits']+m['fronthaul_current_drop_bits']+m['fronthaul_delivered_copies_bits'],atol=1e-5)
            np.testing.assert_allclose(m['fronthaul_delivered_copies_bits'],m['rate']@s.serving*r.step_s,atol=1e-5)


if __name__=='__main__':
    unittest.main()
