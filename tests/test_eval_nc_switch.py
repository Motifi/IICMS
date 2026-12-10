import unittest
import numpy as np
from scripts import eval_nc_switch as ev

class NCDeploymentTests(unittest.TestCase):
    def test_paired_losses_and_common_throughput(self):
        base=np.zeros((3,200,8));base[:,:,0]=10;base[:,:,2]=1;base[1,25,2]=-1
        candidate=base.copy();candidate[:,:,0]+=[2];candidate[0,190,2]=-1;candidate[1,25,2]=1
        stats=ev.paired_stats(candidate,base)
        self.assertEqual((stats['lost_nc'],stats['rescued_nc'],stats['common']),(1,1,1))
        self.assertEqual(stats['common_gain_mbps'],2)

    def test_same_scene_and_settlement(self):
        env,obs=ev.make_env(521000)
        profiles,labels=ev.menu(obs,env.env._rate_req_mbps,env.env.backhaul_caps/1e6,env.env.action_names)
        _,slot=ev.step(env,profiles[labels.index('weak1_JT_L2')]);m=env.env._last_physical_metrics
        self.assertAlmostEqual(slot.sum_mbps,m['rate'].sum()/1e6)
        np.testing.assert_allclose(m['effective_load'],m['rate']@m['served_by_ap']);self.assertLessEqual(slot.settled_excess_mbps,1e-8);env.close()

    def test_registered_panels_and_controls(self):
        self.assertEqual(len(set(ev.METHODS)),31)
        self.assertTrue(set(ev.PANELS['dev']).isdisjoint(set(ev.PANELS['val'])|set(ev.PANELS['train'])))
        self.assertEqual(len(ev.PANELS['dev']),40)

if __name__=='__main__':unittest.main()
