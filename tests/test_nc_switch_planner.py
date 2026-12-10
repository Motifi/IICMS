import unittest

import numpy as np

from scripts.nc_switch_planner import (alternatives, choose, choose_pair, draw_channels,
    make_env, menu, reference_rates, sparse_rates)


class SparsePlannerTest(unittest.TestCase):
    def test_all_81_on_identical_channels_match_paper_reference(self):
        env, obs = make_env(520835)
        try:
            core = env.env
            req = core._rate_req_mbps
            profiles, labels = menu(obs,req,core.backhaul_caps/1e6,core.action_names)
            pair = choose_pair(obs,req,profiles,labels,core.action_names.index('NC'))
            _, geometry = alternatives(core,pair)
            draws = draw_channels(core._radio_report,core.antennas_per_ap,2,np.random.default_rng(9))
            rates, unique, groups = sparse_rates(*draws,geometry,pair,core._radio)
            self.assertEqual(rates.shape,(81,2,len(req)))
            self.assertLess(unique,81)
            self.assertLess(groups,2*81)
            ref = reference_rates(*draws,geometry,core._radio)
            np.testing.assert_allclose(rates,ref,rtol=1e-8,atol=1e-6)
            for guarded in (False,True):
                self.assertEqual(choose(rates,req,[0,1,2],guarded),choose(ref,req,[0,1,2],guarded))
        finally:
            env.close()

    def test_guard_preserves_nc_in_dangerous_draw_and_uses_stable_ties(self):
        rates=np.array([[[5.,5.,5.]], [[.5,10.,10.]], [[5.,5.,5.]]])
        req=np.ones(3)
        self.assertEqual(choose(rates,req,[0,1,2],False),1)
        self.assertEqual(choose(rates,req,[0,1,2],True),0)
