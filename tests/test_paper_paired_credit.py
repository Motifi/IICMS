import unittest
import numpy as np
from algorithms.algorithm.paper_paired_credit import PairedRollout
from config import get_config
from train_main import make_train_env, parse_args


class MatchedSimulationTests(unittest.TestCase):
    def test_equal_geometry_and_radio_draws_after_different_actions_and_reset(self):
        args = parse_args(("--paper_actor transformer --radio_model paper --paper_share_actor 1 "
                           "--reward_mode team_rate --gamma 0 --episode_length 3 --n_rollout_threads 2 "
                           "--vec_env dummy --ue_speed 30 --num_agents 6 --num_aps 6 "
                           "--paper_paired_group 3").split(),get_config())
        env = make_train_env(args)
        env.reset()
        pair = PairedRollout(env,3,7,137,0)
        modes = env.envs[0].env.action_names
        for t in range(7):
            # Alternating with NC checks exact zero credit after divergent preceding actions.
            idx = modes.index("NC" if t%2 else "JT_L2")
            actions = np.eye(len(modes))[np.full((2,6),idx)]
            reference = pair.reference_step(actions)
            _,rewards,done,_ = env.step_compact(actions)
            pair.record(t,reference,rewards,done)
            delta = pair.credit[:,t,:,0]
            self.assertTrue(np.all(np.isfinite(delta).sum(0)==3))
            if t%2:
                np.testing.assert_array_equal(delta[np.isfinite(delta)], 0)
            for actual,other in zip(env.envs,pair.reference.envs):
                np.testing.assert_array_equal(actual.env._radio.state,other.env._radio.state)
                np.testing.assert_array_equal(actual.env._candidate_ap_order(),other.env._candidate_ap_order())
                np.testing.assert_array_equal(actual.env.users_xy,other.env.users_xy)

