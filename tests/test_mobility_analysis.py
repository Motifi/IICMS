import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from analysis_mobility import ACTORS, METHODS, SPEEDS, TRAIN, SCENES, load_panel, summarize
from evaluate_iicms import canonical_env_config, protocol_id


class MobilityAnalysisTest(unittest.TestCase):

    def test_bootstrap_preserves_shared_pair_effects_and_slope(self):
        rng = np.random.default_rng(814)
        panel = np.broadcast_to(rng.normal(100, 5, (4,5,20)), (len(METHODS),4,5,20)).copy()
        panel[1] += (1 + np.asarray(SPEEDS))[:,None,None]
        panel[len(ACTORS):] -= 1
        stats = summarize(panel, draws=500)
        np.testing.assert_allclose(stats['delta_mbps']['lower'], 1+np.asarray(SPEEDS))
        np.testing.assert_allclose(stats['adjacent_bonferroni95']['upper'], np.diff(SPEEDS))
        self.assertAlmostEqual(stats['slope_mbps_per_mps']['lower'], 1)
        self.assertTrue(stats['h1_all_lower_positive'])
        self.assertFalse(stats['nonincreasing_adjacent_pairs'])

    def test_malformed_blind_records_rejected(self):
        cfg = dict(ue_speed=0,cluster_policy='dynamic',num_agents=30,num_aps=30,antennas_per_ap=4,
                   radio_model='physical',max_ap_streams=4,rate_mapping='gap_capped',reward_mode='team_rate',
                   obs_include_xy=1,obs_frames=4,joint_action_head='flat',cluster_action_mode='topk',slot_dt=0.5)
        digests = [f'{seed:064x}' for seed in SCENES]
        proto = dict(environment_config=canonical_env_config(cfg), phase='test', seeds=SCENES,
                     horizon=200, initial_state_digests=digests, test_protocol_id=protocol_id(cfg,SCENES,200,'test',digests))
        record = dict(policy_label='dc_nc', config=cfg, source_sha256={'env':'1'*64},
                      evaluation_protocol=proto, evaluation_phase='test', deterministic=True,
                      evaluation_seeds=SCENES, horizon=200, objective_seconds=100, execution_mode='fixed',
                      fixed_action='NC', sum_rate_mbps=5, scenarios=[
                          dict(scenario_seed=s, initial_state_digest=d, decision_steps=200,
                               training_seed=None,sum_rate_mbps=5) for s,d in zip(SCENES,digests)])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'record.json'
            for changes, message in [
                ({}, 'Missing registered'), ({'scenarios':record['scenarios'][:-1]},'scenario records'),
                ({'evaluation_seeds':list(range(93000,93020))},'blind protocol'),
                ({'checkpoint_selection':dict(selection_seed_start=SCENES[0],selection_episodes=1)},'selection overlap')]:
                path.write_text(json.dumps({**record,**changes}))
                with self.assertRaisesRegex(ValueError,message):
                    load_panel([path])
