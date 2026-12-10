import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import report_paper_pairs
from scripts import confirm_matched_backbones as confirm


class ConfirmationTests(unittest.TestCase):
    def test_exclusive_claim_is_idempotent_only_for_same_study(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"claim.json"
            confirm.save_exclusive(path,{"id":"first"})
            confirm.save_exclusive(path,{"id":"first"})
            with self.assertRaisesRegex(ValueError,"another selection"):
                confirm.save_exclusive(path,{"id":"second"})
            self.assertEqual(json.loads(path.read_text()),{"id":"first"})

    def test_pairing_accepts_only_training_reward_difference(self):
        def make(reward, value):
            return {(speed,17):dict(config={"num_env_steps":9600},objective_seconds=100,
                horizon=200,evaluation_seeds=[1,2],evaluation_phase="diagnostic",
                sum_rate_mbps=value,scenarios=[dict(scenario_seed=s,initial_state_digest=str(s),
                sum_rate_mbps=value) for s in (1,2)],evaluation_protocol={"environment_config":{
                "reward_mode":reward,"radio_model":"paper"}}) for speed in confirm.SPEEDS}
        first,second=make("paper",5),make("team_rate",4)
        result,_=report_paper_pairs.compute(first,second)
        self.assertEqual(result["gain_mbps"],[1]*4)
        second[0,17]["evaluation_protocol"]["environment_config"]["radio_model"]="physical"
        with self.assertRaisesRegex(ValueError,"physical protocol"):
            report_paper_pairs.compute(first,second)
        second=make("team_rate",4)
        second[0,17]["scenarios"][0]["initial_state_digest"]="different trajectory"
        with self.assertRaisesRegex(ValueError,"initial radio"):
            report_paper_pairs.compute(first,second)

    def test_final_requires_freeze_before_claim_or_training(self):
        with TemporaryDirectory() as tmp, patch.object(confirm,"OUT",Path(tmp)), \
                patch.object(confirm,"lock_inputs",return_value={"mock":True}), \
                patch.object(confirm,"run_cell") as train, \
                patch.object(sys,"argv",["confirm","final","cal"]):
            with self.assertRaises(FileNotFoundError):
                confirm.main()
            train.assert_not_called()
            self.assertFalse(list(Path(tmp).iterdir()))
