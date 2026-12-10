import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.report_matched_confirmation import render,seed_slope_diagnostic


class ConfirmationReportTest(unittest.TestCase):
    def test_sign_test_counts_training_seeds_and_ignores_ties(self):
        x=dict(speeds=[0,5,15,30],training_seeds=[11,22,33],scenario_seeds=[1,2])
        x["paired_scenes"]=[dict(speed=v,train_seed=s,scenario=k,gain=v*factor+k)
                            for s,factor in ((11,3),(22,2),(33,0))
                            for k in x["scenario_seeds"] for v in x["speeds"]]
        slopes,pos,neg,p=seed_slope_diagnostic(x)
        self.assertEqual((pos,neg,p),(2,0,.25))
        self.assertAlmostEqual(slopes[0],3.)

    def test_synthetic_flat_gain_keeps_ties_and_outputs_figures(self):
        with TemporaryDirectory() as temp:
            panel=Path(temp)
            def write(path, data):
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_text(json.dumps(data),encoding="utf8")
            speeds=[0,5,15,30]
            write(panel/"freeze.json",dict(speeds=speeds,train_seeds=[1],scenarios=[2],steps=400,
                  baseline={str(v):{"args":{"fixed_action":"NC"}} for v in speeds}))
            curve=panel/"run/logs/curve.csv"
            curve.parent.mkdir(parents=True)
            curve.write_text("environment_steps,sum_rate_mbps\n400,50\n",encoding="utf8")
            for v in speeds:
                for a in ("track_mlp","transformer","original"):
                    write(panel/f"final_fixture_{a}/v{v}/{a}_s1/evaluation.json",{"run_dir":str(curve.parents[1])})
            summary=dict(speeds=speeds,training_seeds=[1],scenario_seeds=[2],phase="test",reference_mbps=[50]*4,
                         treatment_mbps=[50]*4,gain_mbps=[0]*4,gain_ci95=[[0,0]]*4,gain_percent=[0]*4,
                         gain_percent_ci95=[[0,0]]*4,slope=0,slope_ci95=[0,0],adjacent_mbps=[0]*3,
                         adjacent_familywise_ci95=[[0,0]]*3,
                         paired_scenes=[dict(speed=v,gain=0,train_seed=1,scenario=2) for v in speeds])
            for a,b in (("transformer","original"),("transformer","track_mlp"),("transformer","heuristic"),
                        ("track_mlp","heuristic"),("original","heuristic")):
                write(panel/f"{a}_minus_{b}.json",summary)
            render(panel)
            report=(panel/"report.md").read_text(encoding="utf8")
            self.assertIn("4/4 个配对结果持平或下降",report)
            self.assertIn("未逐档严格递增",report)
            for name in ("training-curves.png","sum-rate-and-gain.png","sum-rate-and-gain.pdf"):
                self.assertGreater((panel/name).stat().st_size,1000)
