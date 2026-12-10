"""Evaluate three predefined fixed policies on the already published confirmation scenes."""
import csv
from argparse import Namespace
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.runtime_env import normalize_thread_environment
normalize_thread_environment()
import numpy as np
from evaluate_iicms import IICMSMobileDiscreteActionEnv, initial_state_digest, resolve_fixed_action
from run_mobile_study import read

PANEL=ROOT/"analysis_outputs/paper_mobile/matched_confirmation_92f8eaafc694"
OUT=ROOT/"reports/paper-mobile/figure-sweeps"


def collect(task):
    speed,policy=task
    source=PANEL/f"final_92f8eaafc694_transformer/v{speed}/transformer_s101/evaluation.json"
    e=read(source)
    if e["horizon"]!=200 or e["objective_seconds"]!=100 or e["evaluation_seeds"]!=list(range(103000,103020)):
        raise ValueError("Unexpected frozen panel")
    c=e["config"]
    if (c["radio_model"],c["num_aps"],c["num_agents"],c["ue_speed"])!=("paper",30,30,speed):
        raise ValueError("Unexpected radio configuration")
    rows=[]
    for scene in e["scenarios"]:
        sid=scene["scenario_seed"]
        env=IICMSMobileDiscreteActionEnv()
        env.configure(Namespace(**(c|{"seed":sid})))
        env.reset()
        digest=initial_state_digest(env)
        if digest!=scene["initial_state_digest"]:
            raise ValueError("Unpaired initial state")
        idx=resolve_fixed_action(env,policy)[1]
        actions=np.eye(9,dtype=np.float32)[[idx]*env.num_agent]
        total=0.
        for _ in range(200):
            _,_,_,infos=env.step(actions)
            total+=sum(i["inst_rate"] for i in infos)/1e6
        rows.append(dict(speed=speed,policy=policy,scenario=sid,digest=digest,steps=200,seconds=100,
                         rate_mbps=total/200))
    if policy=="CB_L5" and speed in (0,5,15):
        ref=read(PANEL/f"heuristic_v{speed}/run1.json")
        expected={s["scenario_seed"]:s["sum_rate_mbps"] for s in ref["scenarios"]}
        np.testing.assert_allclose([r["rate_mbps"] for r in rows],[expected[r["scenario"]] for r in rows],
                                   atol=1e-7,rtol=0)
    return rows


if __name__=="__main__":
    tasks=[(v,a) for v in (0,5,15,30) for a in ("NC","CB_L5","JT_L2")]
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=[r for group in pool.map(collect,tasks) for r in group]
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/"speed-fixed-scenes.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} trajectories; 60 published CB-L5 rates verified")
