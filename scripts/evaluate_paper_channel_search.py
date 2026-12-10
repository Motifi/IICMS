"""Evaluate the arrived-report Monte Carlo planner on full 100-second development trajectories."""
from argparse import ArgumentParser,Namespace
from collections import Counter
import csv
import hashlib
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.runtime_env import normalize_thread_environment
normalize_thread_environment()
import numpy as np
import torch
from evaluate_iicms import IICMSMobileDiscreteActionEnv,initial_state_digest,resolve_fixed_action
from run_mobile_study import read,write,manifest
from scripts.diagnose_paper_joint_search import search
from scripts.probe_paper_causal_channel_search import action_menu,draw_channels


def evaluate(e,s,anchor_name):
    env=IICMSMobileDiscreteActionEnv()
    env.configure(Namespace(**(e["config"]|{"seed":s["scenario_seed"]})))
    obs=env.reset()
    assert initial_state_digest(env)==s["initial_state_digest"]
    core=env.env
    anchor=resolve_fixed_action(env,anchor_name)[1]
    encode=np.eye(9,dtype=np.float32)
    rng=np.random.default_rng(56179)
    rates,elapsed=[],[]
    counts=Counter()
    for _ in range(200):
        start=time.perf_counter()
        report=core._radio_report
        assert report.ready_at<=core._radio.time+1e-9
        simulated=draw_channels(report,core.antennas_per_ap,8,rng)
        _,_,profile,budget=search(core,simulated,action_menu(core),anchor,rng.permutation(len(obs)),"cuda",rounds=1)
        assert budget==271
        elapsed.append(time.perf_counter()-start)
        counts.update(core.action_names[i] for i in profile)
        obs,_,_,infos=env.step(encode[profile])
        rates.append(sum(info["inst_rate"] for info in infos)/1e6)
    return dict(speed=e["config"]["ue_speed"],scenario=s["scenario_seed"],initial_digest=s["initial_state_digest"],
                fixed_anchor=anchor_name,fixed_mbps=s["sum_rate_mbps"],planner_mbps=float(np.mean(rates)),
                gain_mbps=float(np.mean(rates))-s["sum_rate_mbps"],mean_decision_s=float(np.mean(elapsed)),
                p95_decision_s=float(np.percentile(elapsed,95)),within_500ms=int((np.array(elapsed)<=.5).sum()),
                **{k:counts[k] for k in core.action_names})


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("fixed_panel",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(1)
    anchors={0:"CB_L5",5:"CB_L5",15:"CB_L5",30:"NC"}
    sources=manifest()
    for file in ("scripts/evaluate_paper_channel_search.py","scripts/diagnose_paper_joint_search.py",
                 "scripts/probe_paper_causal_channel_search.py","scripts/diagnose_paper_action_ceiling.py"):
        sources[file]=hashlib.sha256((ROOT/file).read_bytes()).hexdigest()
    reg=dict(steps=200,samples=8,rounds=1,initial_anchors={str(k):v for k,v in anchors.items()},
             scenes=list(range(90500,90508)),decision_rng=56179,sources=sources,
             metric="actual delivered Mbps, no deduction for decision wall time; log observed latency separately")
    lock=a.out/"registration.json"
    if lock.exists() and read(lock)!=reg:
        raise ValueError("Cannot resume under a different planner registration")
    write(lock,reg)
    rows=[]
    for v in (30,0,15,5):
        anchor=anchors[v]
        e=read(a.fixed_panel/f"v{v}/{anchor}/evaluation.json")
        assert e["evaluation_seeds"]==reg["scenes"] and e["evaluation_phase"]=="validation"
        for s in e["scenarios"]:
            path=a.out/f"v{v}/s{s['scenario_seed']}.json"
            if path.exists():
                row=read(path)
            else:
                row=evaluate(e,s,anchor)
                write(path,row)
            assert (row["scenario"]==s["scenario_seed"] and row["speed"]==v
                    and row["initial_digest"]==s["initial_state_digest"] and row["fixed_mbps"]==s["sum_rate_mbps"]
                    and sum(row[key] for key in ("NC",*(f"{m}_L{i}" for m in ("CB","JT") for i in range(2,6))))==6000)
            rows.append(row)
            print(v,s["scenario_seed"],row["gain_mbps"],flush=True)
    if any(hashlib.sha256((ROOT/key).read_bytes()).hexdigest()!=value for key,value in sources.items()):
        raise RuntimeError("Planner source changed during the registered panel")
    with (a.out/"scenes.csv").open("w",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()
