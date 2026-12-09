"""Use arrived reports to reconsider one focal UE on every tenth deployed decision."""
import csv
import io
from pathlib import Path
import sys
import time
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.runtime_env import normalize_thread_environment
normalize_thread_environment()
import torch
import numpy as np
from scripts.replay_sequential_credit import archived_actor
from evaluate_iicms import initial_state_digest,resolve_fixed_action
from run_mobile_study import write
from scripts.train_sequential_credit import (ANCHORS,action_menu,base_scores,branches,configure,
                                             report_features,score_profiles)
from scripts.probe_paper_causal_channel_search import draw_channels
from scripts.diagnose_sequential_credit_ranking import select_with_default


def evaluate(e,scene,v,seed,actor,net,center,w,b):
    sid=scene["scenario_seed"]
    env,obs=configure(e,sid)
    if initial_state_digest(env)!=scene["initial_state_digest"]:
        raise ValueError("Unpaired development scene")
    core=env.env
    n=env.num_agent
    anchor=resolve_fixed_action(env,ANCHORS[v])[1]
    order_rng=np.random.default_rng([71104,sid])
    rng=np.random.default_rng([49513,sid])
    enc=np.eye(9,dtype=np.float32)
    peer=w[-20:]
    adapter=np.zeros_like(peer)
    total=0.
    durations=[]
    changed=0
    nonanchor=0
    for step in range(200):
        timed=step%10==9
        if timed:
            started=time.perf_counter()
        menu=action_menu(core)
        ap=report_features(core)
        base=base_scores(net,center,w,b,obs,ap)
        focal=[rng.integers(n)] if timed else []
        profiles,_,_=branches(menu,core._candidate_ap_order(),ap,anchor,order_rng.permutation(n),
                              base,peer,adapter,focal=focal)
        chosen=profiles[0]
        if timed:
            report=core._radio_report
            if report.ready_at>core._radio.time+1e-9:
                raise ValueError("Unarrived report")
            scores=[]
            for _ in range(4):
                estimates,synthetic=draw_channels(report,core.antennas_per_ap,8,rng)
                scores.append(score_profiles(core,menu,profiles[1:],estimates,synthetic,"cuda"))
            idx=select_with_default(np.mean(scores,axis=0)[None,:],chosen[focal])[0]
            alternate=profiles[1+idx]
            changed+=int(np.any(chosen!=alternate))
            chosen=alternate
            durations.append(time.perf_counter()-started)
        nonanchor+=np.count_nonzero(chosen!=anchor)
        obs,_,_,infos=env.step(enc[chosen])
        total+=sum(i["inst_rate"] for i in infos)/1e6
    return dict(speed=v,train_seed=seed,actor=actor,scenario=sid,digest=scene["initial_state_digest"],
                rate_mbps=total/200,nonanchor_decisions=int(nonanchor),changed_slots=changed,
                mean_query_ms=np.mean(durations)*1000,max_query_ms=max(durations)*1000,
                queries_over_slot=sum(t>core.slot_dt for t in durations))


def main():
    torch.set_num_threads(1)
    base=ROOT/"reports/paper-mobile/development"
    out=base/"sparse-causal-reranking"
    out.mkdir(exist_ok=True)
    write(out/"registration.json",dict(speeds=[0,5,15,30],seeds=[137,251],scenarios=list(range(90500,90508)),
          model="frozen initial sequential decoder",steps=200,objective_seconds=100,query_steps=list(range(9,200,10)),
          focal_users=1,synthetic_draws_per_profile=32,profiles_per_query=9,focal_and_draw_rng=49513,
          rule="one uniform UE at each query, recompute greedy downstream choices for each focal action; maximize common-draw mean using arrived gains and rho2, preserve original action on ties; actual channel generated after decision"))
    with zipfile.ZipFile(base/"sequential-credit/policies.zip") as z,(out/"scenes.csv").open("w",newline="") as stream:
        writer=None
        for v in (30,0,15,5):
            with np.load(io.BytesIO(z.read(f"ridge/{v}.npz"))) as data:
                w,b=data["weights"],data["bias"]
            for seed in (137,251):
                for actor in ("transformer","track_mlp"):
                    tag=f"v{v}_{actor}_s{seed}"
                    e,net,center,_=archived_actor(z,v,seed,actor,initial=True)
                    for scene in e["scenarios"]:
                        row=evaluate(e,scene,v,seed,actor,net,center,w,b)
                        if writer is None:
                            writer=csv.DictWriter(stream,fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                    stream.flush()
                    print(tag,flush=True)


if __name__=="__main__":
    main()
