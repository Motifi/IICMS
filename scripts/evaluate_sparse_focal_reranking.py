"""Compare nine candidate action profiles using arrived reports every tenth decision."""
import argparse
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


def local_menu(profile, conditional, order, focal, mode_ids, paired):
    """Nine single-UE options or nine two-UE mode combinations, holding other choices fixed."""
    profiles=np.tile(profile,(9,1))
    if not paired:
        profiles[:,focal]=np.arange(9)
        return profiles,int(profile[focal])
    # Weight common physical APs by reciprocal candidate rank at both UEs.
    weights=1/np.arange(1,order.shape[1]+1)
    shared=order[:,None,:]==order[focal][None,:,None]
    overlap=(shared*weights[None,:,None]*weights[None,None,:]).sum(axis=(1,2))
    overlap[focal]=-1
    partner=int(overlap.argmax())
    def options(ue):
        current=profile[ue]
        choices=[current]
        for mode in np.unique(mode_ids):
            if mode!=mode_ids[current]:
                ids=np.flatnonzero(mode_ids==mode)
                choices.append(ids[conditional[ue,ids].argmax()])
        return choices
    profiles[:,focal]=np.repeat(options(focal),3)
    profiles[:,partner]=np.tile(options(partner),3)
    return profiles,0


def evaluate(e,scene,v,seed,actor,net,center,w,b,*,local=None):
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
        order=core._candidate_ap_order()
        profiles,_,conditional=branches(menu,order,ap,anchor,order_rng.permutation(n),
                              base,peer,adapter,focal=focal if local is None else ())
        chosen=profiles[0]
        if timed:
            report=core._radio_report
            if report.ready_at>core._radio.time+1e-9:
                raise ValueError("Unarrived report")
            scores=[]
            if local is None:
                alternatives,default=profiles[1:],chosen[focal]
            else:
                alternatives,default=local_menu(chosen,conditional,order,focal[0],
                    np.array([m for m,_ in core.joint_actions]),local=="paired")
            for _ in range(4):
                estimates,synthetic=draw_channels(report,core.antennas_per_ap,8,rng)
                scores.append(score_profiles(core,menu,alternatives,estimates,synthetic,"cuda"))
            idx=select_with_default(np.mean(scores,axis=0)[None,:],default)[0]
            alternate=alternatives[idx]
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
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--local",choices=("single","paired"))
    args=p.parse_args()
    torch.set_num_threads(1)
    base=ROOT/"reports/paper-mobile/development"
    out=base/("sparse-causal-reranking" if args.local is None else "local-mode-"+args.local)
    out.mkdir(exist_ok=True)
    write(out/"registration.json",dict(speeds=[0,5,15,30],seeds=[137,251],scenarios=list(range(90500,90508)),
          model="frozen initial sequential decoder",steps=200,objective_seconds=100,query_steps=list(range(9,200,10)),
          focal_users=2 if args.local=="paired" else 1,synthetic_draws_per_profile=32,profiles_per_query=9,focal_and_draw_rng=49513,
          rule={None:"uniform focal UE with conditional downstream reactions","single":"uniform focal UE, all nine actions; other UEs fixed","paired":"uniform focal plus greatest reciprocal rank overlap; keep current size for incumbent mode, best Actor size for each other mode; nine joint combinations; others fixed"}[args.local],
          selection="maximize common-draw mean with arrived gains and rho2; preserve original action on ties; actual channel generated after decision"))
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
                        row=evaluate(e,scene,v,seed,actor,net,center,w,b,local=args.local)
                        if writer is None:
                            writer=csv.DictWriter(stream,fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                    stream.flush()
                    print(tag,flush=True)


if __name__=="__main__":
    main()
