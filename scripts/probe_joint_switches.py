"""Compare simultaneous, ranked and AP-disjoint switches from a common calibrated anchor."""
import argparse
import csv
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.runtime_env import normalize_thread_environment
normalize_thread_environment()
import numpy as np
import torch
from run_mobile_study import read,write
from evaluate_iicms import initial_state_digest,resolve_fixed_action
from scripts.probe_paper_actor_history import shared_network
from scripts.train_paper_interference_feedback import configure,information,TRAIN,ANCHORS,PANEL
from scripts.diagnose_paper_action_ceiling import replay
from envs.physical_downlink import Schedule
from scripts.report_paper_pairs import compute,panel
from scripts.audit_actor_attribution import STAGES


def center_inputs(e,v):
    samples=[]
    enc=np.eye(9,dtype=np.float32)
    for seed in TRAIN:
        env,obs=configure(e,seed)
        anchor=resolve_fixed_action(env,ANCHORS[v])[1]
        rng=np.random.default_rng(np.random.SeedSequence([16371,seed]))
        for t in range(200):
            if t%20==19:
                samples.append(obs.copy())
                actions=np.full(env.num_agent,anchor)
            else:
                actions=np.where(rng.random(env.num_agent)<.15,rng.integers(9,size=env.num_agent),anchor)
            obs,_,_,_=env.step(enc[actions])
    return torch.from_numpy(np.concatenate(samples))


def switches(scores,anchor,order,sizes):
    proposed=scores.argmax(1)
    margin=scores[np.arange(len(order)),proposed]-scores[:,anchor]
    ranked=np.argsort(-margin,kind="stable")
    ranked=ranked[margin[ranked]>0]
    used=set()
    keep=[]
    for i in ranked:
        aps=order[i,:max(sizes[anchor],sizes[proposed[i]])]
        if used.isdisjoint(aps):
            used.update(aps)
            keep.append(i)
    disjoint=np.full(len(order),anchor)
    disjoint[keep]=proposed[keep]
    top=np.full(len(order),anchor)
    top[ranked[:len(keep)]]=proposed[ranked[:len(keep)]]
    return disjoint,top,len(ranked)


def trajectory(e,scene,net,center,w,b,v,arm):
    env,obs=configure(e,scene["scenario_seed"])
    core=env.env
    assert initial_state_digest(env)==scene["initial_state_digest"]
    anchor=resolve_fixed_action(env,ANCHORS[v])[1]
    sizes=np.array([len(r) for r in core.joint_action_cluster_ranks])
    enc=np.eye(9,dtype=np.float32)
    original=core._radio.channel_pair
    pair=None
    def capture(start,end):
        nonlocal pair
        pair=original(start,end)
        return pair
    core._radio.channel_pair=capture
    rates=[]
    changed=proposed=0
    shadow=[]
    for t in range(200):
        x,z=information(core,obs)
        scores=np.concatenate((x,z),axis=1)@w+b
        if net is not None:
            scores+=5*(net(torch.from_numpy(obs)).numpy()-center)
        disjoint,ranked,n=switches(scores,anchor,core._candidate_ap_order(),sizes)
        actions=disjoint if arm=="disjoint" else ranked if arm=="ranked" else scores.argmax(1)
        changed+=np.count_nonzero(actions!=anchor)
        proposed+=n
        if arm=="disjoint":
            modes=np.array([core.joint_actions[i][0] for i in ranked])
            schedule=Schedule.from_clusters(modes,core._clusters_for_actions(ranked),core.ap_num)
        obs,_,_,infos=env.step(enc[actions])
        rate=sum(i["inst_rate"] for i in infos)/1e6
        rates.append(rate)
        if arm=="disjoint":
            alternate=replay(core,pair,schedule).sum()
            if np.array_equal(disjoint,ranked):
                np.testing.assert_allclose(alternate,rate,rtol=1e-9,atol=1e-7)
            shadow.append(rate-alternate)
    return dict(rate_mbps=np.mean(rates),changed=changed,proposed=proposed,
                same_state_disjoint_minus_ranked_mbps=np.mean(shadow) if shadow else "")


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--calibration",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(1)
    base=ROOT/"analysis_outputs/paper_mobile/interference_feedback_v1"
    with (base/"scenes.csv").open() as f:
        raw={(r["actor"],int(r["speed"]),int(r["train_seed"]),int(r["scenario"])):r
             for r in csv.DictReader(f) if r["feedback"]=="1"}
    calibration=ROOT/"analysis_outputs/paper_mobile/history_ablation_build/src/analysis_outputs/paper_mobile/matched_cal_20b895fc47"
    seeds=(353,467) if a.calibration else (137,251)
    first=90600 if a.calibration else 90500
    scenario_ids=list(range(first,first+8))
    write(a.out/"registration.json",dict(seeds=seeds,scenarios=scenario_ids,steps=200,
        phase="previously used calibration" if a.calibration else "development",
        predictor="frozen interference-feedback ridge + centered shared PPO logits",anchor=ANCHORS,
        rule="descending positive score margin against anchor, stable UE-index tie break; admit only disjoint union of proposed and anchor serving/protection APs",
        control="on each decision state admit K largest positive margins; K is number admitted by conflict rule on that state",
        diagnostic="on the disjoint trajectory only, replay the same-slot ranked profile after execution to isolate conflicts at exactly equal K"))
    methods={}
    rows=[]
    for v in (30,0,15,5):
        example=read(PANEL/f"v{v}/transformer_s137/evaluation.json")
        inputs=center_inputs(example,v)
        with np.load(base/f"score_v{v}_feedback1.npz") as f:
            w,b=f["weights"],f["bias"]
        for actor in ("track_mlp","transformer"):
            actor_panel=PANEL
            if a.calibration:
                actor_panel,=calibration.glob(f"mc_*_{actor}_0")
            for seed in seeds:
                e=read(actor_panel/f"v{v}/{actor}_s{seed}/evaluation.json")
                assert e["evaluation_phase"]=="validation" and e["evaluation_seeds"]==scenario_ids
                env,_=configure(e,seed)
                net=shared_network(env,e)
                center=torch.cat([net(t) for t in inputs.split(256)]).mean(0).numpy()
                for arm in ("disjoint","ranked","all"):
                    scenes=[]
                    for s in e["scenarios"]:
                        sid=s["scenario_seed"]
                        if arm=="all" and not a.calibration:
                            result=raw[actor,v,seed,sid]
                            assert result["digest"]==s["initial_state_digest"]
                            rate=float(result["rate_mbps"])
                        else:
                            result=trajectory(e,s,net,center,w,b,v,arm)
                            rate=result["rate_mbps"]
                            rows.append(dict(speed=v,actor=actor,train_seed=seed,scenario=sid,arm=arm,
                                             digest=s["initial_state_digest"],**result))
                        scenes.append(s|{"sum_rate_mbps":rate})
                    methods.setdefault((actor,arm),{})[v,seed]=e|{"scenarios":scenes,
                        "sum_rate_mbps":np.mean([t["sum_rate_mbps"] for t in scenes])}
            print(v,actor,flush=True)
        with (a.out/"scenes.csv").open("w",newline="") as f:
            wr=csv.DictWriter(f,fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
    tf=methods["transformer","disjoint"]
    original=STAGES["independent_original"]["panel"]
    if a.calibration:
        original,=calibration.glob("mc_*_original_0")
    contrasts={name:compute(tf,ref)[0] for name,ref in (("matched_mlp",methods["track_mlp","disjoint"]),
               ("ranked_tf",methods["transformer","ranked"]),("unrestricted_tf",methods["transformer","all"]),
               ("paper",panel(original,"original")))}
    write(a.out/"paired.json",contrasts)


if __name__=="__main__":
    main()
