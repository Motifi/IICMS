"""Decode a PPO joint profile sequentially with a fitted score for already selected peer actions."""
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
from evaluate_iicms import initial_state_digest,resolve_fixed_action
from run_mobile_study import read,write
from scripts.train_paper_interference_feedback import configure,ANCHORS,PANEL
from scripts.probe_paper_causal_channel_search import action_menu,draw_channels
from scripts.diagnose_paper_joint_search import search
from scripts.probe_causal_score_regression import fit,observed
from scripts.probe_teacher_information import report_features
from scripts.probe_paper_actor_history import shared_network,repeat_latest
from scripts.evaluate_paper_actor_proposals import teacher_center
from scripts.report_paper_pairs import compute,panel
from scripts.audit_actor_attribution import STAGES


def static_features(obs,ap):
    return np.concatenate((observed(obs),ap.reshape(len(obs),-1)),axis=1)


class RepeatCurrentFrame(torch.nn.Module):
    def forward(self,obs):
        frames=obs.reshape(len(obs),4,-1)
        return frames[:,-1:].expand_as(frames).reshape_as(obs)


def decode(menu,order,ap,anchor,sequence,*,teacher=None,base_score=None,context_weights=None,update=True):
    """Peer counts are deviations from the anchor profile at physical AP IDs."""
    _,serve,protect=menu
    n_ap=serve.shape[-1]
    counts=np.zeros((2,n_ap))
    relations=np.stack((serve,protect),axis=2).astype(float)
    profile=np.full(len(order),anchor)
    contexts=np.empty((len(order),order.shape[1]*4))
    for i in sequence:
        local=counts[:,order[i]]
        # Let the count effect vary with the inverse transport budget and large-scale SNR.
        contexts[i]=np.concatenate((local,local[0:1]/ap[i,:,1],local[1:2]*ap[i,:,0]),axis=0).ravel()
        if teacher is not None:
            chosen=teacher[i]
        else:
            scores=base_score[i]+contexts[i]@context_weights
            chosen=int(scores.argmax()) if scores.max()>scores[anchor]+1e-7 else anchor
        profile[i]=chosen
        if update:
            counts+=relations[chosen,i]-relations[anchor,i]
    return profile,contexts


def labels(e,folder,v,seed):
    env,obs=configure(e,seed)
    core=env.env
    anchor=resolve_fixed_action(env,ANCHORS[v])[1]
    enc=np.eye(9,dtype=np.float32)
    rng=np.random.default_rng(np.random.SeedSequence([28891,seed-410000]))
    sampling=np.random.default_rng(np.random.SeedSequence([91387,seed-410000]))
    with np.load(folder/f"v{v}/s{seed}.npz") as f:
        expected,targets=f["obs"],f["relative_mbps"]
    features=[]
    for t in range(200):
        if t%20==19:
            j=t//20
            np.testing.assert_array_equal(expected[j],obs)
            draws=draw_channels(core._radio_report,core.antennas_per_ap,8,sampling)
            permutation=sampling.permutation(env.num_agent)
            menu=action_menu(core)
            y=targets[j]
            actions=np.where(y[:,anchor]<-1e-7,y.argmax(-1),anchor)
            if seed==410000 and j==0:
                _,_,oracle,_,check=search(core,draws,menu,anchor,permutation,"cuda",rounds=1,return_scores=True)
                np.testing.assert_array_equal(oracle,actions)
                np.testing.assert_allclose((check-check.max(-1,keepdims=True)).astype(np.float32),y,atol=1e-5)
            ap=report_features(core)
            _,context=decode(menu,core._candidate_ap_order(),ap,anchor,permutation,teacher=actions)
            features.append(np.column_stack((static_features(obs,ap),context)))
        else:
            actions=np.where(rng.random(env.num_agent)<.15,rng.integers(9,size=env.num_agent),anchor)
        obs,_,_,_=env.step(enc[actions])
    return np.concatenate(features),targets.reshape(-1,9)


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--calibration",action="store_true")
    parser.add_argument("--prior-only",action="store_true")
    parser.add_argument("--repeat-actor-frame",action="store_true",
                        help="repeat the current frame only on the PPO branch and compare with the recorded full-history deployment")
    parser.add_argument("--recenter-repeat",action="store_true",
                        help="center the intervened actor using repeated-frame teacher-training observations")
    a=parser.parse_args()
    if a.repeat_actor_frame and a.prior_only:
        parser.error("The actor-history intervention requires a PPO actor")
    if a.recenter_repeat and not a.repeat_actor_frame:
        parser.error("Recentering requires --repeat-actor-frame")
    torch.set_num_threads(1)
    teacher=ROOT/"analysis_outputs/paper_mobile/causal_teacher_training_v1"
    reg=read(teacher/"registration.json")
    assert reg["training_scenarios"]==list(range(410000,410016))
    calibration=ROOT/"analysis_outputs/paper_mobile/history_ablation_build/src/analysis_outputs/paper_mobile/matched_cal_20b895fc47"
    first=90600 if a.calibration else 90500
    scenarios=list(range(first,first+8))
    seeds=[353,467] if a.calibration else [137,251]
    originals={}
    if a.repeat_actor_frame:
        folder="sequential-decoder-calibration" if a.calibration else "sequential-decoder"
        with (ROOT/"reports/paper-mobile/development"/folder/"scenes.csv").open() as f:
            originals={(r["actor"],int(r["speed"]),int(r["train_seed"]),int(r["scenario"])):r
                       for r in csv.DictReader(f) if r["sequential"]=="1"}
        if len(originals)!=128:
            raise ValueError("Expected both original policies for every validation scenario")
    write(a.out/("prior-registration.json" if a.prior_only else "registration.json"),dict(train=reg["training_scenarios"],validation=scenarios,
          actor_free=a.prior_only,
          repeat_actor_frame=a.repeat_actor_frame,
          recenter_repeat=a.recenter_repeat,
          seeds=seeds,penalty=3,actor_logit_scale=5,permutation_seed=71104,anchors=ANCHORS,
          decoding="each UE conditions on earlier chosen peers; pending peers stay at anchor; common randomized order each slot",
          ablation="use same fitted weights and freeze the prefix at the anchor throughout"))
    rows=[]
    methods={}
    for v in (30,0,15,5):
        template=read(PANEL/f"v{v}/transformer_s137/evaluation.json")
        x,y=map(np.concatenate,zip(*(labels(template,teacher,v,s) for s in reg["training_scenarios"])))
        weights,bias=fit(x.astype(float),y.astype(float),3.)
        for actor in (("transformer",) if a.prior_only else ("transformer","track_mlp")):
            folder=PANEL
            if a.calibration:
                folder,=calibration.glob(f"mc_*_{actor}_0")
            for seed in (seeds[:1] if a.prior_only else seeds):
                e=read(folder/f"v{v}/{actor}_s{seed}/evaluation.json")
                assert e["evaluation_phase"]=="validation" and e["evaluation_seeds"]==scenarios
                env,_=configure(e,seed)
                net=None if a.prior_only else shared_network(env,e)
                center=None if net is None else teacher_center(net,teacher,v)
                nominal_center=center
                if a.recenter_repeat:
                    center=teacher_center(torch.nn.Sequential(RepeatCurrentFrame(),net),teacher,v)
                for sequential in ((True,) if a.prior_only or a.repeat_actor_frame else (False,True)):
                    scenes=[]
                    full_scenes=[]
                    for scene in e["scenarios"]:
                        sid=scene["scenario_seed"]
                        env,obs=configure(e,sid)
                        core=env.env
                        assert initial_state_digest(env)==scene["initial_state_digest"]
                        anchor=resolve_fixed_action(env,ANCHORS[v])[1]
                        rng=np.random.default_rng([71104,sid])
                        enc=np.eye(9,dtype=np.float32)
                        total=changed=0.
                        altered=0
                        for _ in range(200):
                            ap=report_features(core)
                            static=static_features(obs,ap)
                            base=static@weights[:static.shape[1]]+bias
                            if net is not None:
                                actor_obs=repeat_latest(obs) if a.repeat_actor_frame else obs
                                residual=5*(net(torch.from_numpy(actor_obs)).numpy()-center)
                                if a.repeat_actor_frame:
                                    nominal=base+5*(net(torch.from_numpy(obs)).numpy()-nominal_center)
                                base=base+residual
                            seq=rng.permutation(env.num_agent)
                            if sequential:
                                menu,order=action_menu(core),core._candidate_ap_order()
                                actions,_=decode(menu,order,ap,anchor,seq,
                                                base_score=base,context_weights=weights[static.shape[1]:])
                                if a.repeat_actor_frame:
                                    other,_=decode(menu,order,ap,anchor,seq,base_score=nominal,
                                                   context_weights=weights[static.shape[1]:])
                                    altered+=np.count_nonzero(other!=actions)
                            else:
                                actions=np.where(base.max(1)>base[:,anchor]+1e-7,base.argmax(1),anchor)
                            changed+=np.count_nonzero(actions!=anchor)
                            obs,_,_,infos=env.step(enc[actions])
                            total+=sum(i["inst_rate"] for i in infos)/1e6
                        rate=total/200
                        rows.append(dict(speed=v,actor="none" if a.prior_only else actor,train_seed="" if a.prior_only else seed,scenario=sid,sequential=int(sequential),
                                         digest=scene["initial_state_digest"],rate_mbps=rate,nonanchor_decisions=int(changed)))
                        scenes.append(scene|{"sum_rate_mbps":rate})
                        if a.repeat_actor_frame:
                            full=originals[actor,v,seed,sid]
                            assert full["digest"]==scene["initial_state_digest"]
                            rows[-1]["changed_vs_full_on_same_state"]=int(altered)
                            full_scenes.append(scene|{"sum_rate_mbps":float(full["rate_mbps"])})
                    methods.setdefault((actor,sequential),{})[v,seed]=e|{"scenarios":scenes,"sum_rate_mbps":np.mean([s["sum_rate_mbps"] for s in scenes])}
                    if a.repeat_actor_frame:
                        methods.setdefault((actor,"full"),{})[v,seed]=e|{"scenarios":full_scenes,"sum_rate_mbps":np.mean([s["sum_rate_mbps"] for s in full_scenes])}
            print(v,actor,flush=True)
        with (a.out/("no-actor.csv" if a.prior_only else "scenes.csv")).open("w",newline="") as f:
            wr=csv.DictWriter(f,fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
    if a.prior_only:
        return
    if a.repeat_actor_frame:
        results={actor:compute(methods[actor,"full"],methods[actor,True])[0] for actor in ("transformer","track_mlp")}
        results["matched_without_history"]=compute(methods["transformer",True],methods["track_mlp",True])[0]
        write(a.out/"paired.json",results)
        return
    tf=methods["transformer",True]
    original=STAGES["independent_original"]["panel"]
    if a.calibration:
        original,=calibration.glob("mc_*_original_0")
    write(a.out/"paired.json",{key:compute(tf,ref)[0] for key,ref in (("matched_mlp",methods["track_mlp",True]),
          ("static_prefix_tf",methods["transformer",False]),("paper",panel(original,"original")))})


if __name__=="__main__":
    main()
