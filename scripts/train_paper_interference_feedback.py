"""Estimate focal mode/size effects from training-only radio replays and arrived feedback."""
from argparse import ArgumentParser, Namespace
import csv
import hashlib
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.runtime_env import normalize_thread_environment
normalize_thread_environment()
import numpy as np
import torch
from evaluate_iicms import IICMSMobileDiscreteActionEnv, initial_state_digest, resolve_fixed_action
from run_mobile_study import read,write
from scripts.evaluate_paper_actor_proposals import score_profiles
from scripts.probe_paper_causal_channel_search import action_menu
from scripts.probe_causal_score_regression import fit,observed
from scripts.probe_teacher_information import report_features
from scripts.probe_paper_actor_history import shared_network

SPEEDS=(0,5,15,30)
TRAIN=range(430000,430016)
CHECK=range(430016,430020)
SCENES=range(90500,90508)
ANCHORS={0:"CB_L5",5:"CB_L5",15:"CB_L5",30:"NC"}
PANEL=ROOT/"analysis_outputs/paper_mobile/history_ablation_build/src/analysis_outputs/paper_mobile/credit_551532706a_f4/credit_551532706a_f4_p0"


def information(core,obs):
    report=core._radio_report
    if report.ready_at>core._radio.time+1e-9:
        raise ValueError("Report has not arrived")
    order=core._candidate_ap_order()
    basic=np.concatenate((observed(obs),report_features(core).reshape(len(obs),-1)),axis=-1)
    shape=(len(obs),core.ap_num)
    leakage=report.metrics.get("ap_interference",np.zeros(shape))
    per_ap=np.take_along_axis(leakage,order,axis=1)
    interference=np.log1p(per_ap/core._radio.noise)
    return basic,interference


def configure(e,seed):
    env=IICMSMobileDiscreteActionEnv()
    env.configure(Namespace(**(e["config"]|{"seed":seed})))
    return env,env.reset()


def collect(e,v,seed):
    env,obs=configure(e,seed)
    core=env.env
    anchor=resolve_fixed_action(env,ANCHORS[v])[1]
    rng=np.random.default_rng(np.random.SeedSequence([16371,seed]))
    radio=core._radio
    original=radio.channel_pair
    pair=None
    def capture(start,end):
        nonlocal pair
        pair=original(start,end)
        return pair
    radio.channel_pair=capture
    rows=[]
    count=env.num_agent
    encoded=np.eye(9,dtype=np.float32)
    profiles=np.full((count,9,count),anchor)
    profiles[np.arange(count)[:,None],np.arange(9),np.arange(count)[:,None]]=np.arange(9)
    for t in range(200):
        if t%20==19:
            # Store decision inputs before the real transition. Replay only labels.
            basic,extra=information(core,obs)
            menu=action_menu(core)
            inputs=obs.copy()
            obs,_,_,infos=env.step(encoded[np.full(count,anchor)])
            scores=np.concatenate([score_profiles(core,menu,chunk,pair[0][None],pair[1][None],"cuda")
                                   for chunk in np.array_split(profiles.reshape(-1,count),9)]).reshape(count,9)
            actual=sum(i["inst_rate"] for i in infos)/1e6
            np.testing.assert_allclose(scores[:,anchor],actual,rtol=1e-9,atol=1e-7)
            rows.append((basic,extra,scores-scores[:,anchor,None],inputs))
        else:
            actions=np.where(rng.random(count)<.15,rng.integers(9,size=count),anchor)
            obs,_,_,_=env.step(encoded[actions])
    return tuple(np.concatenate(values) for values in zip(*rows))


@torch.inference_mode()
def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    torch.set_num_threads(1)
    settings=dict(training=list(TRAIN),diagnostic=list(CHECK),evaluation=list(SCENES),seeds=[137,251],
                  speeds=list(SPEEDS),anchors=ANCHORS,steps=200,query_steps=list(range(19,200,20)),
                  features="four AP-aligned history frames + causal AP summaries; feedback arm adds log1p(last reported AP interference / noise), ranked by current candidate AP identity",
                  targets="after each anchor training transition, replay each unilateral action with shared realized channel and fixed peer actions",
                  ridge_penalty=3,ppo_logit_coefficient=5,training_cost_per_speed="3200 environment steps plus 160 x 270 counterfactual profiles; 800 separate diagnostic steps",
                  source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    write(a.out/"registration.json",settings)
    rows,diagnostics=[],[]
    for v in SPEEDS:
        template=read(PANEL/f"v{v}/transformer_s137/evaluation.json")
        groups=[collect(template,v,s) for s in (*TRAIN,*CHECK)]
        basic,extra,y,raw=(np.stack(parts) for parts in zip(*groups))
        center_inputs=torch.from_numpy(raw[:len(TRAIN)].reshape(-1,64))
        for feedback in (0,1):
            x=np.concatenate((basic,extra),axis=-1) if feedback else basic
            w,b=fit(x[:16].reshape(-1,x.shape[-1]).astype(float),y[:16].reshape(-1,9),3.)
            np.savez(a.out/f"score_v{v}_feedback{feedback}.npz",weights=w,bias=b)
            predicted=(x[16:]@w+b).argmax(-1)
            regret=y[16:].max(-1)-np.take_along_axis(y[16:],predicted[...,None],axis=-1)[...,0]
            diagnostics.extend(dict(speed=v,feedback=feedback,scene=s,regret_mbps=float(val))
                               for s,val in zip(CHECK,regret.mean(1)))
            for seed in (137,251):
                for actor in ("transformer","track_mlp"):
                    e=read(PANEL/f"v{v}/{actor}_s{seed}/evaluation.json")
                    assert e["evaluation_phase"]=="validation" and e["evaluation_seeds"]==list(SCENES)
                    env,_=configure(e,seed)
                    net=shared_network(env,e)
                    center=torch.cat([net(t) for t in center_inputs.split(256)]).mean(0).numpy()
                    for scene in e["scenarios"]:
                        sid=scene["scenario_seed"]
                        env,obs=configure(e,sid)
                        digest=initial_state_digest(env)
                        assert digest==scene["initial_state_digest"]
                        total=0.
                        for _ in range(200):
                            base,z=information(env.env,obs)
                            features=np.concatenate((base,z),axis=-1) if feedback else base
                            actions=(features@w+b+5*(net(torch.as_tensor(obs)).numpy()-center)).argmax(-1)
                            obs,_,_,infos=env.step(np.eye(9,dtype=np.float32)[actions])
                            total+=sum(i["inst_rate"] for i in infos)/1e6
                        rows.append(dict(speed=v,train_seed=seed,scenario=sid,actor=actor,feedback=feedback,
                                         rate_mbps=total/200,digest=digest))
            print(v,feedback,"held-out focal regret",float(regret.mean()),flush=True)
        for name,records in (("scenes",rows),("diagnostics",diagnostics)):
            with (a.out/f"{name}.csv").open("w",newline="") as f:
                writer=csv.DictWriter(f,fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)


if __name__=="__main__":
    main()
