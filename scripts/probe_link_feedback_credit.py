"""Test how much delayed link-quality feedback helps predict focal counterfactual returns."""
import argparse
import csv
import io
import zipfile
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.runtime_env import normalize_thread_environment
normalize_thread_environment()
import numpy as np
import torch
from run_mobile_study import write
from evaluate_iicms import resolve_fixed_action
from scripts.replay_sequential_credit import archived_actor
from scripts.train_sequential_credit import (ANCHORS,action_menu,base_scores,branches,configure,
                                              report_features,score_profiles)
from scripts.probe_causal_score_regression import fit
from scripts.diagnose_sequential_credit_ranking import select_with_default

TRAIN=range(451000,451016)
CHECK=range(451016,451024)


def feedback(core):
    report=core._radio_report
    if report.ready_at>core._radio.time+1e-9:
        raise ValueError("Report has not arrived")
    metrics=report.metrics
    if not metrics:
        return np.zeros((core.agent_num,9))
    noise=core._radio.noise
    return np.column_stack((np.ones(core.agent_num),np.log1p(metrics["signal"]/noise),
                            np.log1p(metrics["interference"]/noise),np.log1p(metrics["sinr"]),
                            np.log1p(metrics["rate"]/1e6),np.log1p(metrics["rate_pre"]/1e6),
                            metrics["applied_mode_shares"]))


def collect(e,v,scene,net,center,w,b,*,use_prior=False):
    env,obs=configure(e,scene)
    core=env.env
    n=env.num_agent
    anchor=resolve_fixed_action(env,ANCHORS[v])[1]
    enc=np.eye(9,dtype=np.float32)
    rng=np.random.default_rng([71104,scene])
    choose=np.random.default_rng([77041,scene])
    draws=np.random.default_rng([51591,scene])
    original=core._radio.channel_pair
    pair=None
    def capture(start,end):
        nonlocal pair
        pair=original(start,end)
        return pair
    core._radio.channel_pair=capture
    history=np.zeros((n,4,9))
    rows=[]
    for step in range(200):
        history[:,:-1]=history[:,1:].copy()
        history[:,-1]=feedback(core)
        ap=report_features(core)
        base=base_scores(net,center,w,b,obs,ap)
        inspect=step%20==19
        focal=choose.choice(n,8,replace=False) if inspect else ()
        order=core._candidate_ap_order()
        menu=action_menu(core)
        profiles,ctx,logits=branches(menu,order,ap,anchor,rng.permutation(n),base,w[-20:],np.zeros((20,9)),focal=focal)
        if inspect:
            fixed=np.column_stack((ap.reshape(n,-1),ctx,logits))[focal]
            hist=history[focal].copy()
            defaults=profiles[0,focal]
            prior=np.zeros((len(focal),9))
            if use_prior:
                from scripts.probe_paper_causal_channel_search import draw_channels
                # The same independent channel pairs score all focal choices.
                for _ in range(4):
                    estimate,synthetic=draw_channels(core._radio_report,core.antennas_per_ap,8,draws)
                    scores=np.concatenate([score_profiles(core,menu,group,estimate,synthetic,"cuda")
                                           for group in np.array_split(profiles[1:],4)]).reshape(len(focal),9)
                    prior+=(scores-scores[np.arange(len(focal)),defaults,None])/4
        obs,_,_,info=env.step(enc[profiles[0]])
        if inspect:
            q=score_profiles(core,menu,profiles[1:],pair[0][None],pair[1][None],"cuda").reshape(8,9)
            actual=sum(i["inst_rate"] for i in info)/1e6
            np.testing.assert_allclose(q[np.arange(8),defaults],actual,atol=1e-7,rtol=1e-9)
            rows.append((fixed,hist,q-actual,defaults,prior))
    return tuple(np.concatenate(x) for x in zip(*rows))


def features(x,h,frames):
    return np.column_stack((x,h[:,-frames:].reshape(len(x),-1))) if frames else x


def main():
    torch.set_num_threads(1)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channel-prior",action="store_true")
    args=parser.parse_args()
    base=ROOT/"reports/paper-mobile/development"
    out=base/("link-feedback-channel-prior" if args.channel_prior else "link-feedback-credit")
    out.mkdir(exist_ok=True)
    write(out/"registration.json",dict(train=list(TRAIN),diagnostic=list(CHECK),actor="initial sequential Transformer seed 137",
          query_steps=list(range(19,200,20)),users_per_query=8,frames=[0,1,4],ridge_penalty=3,channel_prior_samples=32 if args.channel_prior else 0,
          target="nine realized focal deviations with greedy peer reactions, scored offline on the same channel",
          feedback="arrived per-UE signal, interference, SINR, delivered and air rates, applied mode and availability",
          shared_features="per AP SNR capacity utilization competition, sequential peer context and nine initial actor scores"))
    results=[]
    with zipfile.ZipFile(base/"sequential-credit/policies.zip") as z:
        for v in (30,0,15,5):
            e,net,center,_=archived_actor(z,v,137,"transformer",initial=True)
            with np.load(io.BytesIO(z.read(f"ridge/{v}.npz"))) as ridge:
                w,b=ridge["weights"],ridge["bias"]
            train=[collect(e,v,s,net,center,w,b,use_prior=args.channel_prior) for s in TRAIN]
            x,h,y,_,prior=[np.concatenate(t) for t in zip(*train)]
            models={f:fit(features(x,h,f),y-prior,3.) for f in (0,1,4)}
            for scene in CHECK:
                x0,h0,y0,default,prior0=collect(e,v,scene,net,center,w,b,use_prior=args.channel_prior)
                if args.channel_prior:
                    direct=select_with_default(prior0,default)
                    results.append(dict(speed=v,scene=scene,frames=-1,queries=len(y0),
                                        gain_mbps=y0[np.arange(len(y0)),direct].mean(),
                                        oracle_gain_mbps=y0.max(1).mean(),changed=int(np.sum(direct!=default))))
                for f,(weights,intercept) in models.items():
                    choices=select_with_default(prior0+features(x0,h0,f)@weights+intercept,default)
                    gain=y0[np.arange(len(y0)),choices]
                    results.append(dict(speed=v,scene=scene,frames=f,queries=len(gain),gain_mbps=gain.mean(),
                                        oracle_gain_mbps=y0.max(1).mean(),changed=int(np.sum(choices!=default))))
            with (out/"scenes.csv").open("w",newline="") as stream:
                writer=csv.DictWriter(stream,fieldnames=list(results[0]))
                writer.writeheader()
                writer.writerows(results)
            print(v,[np.mean([r["gain_mbps"] for r in results if r["speed"]==v and r["frames"]==f]) for f in models],flush=True)


if __name__=="__main__":
    main()
