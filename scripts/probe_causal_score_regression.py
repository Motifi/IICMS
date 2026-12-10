"""Test whether a regularized score predictor can convert local causal information into closed-loop rate."""
from argparse import ArgumentParser, Namespace
import csv
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.runtime_env import normalize_thread_environment
normalize_thread_environment()
import numpy as np
import torch
from algorithms.utils.paper_track_features import track_token_features,masked_track_rows
from evaluate_iicms import IICMSMobileDiscreteActionEnv,initial_state_digest,resolve_fixed_action
from run_mobile_study import read,write
from scripts.probe_teacher_information import examples,report_features


def fit(x,y,penalty):
    mean=x.mean(0)
    scale=x.std(0).clip(.02)
    z=(x-mean)/scale
    center=y.mean(0)
    gram=z.T@z
    gram.flat[::len(gram)+1]+=len(x)*penalty
    weights=np.linalg.solve(gram,z.T@(y-center))/scale[:,None]
    return weights,center-mean@weights


def fold_costs(x,y,grid):
    # Caching per-trajectory sufficient statistics avoids rebuilding nearly the
    # same design matrix for every held-out scenario and ridge penalty.
    xx=x.transpose(0,2,1)@x
    xy=x.transpose(0,2,1)@y
    sums=x.sum(1)
    targets=y.sum(1)
    result={a:[] for a in grid}
    n=(len(x)-1)*x.shape[1]
    for j in range(len(x)):
        mean=(sums.sum(0)-sums[j])/n
        center=(targets.sum(0)-targets[j])/n
        covariance=(xx.sum(0)-xx[j])/n-np.outer(mean,mean)
        scale=np.sqrt(covariance.diagonal().clip(0)).clip(.02)
        cross=((xy.sum(0)-xy[j])/n-np.outer(mean,center))/scale[:,None]
        eigen,vectors=np.linalg.eigh(covariance/np.outer(scale,scale))
        projected=vectors.T@cross
        design=((x[j]-mean)/scale)@vectors
        for alpha in grid:
            scores=(design/(eigen+alpha))@projected+center
            pred=scores.argmax(-1)
            result[alpha].append(-y[j,np.arange(len(pred)),pred].mean())
    return {a:np.mean(errors) for a,errors in result.items()}


def inputs(history,extra,enriched):
    # Keep UE histories and candidate ranks aligned with the teacher-information probe.
    return np.concatenate([history,extra],axis=-1) if enriched else history


def observed(obs):
    frames=torch.as_tensor(obs).reshape(len(obs),4,16)
    tokens,mask=track_token_features(frames)
    return masked_track_rows(tokens,mask).flatten(1).numpy()


def deploy(e,model,enriched,anchor_name):
    output=[]
    for scene in e["scenarios"]:
        env=IICMSMobileDiscreteActionEnv()
        env.configure(Namespace(**(e["config"]|{"seed":scene["scenario_seed"]})))
        obs=env.reset()
        assert initial_state_digest(env)==scene["initial_state_digest"]
        anchor=resolve_fixed_action(env,anchor_name)[1]
        enc=np.eye(9,dtype=np.float32)
        total,changed=0.,0
        for _ in range(200):
            x=inputs(observed(obs),report_features(env.env).reshape(env.num_agent,-1),enriched)
            score=x@model[0]+model[1]
            action=score.argmax(-1)
            # Preserve the anchor on numerically indistinguishable alternatives.
            action=np.where(score.max(-1)>score[:,anchor]+1e-6,action,anchor)
            changed+=int((action!=anchor).sum())
            obs,_,_,infos=env.step(enc[action])
            total+=sum(info["inst_rate"] for info in infos)/1e6
        output.append(dict(speed=e["config"]["ue_speed"],scenario=scene["scenario_seed"],extra=enriched,
                           rate_mbps=total/200,gain_over_fixed_mbps=total/200-scene["sum_rate_mbps"],
                           departures_from_anchor=changed))
    return output


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("labels",type=Path)
    p.add_argument("reference_development",type=Path)
    p.add_argument("fixed_panel",type=Path)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    torch.set_num_threads(1)
    reg=read(a.labels/"registration.json")
    assert reg["training_scenarios"]==list(range(410000,410016))
    speeds=(0,5,15,30)
    grid=(.03,.3,3.)
    write(a.out/"registration.json",dict(grid=grid,train=reg["training_scenarios"],diagnostic=reg["diagnostic_scenarios"],
          chooser="global ridge penalty minimizing estimated action regret in leave-one-training-scene-out folds",
          deployments=list(range(90500,90508)),speeds=speeds,
          scope="causal diagnostic policy; teacher cost additional to ordinary PPO; no PPO updates"))
    data,costs={},{}
    for v in speeds:
        e=read(a.reference_development/f"v{v}/transformer_s137/evaluation.json")
        anchor=reg["anchors"][str(v)]
        groups=[examples(e,a.labels,v,s,anchor) for s in reg["training_scenarios"]+reg["diagnostic_scenarios"]]
        ref=read(a.fixed_panel/f"v{v}/{anchor}/evaluation.json")
        assert ref["evaluation_seeds"]==list(range(90500,90508)) and ref["evaluation_phase"]=="validation"
        for enriched in (False,True):
            x=np.stack([inputs(h.numpy(),z.numpy(),enriched) for h,z,_ in groups]).astype(float)
            y=np.stack([s.numpy() for _,_,s in groups]).astype(float)
            data[v,enriched]=(x,y,ref,anchor)
            for alpha,value in fold_costs(x[:16],y[:16],grid).items():
                costs[v,enriched,alpha]=value
        print("fitted",v,flush=True)
    rows,choices=[],[]
    for enriched in (False,True):
        average={alpha:np.mean([costs[v,enriched,alpha] for v in speeds]) for alpha in grid}
        alpha=min(grid,key=lambda k:(average[k],-k))
        for v in speeds:
            x,y,ref,anchor=data[v,enriched]
            model=fit(x[:16].reshape(-1,x.shape[-1]),y[:16].reshape(-1,9),alpha)
            pred=(x[16:]@model[0]+model[1]).argmax(-1)
            regret=-np.take_along_axis(y[16:],pred[...,None],axis=-1).mean()
            choices.append(dict(speed=v,extra=enriched,penalty=alpha,diagnostic_regret_mbps=regret,
                                cv_grid={str(k):average[k] for k in grid}))
            np.savez(a.out/f"score_v{v}_extra{int(enriched)}.npz",weights=model[0],bias=model[1])
            rows.extend(deploy(ref,model,enriched,anchor))
            print("evaluated",v,enriched,flush=True)
    write(a.out/"selection.json",choices)
    with (a.out/"scenes.csv").open("w",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()
