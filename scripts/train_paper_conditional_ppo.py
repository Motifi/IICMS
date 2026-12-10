"""Fine-tune shared MAPPO using all focal-action returns after a simulated training transition."""
from argparse import ArgumentParser
import csv
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.runtime_env import normalize_thread_environment
normalize_thread_environment()
import numpy as np
import torch
from run_mobile_study import write
from scripts.train_paper_interference_feedback import PANEL,configure
from scripts.train_prior_residual_ppo import development_cell,load_registered_models,policy_logits,critic_values
from scripts.evaluate_paper_actor_proposals import score_profiles,teacher_center
from scripts.probe_paper_causal_channel_search import action_menu
from scripts.probe_causal_score_regression import observed
from scripts.probe_teacher_information import report_features
from evaluate_iicms import initial_state_digest

BASE=ROOT/"analysis_outputs/paper_mobile"


def conditional_loss(logits,old_log,q,clip,entropy_coef):
    old=old_log.exp()
    advantage=q-(old*q).sum(-1,keepdim=True)
    scale=(old*advantage.square()).sum(-1).mean().sqrt().clamp_min(1e-6)
    advantage=advantage/scale
    log=logits.log_softmax(-1)
    ratio=(log-old_log).exp()
    surrogate=torch.minimum(ratio*advantage,ratio.clamp(1-clip,1+clip)*advantage)
    entropy=-(log.exp()*log).sum(-1).mean()
    return -(old*surrogate).sum(-1).mean()-entropy_coef*entropy


def offset(core,obs,w,b,center):
    x=np.concatenate((observed(obs),report_features(core).reshape(len(obs),-1)),axis=-1)
    return torch.from_numpy(((x@w+b)/5-center).astype(np.float32))


def run_cell(v,seed,actor_name,steps,out):
    e=development_cell(PANEL,actor_name,v,seed)
    cfg=e["config"]
    assert cfg["qos_penalty_weight"]==0 and cfg["gamma"]==0
    torch.manual_seed(seed)
    env,_=configure(e,440000)
    actor,critic=load_registered_models(e,env)
    net=torch.nn.Sequential(actor.base,actor.act.action_out.linear).eval()
    center=teacher_center(net,BASE/"causal_teacher_training_v1",v)
    with np.load(BASE/"causal_score_regression_checked"/f"score_v{v}_extra1.npz") as p:
        w,b=p["weights"],p["bias"]
    ao=torch.optim.Adam(net.parameters(),lr=cfg["lr"])
    co=torch.optim.Adam(critic.parameters(),lr=cfg["critic_lr"])
    rng=np.random.default_rng([seed,v])
    order=rng.permutation(np.arange(440000,440016))
    enc=np.eye(9,dtype=np.float32)
    curve=[]
    for update in range(steps//400):
        local,prior,old,q,states,returns=[],[],[],[],[],[]
        for ep in range(2):
            env,obs=configure(e,int(order[(2*update+ep)%len(order)]))
            core=env.env
            actual_draw=core._radio.channel_pair
            pair=None
            def capture(start,end):
                nonlocal pair
                pair=actual_draw(start,end)
                return pair
            core._radio.channel_pair=capture
            for _ in range(200):
                x=torch.from_numpy(obs)
                z=offset(core,obs,w,b,center)
                with torch.no_grad():
                    log=(net(x)+z).log_softmax(-1)
                uniforms=rng.random(len(obs))
                actions=(uniforms[:,None]>log.exp().numpy().cumsum(axis=1)).sum(1).clip(max=8)
                focus=rng.choice(len(obs),2,replace=False)
                menu=action_menu(core)
                profiles=np.tile(actions,(2,9,1))
                profiles[np.arange(2)[:,None],np.arange(9),focus[:,None]]=np.arange(9)
                states.append(x.flatten())
                local.append(x[focus])
                prior.append(z[focus])
                old.append(log[focus])
                obs,rewards,_,infos=env.step(enc[actions])
                reward=sum(i["inst_rate"] for i in infos)/1e6
                np.testing.assert_allclose(np.mean(rewards),reward,rtol=1e-6)
                values=score_profiles(core,menu,profiles.reshape(18,-1),pair[0][None],pair[1][None],"cuda").reshape(2,9)
                np.testing.assert_allclose(values[np.arange(2),actions[focus]],reward,rtol=1e-9,atol=1e-7)
                q.append(torch.tensor(values,dtype=torch.float32))
                returns.append(reward)
        x,z,old_log,values=map(torch.cat,(local,prior,old,q))
        states=torch.stack(states)
        targets=torch.tensor(returns,dtype=torch.float32)
        for _ in range(cfg["ppo_epoch"]):
            for chunk in torch.randperm(len(targets)).tensor_split(cfg["num_mini_batch"]):
                idx=(2*chunk[:,None]+torch.arange(2)).flatten()
                loss=conditional_loss(net(x[idx])+z[idx],old_log[idx],values[idx],cfg["clip_param"],cfg["entropy_coef"])
                ao.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),cfg["max_grad_norm"])
                ao.step()
                vl=(critic_values(critic,states[chunk]).flatten()-targets[chunk]).square().mean()/2
                co.zero_grad()
                vl.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(),cfg["max_grad_norm"])
                co.step()
        curve.append(dict(env_steps=400*(update+1),team_mbps=np.mean(returns),actor_loss=loss.item()))
    rows=[]
    for scene in e["scenarios"]:
        sid=scene["scenario_seed"]
        env,obs=configure(e,sid)
        digest=initial_state_digest(env)
        assert digest==scene["initial_state_digest"]
        rates=[]
        for _ in range(200):
            with torch.no_grad():
                actions=(net(torch.from_numpy(obs))+offset(env.env,obs,w,b,center)).argmax(-1).numpy()
            obs,_,_,infos=env.step(enc[actions])
            rates.append(sum(i["inst_rate"] for i in infos)/1e6)
        rows.append(dict(speed=v,train_seed=seed,actor=actor_name,scenario=sid,digest=digest,rate_mbps=np.mean(rates)))
    torch.save(dict(model=net.state_dict(),center=torch.from_numpy(center)),out/f"v{v}_{actor_name}_s{seed}.pt")
    return rows,curve


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--steps",type=int,default=1600)
    a=p.parse_args()
    if a.steps<=0 or a.steps%400 or a.out.exists():
        p.error("Specify a fresh output directory and a positive multiple of 400 training steps")
    torch.set_num_threads(1)
    write(a.out/"registration.json",dict(steps=a.steps,focal_users=2,counterfactual_profiles_per_step=18,
        seeds=[137,251],training_pool=list(range(440000,440016)),evaluation=list(range(90500,90508)),
        initial_checkpoint_steps=9600,prior_penalty=3,score_temperature=5,
        rule="old-policy weighted clipped objective over every focal action, peers sampled from old policy; conditional baseline and common MLP critic trained on factual returns"))
    rows=[]
    for v in (30,0,15,5):
        for s in (137,251):
            for actor in ("track_mlp","transformer"):
                result,curve=run_cell(v,s,actor,a.steps,a.out)
                rows.extend(result)
                write(a.out/f"curve_v{v}_{actor}_s{s}.json",curve)
                with (a.out/"scenes.csv").open("w",newline="") as f:
                    writer=csv.DictWriter(f,fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                print(v,s,actor,np.mean([r["rate_mbps"] for r in result]),flush=True)


if __name__=="__main__":
    main()
