"""PPO update for a sequential peer-context readout, including downstream reactions in credit assignment."""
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
from scripts.probe_sequential_ppo_actor import labels,fit,static_features,report_features,teacher_center,shared_network
from scripts.train_paper_interference_feedback import configure,ANCHORS,PANEL
from scripts.probe_paper_causal_channel_search import action_menu
from scripts.evaluate_paper_actor_proposals import score_profiles
from scripts.train_paper_conditional_ppo import conditional_loss
from scripts.report_paper_pairs import compute,panel
from scripts.audit_actor_attribution import STAGES
from evaluate_iicms import initial_state_digest,resolve_fixed_action


def branches(menu,order,ap,anchor,sequence,base,peer,adapter,uniforms=None,focal=()):
    n=len(order)
    width=base.shape[-1]
    batches=1+len(focal)*width
    relation=np.stack(menu[1:],axis=2).astype(float)
    in_use=np.zeros((batches,2,relation.shape[-1]))
    actions=np.full((batches,n),anchor)
    context=np.empty((n,adapter.shape[0]))
    ranks=order.shape[1]
    power_context=adapter.shape[0]==peer.shape[0]+2*ranks
    if not power_context and adapter.shape[0]!=peer.shape[0]:
        raise ValueError("Unexpected sequential decoder dimensions")
    if power_context:
        anchor_served=relation[anchor,:,0].sum(axis=0)
    conditional=np.empty_like(base)
    for u in sequence:
        loads=in_use[:,:,order[u]]
        ctx=np.concatenate((loads,loads[:,0:1]/ap[u,:,1],loads[:,1:2]*ap[u,:,0]),axis=1).reshape(batches,-1)
        transformed=np.clip(ctx/4,-4,4)
        if power_context:
            # Evaluate the AP stream count excluding this UE's assumed anchor action.
            others=(anchor_served[order[u]]+loads[:,0,:]-relation[anchor,u,0,order[u]])
            share=1/(1+others)
            diluted=np.where(others>0,share/np.maximum(others,1),0)
            transformed=np.concatenate((transformed,share,diluted),axis=1)
        scores=(base[u]+ctx@peer)/5+transformed@adapter
        context[u]=transformed[0]
        conditional[u]=scores[0]
        if uniforms is None:
            choice=np.where(scores.max(1)>scores[:,anchor]+2e-8,scores.argmax(1),anchor)
        else:
            exp=np.exp(scores-scores.max(1,keepdims=True))
            choice=(uniforms[u]>(exp/exp.sum(1,keepdims=True)).cumsum(1)).sum(1).clip(max=width-1)
        for j,target in enumerate(focal):
            if target==u:
                choice[1+j*width:1+(j+1)*width]=np.arange(width)
        actions[:,u]=choice
        in_use+=relation[choice,u]-relation[anchor,u]
    return actions,context,conditional


@torch.no_grad()
def base_scores(net,center,w,b,obs,ap):
    x=static_features(obs,ap)
    return x@w[:x.shape[1]]+b+5*(net(torch.from_numpy(obs)).detach().numpy()-center)


def centered_score(net,observations,bank,offset=0):
    return (offset+net(observations))-net(bank).mean(0)


def centering_bank(teacher,v):
    # Fix the same sixteen observations per training scene for every model and update.
    samples=[]
    for sid in range(410000,410016):
        with np.load(teacher/f"v{v}/s{sid}.npz",allow_pickle=False) as data:
            obs=data["obs"].reshape(-1,64)
            samples.append(obs[np.linspace(0,len(obs)-1,16,dtype=int)])
    return torch.from_numpy(np.concatenate(samples))


def mode_size_loss(logits, old_log, q, mode_ids, clip, entropy_coef):
    """Clip mode selection and size selection separately using the same nine team rates."""
    log = logits.log_softmax(-1)
    old = old_log.exp()
    value = (old * q).sum(-1, keepdim=True)
    scale = (old * (q - value).square()).sum(-1).mean().sqrt().clamp_min(1e-6)
    objective = torch.zeros_like(value)

    def clipped(log_ratio, advantage):
        ratio = log_ratio.exp()
        return torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage)

    for mode in mode_ids.unique():
        mask = mode_ids == mode
        old_mode = old_log[:, mask].logsumexp(-1, keepdim=True)
        new_mode = log[:, mask].logsumexp(-1, keepdim=True)
        old_size = old_log[:, mask] - old_mode
        mode_q = (old_size.exp() * q[:, mask]).sum(-1, keepdim=True)
        objective = objective + old_mode.exp() * clipped(new_mode - old_mode, (mode_q - value) / scale)
        size_ratio = log[:, mask] - new_mode - old_size
        objective = objective + (old[:, mask] * clipped(size_ratio, (q[:, mask] - mode_q) / scale)).sum(-1, keepdim=True)
    return -objective.mean() + entropy_coef * (log.exp() * log).sum(-1).mean()


def cell(v,seed,actor,w,b,teacher,steps,*,train_backbone=False,center_updates=False,greedy_credit=False,split_credit=False,power_context=False):
    e=read(PANEL/f"v{v}/{actor}_s{seed}/evaluation.json")
    assert e["evaluation_phase"]=="validation" and e["evaluation_seeds"]==list(range(90500,90508))
    env,_=configure(e,seed)
    net=shared_network(env,e)
    with torch.no_grad():
        center=teacher_center(net,teacher,v)
        if center_updates:
            bank=centering_bank(teacher,v)
            initial_center=center.copy()
            initial_bank_mean=net(bank).mean(0)
    n=env.num_agent
    mode_ids=torch.tensor([m for m,_ in env.env.joint_actions])
    peer=w[-20:]
    ranks=env.env._candidate_ap_order().shape[1]
    matrix=torch.nn.Parameter(torch.zeros((len(peer)+2*ranks*int(power_context),9)))
    groups=[dict(params=[matrix],lr=.001)]
    if train_backbone:
        groups.append(dict(params=list(net.parameters()),lr=.0001))
    optim=torch.optim.Adam(groups)
    parameters=[param for group in groups for param in group["params"]]
    rng=np.random.default_rng([seed,v,5301])
    generator=torch.Generator().manual_seed(seed)
    scenes=rng.permutation(np.arange(450000,450016))
    enc=np.eye(9,dtype=np.float32)
    curve=[]
    for update in range(steps//400):
        contexts,logits,qs,rewards=[],[],[],[]
        focal_observations=[]
        old_matrix=matrix.detach().numpy().copy()
        for episode in range(2):
            env,obs=configure(e,int(scenes[2*update+episode]))
            core=env.env
            anchor=resolve_fixed_action(env,ANCHORS[v])[1]
            actual=core._radio.channel_pair
            draw=None
            def capture(start,end):
                nonlocal draw
                draw=actual(start,end)
                return draw
            core._radio.channel_pair=capture
            for _ in range(200):
                menu=action_menu(core)
                ap=report_features(core)
                base=base_scores(net,center,w,b,obs,ap)
                focal=rng.choice(n,2,replace=False)
                sequence=rng.permutation(n)
                uniforms=rng.random(n)  # Preserve focal users and UE order across treatment arms.
                actions,ctx,conditional=branches(menu,core._candidate_ap_order(),ap,anchor,sequence,
                                                  base,peer,old_matrix,None if greedy_credit else uniforms,focal)
                factual=actions[0]
                duplicate=1+np.arange(2)*9+factual[focal]
                np.testing.assert_array_equal(actions[duplicate],np.tile(factual,(2,1)))
                if train_backbone:
                    focal_observations.append(obs[focal].copy())
                obs,_,_,infos=env.step(enc[factual])
                team=sum(i["inst_rate"] for i in infos)/1e6
                q=score_profiles(core,menu,actions[1:],draw[0][None],draw[1][None],"cuda").reshape(2,9)
                np.testing.assert_allclose(q[np.arange(2),factual[focal]],team,atol=1e-7,rtol=1e-9)
                contexts.append(ctx[focal])
                logits.append(conditional[focal])
                qs.append(q)
                rewards.append(team)
        ctx,old,q=[torch.from_numpy(np.concatenate(x).astype(np.float32)) for x in (contexts,logits,qs)]
        old_log=old.log_softmax(-1)
        fixed=old-ctx@torch.from_numpy(old_matrix)
        if train_backbone:
            actor_input=torch.from_numpy(np.concatenate(focal_observations))
            with torch.no_grad():
                fixed=fixed-net(actor_input)
                if center_updates:
                    fixed=fixed+net(bank).mean(0)
        for _ in range(5):
            for ids in torch.randperm(len(ctx),generator=generator).tensor_split(4):
                scores=fixed[ids]+ctx[ids]@matrix
                if train_backbone:
                    scores=(centered_score(net,actor_input[ids],bank,scores) if center_updates
                            else scores+net(actor_input[ids]))
                if split_credit:
                    loss=mode_size_loss(scores,old_log[ids],q[ids],mode_ids,.2,.01)
                else:
                    loss=conditional_loss(scores,old_log[ids],q[ids],.2,.01)
                optim.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters,10)
                optim.step()
        if center_updates:
            with torch.no_grad():
                center=initial_center+(net(bank).mean(0)-initial_bank_mean).numpy()
        curve.append(dict(steps=(update+1)*400,rollout_mbps=np.mean(rewards),weight_norm=matrix.norm().item()))
    fitted=matrix.detach().numpy()
    return evaluate(e,v,seed,actor,net,center,w,b,fitted),curve,fitted,net,center


@torch.inference_mode()
def evaluate(e,v,seed,actor,net,center,w,b,adapter,*,diagnostics=False):
    scores=[]
    enc=np.eye(9,dtype=np.float32)
    peer=w[-20:]
    for scene in e["scenarios"]:
        sid=scene["scenario_seed"]
        env,obs=configure(e,sid)
        core=env.env
        assert initial_state_digest(env)==scene["initial_state_digest"]
        anchor=resolve_fixed_action(env,ANCHORS[v])[1]
        order_rng=np.random.default_rng([71104,sid])
        total=changed=0.
        if diagnostics:
            counts=np.zeros(9,dtype=int)
            radio={k:0. for k in ("air_sum_rate_mbps","data_fronthaul_mbps","csi_age_p95_ms","fronthaul_service_utilization")}
        for _ in range(200):
            ap=report_features(core)
            base=base_scores(net,center,w,b,obs,ap)
            actions,_,_=branches(action_menu(core),core._candidate_ap_order(),ap,anchor,order_rng.permutation(env.num_agent),
                                  base,peer,adapter)
            changed+=np.count_nonzero(actions[0]!=anchor)
            obs,_,_,infos=env.step(enc[actions[0]])
            if diagnostics:
                executed=[item["joint_action_index"] for item in infos]
                np.testing.assert_array_equal(executed,actions[0])
                counts+=np.bincount(executed,minlength=9)
                for k in radio:
                    radio[k]+=core._last_step_summary[k]
            total+=sum(i["inst_rate"] for i in infos)/1e6
        scores.append(dict(speed=v,train_seed=seed,actor=actor,scenario=sid,digest=scene["initial_state_digest"],
                           rate_mbps=total/200,nonanchor_decisions=int(changed)))
        if diagnostics:
            if counts.sum()!=6000:
                raise ValueError("Incomplete joint action counts")
            scores[-1].update(joint_action_counts=dict(zip(core.action_names,counts.tolist(),strict=True)),
                              **{k:value/200 for k,value in radio.items()})
    return scores


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--steps",type=int,default=1600,choices=(400,800,1600,3200))
    p.add_argument("--train-backbone",action="store_true")
    p.add_argument("--center-updates",action="store_true")
    p.add_argument("--greedy-credit",action="store_true",help="collect all focal action values with greedy peers and deterministic downstream reactions")
    p.add_argument("--split-credit",action="store_true",help="use separate PPO ratios and conditional advantages for mode and within-mode size")
    p.add_argument("--power-context",action="store_true",help="condition on the focal stream's equal-power share and per-peer power loss at each candidate AP")
    a=p.parse_args()
    if a.center_updates and not a.train_backbone:
        p.error("--center-updates requires --train-backbone")
    torch.set_num_threads(1)
    teacher=ROOT/"analysis_outputs/paper_mobile/causal_teacher_training_v1"
    reg=read(teacher/"registration.json")
    assert reg["training_scenarios"]==list(range(410000,410016))
    write(a.out/"registration.json",dict(new_steps=a.steps,greedy_credit=a.greedy_credit,split_credit=a.split_credit,power_context=a.power_context,training_pool=list(range(450000,450016)),
          eval_scenes=list(range(90500,90508)),seeds=[137,251],new_parameters=270 if a.power_context else 180,train_backbone=a.train_backbone,center_updates=a.center_updates,centering_bank_size=256 if a.center_updates else 0,backbone_lr=.0001 if a.train_backbone else 0,lr=.001,
          clip=.2,entropy=.01,epochs=5,rollout=400,minibatches=4,focal_users=2,profiles_per_training_step=18,
          rule="train the zero-initialized common peer-context linear correction; optionally update the 9600-step PPO encoder and action head; keep fitted causal radio scores fixed; if center_updates is set, project out changes in the average backbone logits on 256 training observations; enumerate each focal action; greedy_credit uses greedy behavior and downstream reactions with a clipped all-action surrogate; otherwise sample with common uniforms; gamma zero conditional baseline"))
    previous=ROOT/"reports/paper-mobile/development/sequential-decoder/scenes.csv"
    with previous.open() as f:
        reference={(r["actor"],int(r["speed"]),int(r["train_seed"]),int(r["scenario"])):r for r in csv.DictReader(f) if r["sequential"]=="1"}
    rows=[]
    methods={}
    for v in (30,0,15,5):
        e=read(PANEL/f"v{v}/transformer_s137/evaluation.json")
        x,y=map(np.concatenate,zip(*(labels(e,teacher,v,s) for s in reg["training_scenarios"])))
        w,b=fit(x.astype(float),y.astype(float),3.)
        for seed in (137,251):
            for actor in ("transformer","track_mlp"):
                results,curve,matrix,net,center=cell(v,seed,actor,w,b,teacher,a.steps,
                                                    train_backbone=a.train_backbone,center_updates=a.center_updates,
                                                    greedy_credit=a.greedy_credit,split_credit=a.split_credit,power_context=a.power_context)
                if a.center_updates:
                    np.save(a.out/f"center_v{v}_{actor}_s{seed}.npy",center)
                if a.train_backbone:
                    torch.save(net.state_dict(),a.out/f"backbone_v{v}_{actor}_s{seed}.pt")
                rows.extend(results)
                write(a.out/f"curve_v{v}_{actor}_s{seed}.json",curve)
                np.save(a.out/f"adapter_v{v}_{actor}_s{seed}.npy",matrix)
                e=read(PANEL/f"v{v}/{actor}_s{seed}/evaluation.json")
                for trained in (True,False):
                    group=[]
                    for result,s in zip(results,e["scenarios"],strict=True):
                        ref=reference[actor,v,seed,s["scenario_seed"]]
                        assert ref["digest"]==result["digest"]==s["initial_state_digest"]
                        rate=result["rate_mbps"] if trained else float(ref["rate_mbps"])
                        group.append(s|{"sum_rate_mbps":rate})
                    methods.setdefault((actor,trained),{})[v,seed]=e|{"scenarios":group,"sum_rate_mbps":np.mean([t["sum_rate_mbps"] for t in group])}
                with (a.out/"scenes.csv").open("w",newline="") as f:
                    wr=csv.DictWriter(f,fieldnames=list(rows[0]))
                    wr.writeheader()
                    wr.writerows(rows)
                print(v,seed,actor,np.mean([t["rate_mbps"] for t in results]),flush=True)
    tf=methods["transformer",True]
    write(a.out/"paired.json",{key:compute(tf,ref)[0] for key,ref in (("matched_mlp",methods["track_mlp",True]),
          ("initial_tf",methods["transformer",False]),("paper",panel(STAGES["independent_original"]["panel"],"original")))})


if __name__=="__main__":
    main()
