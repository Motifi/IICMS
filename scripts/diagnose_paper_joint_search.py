"""Nondeployable coordinate search on sampled realized development slots, with the common aged precoder."""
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
from evaluate_iicms import IICMSMobileDiscreteActionEnv, initial_state_digest, resolve_fixed_action
from envs.paper_torch import paper_radio_slots
from envs.physical_downlink import Schedule
from run_mobile_study import read,write
from scripts.diagnose_paper_action_ceiling import replay


def search(core, pair, menu, anchor, order, device, rounds=2, return_scores=False):
    users=np.arange(core.agent_num)
    actions=np.full(len(users),anchor)
    radio=core._radio
    mode,serving,protect=menu
    width=len(core.action_names)
    estimates, realized = (x[None] if x.ndim==3 else x for x in pair)
    samples=len(estimates)
    def score(profiles):
        batch=len(profiles)
        outputs=paper_radio_slots(np.tile(estimates,(batch,1,1,1)),np.tile(realized,(batch,1,1,1)),
               np.repeat(mode[profiles,users],samples,axis=0),np.repeat(serving[profiles,users],samples,axis=0),
               np.repeat(protect[profiles,users],samples,axis=0),np.tile(radio.capacity,(batch*samples,1)),radio.power,
               radio.noise,radio.bandwidth,radio.params.paper_xi,device)
        return outputs[5].sum(axis=1).reshape(batch,samples).mean(axis=1)/1e6
    best=score(actions[None])[0]
    initial=best
    evaluated=1
    last_scores=np.empty((len(users),width)) if return_scores else None
    for _ in range(rounds):
        improved=False
        for u in order:
            profiles=np.tile(actions,(width,1))
            profiles[:,u]=np.arange(width)
            rates=score(profiles)
            if return_scores:
                last_scores[u]=rates
            np.testing.assert_allclose(rates[actions[u]],best,rtol=1e-9,atol=1e-7)
            winner=int(rates.argmax())
            evaluated+=width
            if rates[winner]>best+1e-7:
                actions[u]=winner
                best=rates[winner]
                improved=True
        if not improved:
            break
    schedule=Schedule(mode[actions,users],serving[actions,users],protect[actions,users])
    check=np.mean([replay(core,draw,schedule).sum() for draw in zip(estimates,realized)])
    np.testing.assert_allclose(check,best,rtol=1e-9,atol=1e-7)
    result=(initial,best,actions,evaluated)
    return (*result,last_scores) if return_scores else result


def probe(e,scene,device):
    env=IICMSMobileDiscreteActionEnv()
    env.configure(Namespace(**(e["config"]|{"seed":scene["scenario_seed"]})))
    env.reset()
    assert initial_state_digest(env)==scene["initial_state_digest"]
    core=env.env
    original=core._radio.channel_pair
    pair=None
    def capture(start,end):
        nonlocal pair
        pair=original(start,end)
        return pair
    core._radio.channel_pair=capture
    anchor=resolve_fixed_action(env,e["fixed_action"])[1]
    actions=np.eye(len(core.action_names))[np.full(env.num_agent,anchor)]
    rng=np.random.default_rng(np.random.SeedSequence([66314,scene["scenario_seed"]]))
    baseline=[]
    for step in range(200):
        sample=step in (19,59,99,139,179)
        if sample:
            schedules=[]
            for i,(m,_) in enumerate(core.joint_actions):
                clusters=core._clusters_for_actions(np.full(env.num_agent,i))
                schedules.append(Schedule.from_clusters(np.full(env.num_agent,m),clusters,core.ap_num))
            menu=tuple(np.stack([getattr(s,field) for s in schedules]) for field in ("mode","serving","protect"))
        _,_,_,infos=env.step(actions)
        actual=sum(info["inst_rate"] for info in infos)/1e6
        baseline.append(actual)
        if sample:
            start,best,profile,n=search(core,pair,menu,anchor,rng.permutation(env.num_agent),device)
            np.testing.assert_allclose(start,actual,rtol=1e-9,atol=1e-7)
            yield dict(speed=e["config"]["ue_speed"],scenario=scene["scenario_seed"],step=step,
                       anchor=e["fixed_action"],anchor_mbps=start,offline_joint_mbps=best,
                       increase_mbps=best-start,evaluations=n,
                       **{name:int((profile==i).sum()) for i,name in enumerate(core.action_names)})
    np.testing.assert_allclose(np.mean(baseline),scene["sum_rate_mbps"],rtol=1e-10)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("fixed_panel",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    args=p.parse_args()
    torch.set_num_threads(1)
    settings={0:"CB_L5",5:"CB_L5",15:"CB_L5",30:"NC"}
    write(args.out/"registration.json",dict(anchors=settings,scenes=list(range(90500,90508)),
          steps=[19,59,99,139,179],rounds=2,device=args.device,order_seed_prefix=66314,
          information="offline true channel for search scoring; ordinary aged channel for beam design",
          scope="achievable centralized hindsight rate on sampled slots; no claim of optimality"))
    rows=[]
    for v,anchor in settings.items():
        e=read(args.fixed_panel/f"v{v}/{anchor}/evaluation.json")
        assert e["evaluation_seeds"]==list(range(90500,90508)) and e["evaluation_phase"]=="validation"
        for s in e["scenarios"]:
            group=list(probe(e,s,args.device))
            rows.extend(group)
            print(v,s["scenario_seed"],np.mean([r["increase_mbps"] for r in group]),flush=True)
    with (args.out/"probes.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()
