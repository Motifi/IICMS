"""Estimate action benefits from arrived large-scale reports and independent channel draws."""
from argparse import ArgumentParser, Namespace
import csv
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.runtime_env import normalize_thread_environment
normalize_thread_environment()
import numpy as np
import torch
from envs.physical_downlink import Schedule
from evaluate_iicms import IICMSMobileDiscreteActionEnv, initial_state_digest, resolve_fixed_action
from run_mobile_study import read,write
from scripts.diagnose_paper_action_ceiling import replay
from scripts.diagnose_paper_joint_search import search


def draw_channels(report, antennas, count, rng):
    """Monte Carlo model uses only the arrived large-scale gain and CSI correlation report."""
    shape=(count,*report.gain.shape,antennas)
    rho2=report.metrics.get("rho2",np.ones(len(report.gain)))
    rho=np.sqrt(np.clip(rho2,0,1))[None,:,None,None]
    def gaussian():
        return (rng.normal(size=shape)+1j*rng.normal(size=shape))/np.sqrt(2)
    field=gaussian()
    scale=np.sqrt(report.gain)[None,...,None]
    return scale*field,scale*(rho*field+np.sqrt(1-rho**2)*gaussian())


def action_menu(core):
    """Build all candidate schedules from one ranking of the arrived AP gains."""
    order=core._candidate_ap_order()
    modes=np.array([mode for mode,_ in core.joint_actions])
    users=np.arange(core.agent_num)[:,None]
    serving=np.zeros((len(modes),core.agent_num,core.ap_num),dtype=bool)
    protect=np.zeros_like(serving)
    for index,(mode,ranks) in enumerate(zip(modes,core.joint_action_cluster_ranks,strict=True)):
        cluster=order[:,ranks]
        serving[index,users,cluster if mode==0 else cluster[:,:1]]=True
        if mode==1:
            protect[index,users,cluster[:,1:]]=True
    return np.broadcast_to(modes[:,None],serving.shape[:2]).copy(),serving,protect


def probe(e,scene,device,count):
    env=IICMSMobileDiscreteActionEnv()
    env.configure(Namespace(**(e["config"]|{"seed":scene["scenario_seed"]})))
    env.reset()
    assert initial_state_digest(env)==scene["initial_state_digest"]
    core=env.env
    draw=core._radio.channel_pair
    pair=None
    def capture(start,end):
        nonlocal pair
        pair=draw(start,end)
        return pair
    core._radio.channel_pair=capture
    # The decision RNG is independent of the simulator and identical across scenes.
    rng=np.random.default_rng(56179)
    anchor=resolve_fixed_action(env,e["fixed_action"])[1]
    kind=np.eye(len(core.action_names))[np.full(env.num_agent,anchor)]
    users=np.arange(env.num_agent)
    rates=[]
    for step in range(200):
        sample=step in (19,59,99,139,179)
        if sample:
            report=core._radio_report
            if report.ready_at > core._radio.time+1e-9:
                raise ValueError("Future control report")
            start=time.perf_counter()
            estimates=draw_channels(report,core.antennas_per_ap,count,rng)
            menu=action_menu(core)
            before,after,profile,n=search(core,estimates,menu,anchor,rng.permutation(env.num_agent),device,rounds=1)
            candidate=Schedule(*(values[profile,users] for values in menu))
            seconds=time.perf_counter()-start
        # The actual channel is drawn after the candidate is determined.
        _,_,_,infos=env.step(kind)
        actual=sum(info["inst_rate"] for info in infos)/1e6
        rates.append(actual)
        if sample:
            np.testing.assert_allclose(replay(core,pair,core._radio.schedule).sum(),actual,atol=1e-7)
            alternative=replay(core,pair,candidate).sum()
            yield dict(speed=e["config"]["ue_speed"],scenario=scene["scenario_seed"],step=step,
                anchor=e["fixed_action"],anchor_mbps=actual,alternative_mbps=alternative,
                realized_gain_mbps=alternative-actual,estimated_gain_mbps=after-before,
                candidate_scores=n,channel_samples=count,search_seconds=seconds,
                **{key:int((profile==i).sum()) for i,key in enumerate(core.action_names)})
    np.testing.assert_allclose(np.mean(rates),scene["sum_rate_mbps"],rtol=1e-10)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("fixed_panel",type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--samples",type=int,default=8)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    a=p.parse_args()
    if a.samples<1:
        p.error("Positive Monte Carlo sample count required")
    torch.set_num_threads(1)
    anchors={0:"CB_L5",5:"CB_L5",15:"CB_L5",30:"NC"}
    write(a.out/"registration.json",dict(anchors=anchors,samples=a.samples,device=a.device,
          scenarios=list(range(90500,90508)),steps=[19,59,99,139,179],rounds=1,decision_rng=56179,
          information="arrived beta and reported squared CSI correlation; configured power, noise and AP capacities",
          evaluation="one-step paired interventions on fixed-policy trajectories; realized channel for scoring only"))
    rows=[]
    for speed,anchor in anchors.items():
        e=read(a.fixed_panel/f"v{speed}/{anchor}/evaluation.json")
        assert e["evaluation_seeds"]==list(range(90500,90508)) and e["evaluation_phase"]=="validation"
        for s in e["scenarios"]:
            group=list(probe(e,s,a.device,a.samples))
            rows.extend(group)
            print(speed,s["scenario_seed"],np.mean([r["realized_gain_mbps"] for r in group]),flush=True)
    with (a.out/"probes.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()
