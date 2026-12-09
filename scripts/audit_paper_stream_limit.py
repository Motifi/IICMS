"""Paired offline stream-admission sensitivity on the paper channel and rate mapping."""
from argparse import ArgumentParser,Namespace
from collections import Counter
import csv
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from run_mobile_study import execute,read,write
from evaluate_iicms import IICMSMobileDiscreteActionEnv,initial_state_digest,resolve_fixed_action
from envs.physical_downlink import Schedule,admit_streams,downlink_links
from envs.paper_downlink import paper_beams,feasible_rates
from scripts.diagnose_paper_action_ceiling import replay


def limited_slot(radio,schedule,pair,start,blocks,limit):
    n=len(schedule.mode)
    eligible=np.ones(n,dtype=bool)
    # Every rotation repeats after n blocks. Identical admitted sets share one radio solve.
    q,remainder=divmod(blocks,n)
    masks=Counter()
    for offset in range(min(n,blocks)):
        admitted=admit_streams(schedule.serving,eligible,limit,(start+offset)%n)
        masks[admitted.tobytes()] += q+int(offset<remainder)
    delivered=np.zeros(n)
    weighted_admissions=0
    peak=0
    for key,count in masks.items():
        active=np.frombuffer(key,dtype=bool)
        current=Schedule(schedule.mode[active],schedule.serving[active],schedule.protect[active])
        peak=max(peak,int(current.serving.sum(0).max()))
        assert peak<=limit
        beams=paper_beams(pair[0][active],current,radio.power,radio.noise)
        assert (np.sum(np.abs(beams)**2,axis=(0,2))<=radio.power+1e-9).all()
        _,_,sinr,_=downlink_links(pair[1][active],beams,radio.noise,"power")
        air=radio.bandwidth*np.log2(1+sinr)
        rates,*_=feasible_rates(air,current.serving,radio.capacity,radio.params.paper_xi)
        assert np.all(rates@current.serving<=radio.capacity/radio.params.paper_xi+1e-5)
        delivered[active]+=count*rates/blocks/1e6
        weighted_admissions+=count*int(active.sum())
    assert sum(masks.values())==blocks
    return delivered,peak,weighted_admissions/(blocks*n)


def scene_replay(e,scene,action):
    env=IICMSMobileDiscreteActionEnv()
    env.configure(Namespace(**(e["config"] | {"seed":scene["scenario_seed"]})))
    env.reset()
    assert initial_state_digest(env)==scene["initial_state_digest"]
    core=env.env
    radio=core._radio
    original_draw=radio.channel_pair
    pair=None
    def capture(start,end):
        nonlocal pair
        pair=original_draw(start,end)
        return pair
    radio.channel_pair=capture
    index=resolve_fixed_action(env,action)[1]
    actions=np.eye(len(core.action_names))[np.full(env.num_agent,index)]
    ordinary,limited,admissions=[],[],[]
    peak=0
    for t in range(200):
        _,_,_,infos=env.step(actions)
        observed=np.array([x["inst_rate"] for x in infos])/1e6
        schedule=radio.schedule
        # Verify the uncapped branch against the unmodified simulator for every UE.
        np.testing.assert_allclose(replay(core,pair,schedule),observed,atol=1e-8,rtol=1e-10)
        if schedule.serving.sum(0).max()<=4:
            effective=observed
            slot_peak=int(schedule.serving.sum(0).max())
            fraction=1.
        else:
            effective,slot_peak,fraction=limited_slot(radio,schedule,pair,100*t,100,4)
        peak=max(peak,slot_peak)
        admissions.append(fraction)
        ordinary.append(observed.sum())
        limited.append(effective.sum())
    np.testing.assert_allclose(np.mean(ordinary),scene["sum_rate_mbps"],atol=1e-8,rtol=1e-10)
    return dict(speed=e["config"]["ue_speed"],action=action,scenario=scene["scenario_seed"],
                initial_digest=scene["initial_state_digest"],uncapped_mbps=np.mean(ordinary),
                capped_mbps=np.mean(limited),delta_mbps=np.mean(limited)-np.mean(ordinary),
                accepted_stream_fraction=np.mean(admissions),peak_block_streams=peak)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--reference-panel",type=Path,help="development reference panel to replay missing fixed-policy trajectories")
    args=parser.parse_args()
    root=ROOT/"analysis_outputs/paper_mobile"
    out=root/"paper_stream_limit_sensitivity"
    native=root/"heuristic_native_calibration"
    if all((native/f"v{v}/selection.json").is_file() for v in (0,5,15,30)):
        best={v:read(native/f"v{v}/selection.json")["fixed"]["settings"]["fixed_action"] for v in (0,5,15,30)}
    else:
        with (root/"baseline_calibration_v1/selection.csv").open(encoding="utf-8-sig") as f:
            best={int(r["speed"]):r["selected_action"] for r in csv.DictReader(f)}
    write(out/"protocol.json",dict(steps=200,slot_seconds=.5,blocks_per_slot=100,max_ap_streams=4,
          calibration_selected_fixed=best,jt_control="JT_L2",scenarios=list(range(90500,90508)),
          channel="same estimate and realized channel throughout the 100 subblocks of each paper decision",
          service="cyclic joint admission; per-block paper SLNR, power renormalization and feasible per-AP payload",
          scope="fixed actions; no assumption about learned policy feedback under a new scheduler"))
    rows=[]
    for v in sorted(best):
        for action in (best[v],"JT_L2"):
            if args.reference_panel:
                ref=read(args.reference_panel/f"v{v}/original_s137/evaluation.json")
                run=Path(ref["run_dir"])
                work=out/f"reference_v{v}_{action}"
                execute("evaluate_iicms.py",dict(run_dir=run,fixed_action=action,seed_start=90500,
                        episodes=8,horizon=200,phase="validation",device="cpu",out=work),[],work/"eval.log")
                e=read(work/(run.name+".json"))
                assert e["evaluation_protocol"]["test_protocol_id"]==ref["evaluation_protocol"]["test_protocol_id"]
            else:
                e=read(root/f"fixed_dev_ff8d8a0/v{v}/{action}/evaluation.json")
            assert e["evaluation_seeds"]==list(range(90500,90508))
            group=[scene_replay(e,scene,action) for scene in e["scenarios"]]
            rows.extend(group)
            print(v,action,np.mean([r["delta_mbps"] for r in group]),flush=True)
    with (out/"scenes.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary=[]
    for v,action in sorted({(r["speed"],r["action"]) for r in rows}):
        group=[r for r in rows if r["speed"]==v and r["action"]==action]
        delta=np.array([r["delta_mbps"] for r in group])
        bootstrap=np.random.default_rng(90811).integers(len(delta),size=(10000,len(delta)))
        lo,hi=np.percentile(delta[bootstrap].mean(1),[2.5,97.5])
        summary.append(dict(speed=v,action=action,uncapped_mbps=np.mean([r["uncapped_mbps"] for r in group]),
                    capped_mbps=np.mean([r["capped_mbps"] for r in group]),delta_mbps=delta.mean(),lower=lo,upper=hi,
                    accepted_fraction=np.mean([r["accepted_stream_fraction"] for r in group]),
                    peak=max(r["peak_block_streams"] for r in group)))
    with (out/"summary.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)


if __name__=="__main__":
    main()
