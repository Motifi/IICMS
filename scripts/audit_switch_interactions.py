"""Separate individual action value from simultaneous-action interactions on common realized development slots."""
import csv
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.runtime_env import normalize_thread_environment
normalize_thread_environment()
import numpy as np
import torch
from scripts.probe_joint_switches import switches,center_inputs,configure,information,shared_network,PANEL,ANCHORS
from scripts.probe_paper_causal_channel_search import action_menu
from scripts.evaluate_paper_actor_proposals import score_profiles
from evaluate_iicms import resolve_fixed_action,initial_state_digest
from run_mobile_study import read


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    folder=ROOT/"reports/paper-mobile/development/joint-switches"
    with (folder/"scenes.csv").open() as f:
        reference={(int(r["speed"]),int(r["train_seed"]),int(r["scenario"])):r for r in csv.DictReader(f)
                   if r["actor"]=="transformer" and r["arm"]=="disjoint"}
    records=[]
    for v in (30,0,5,15):
        template=read(PANEL/f"v{v}/transformer_s137/evaluation.json")
        inputs=center_inputs(template,v)
        with np.load(ROOT/f"analysis_outputs/paper_mobile/interference_feedback_v1/score_v{v}_feedback1.npz") as weights:
            w,b=weights["weights"],weights["bias"]
        for seed in (137,251):
            e=read(PANEL/f"v{v}/transformer_s{seed}/evaluation.json")
            env,_=configure(e,seed)
            net=shared_network(env,e)
            center=torch.cat([net(x) for x in inputs.split(256)]).mean(0).numpy()
            for scene in e["scenarios"]:
                sid=scene["scenario_seed"]
                env,obs=configure(e,sid)
                core=env.env
                assert initial_state_digest(env)==reference[v,seed,sid]["digest"]
                original=core._radio.channel_pair
                pair=None
                def capture(start,end):
                    nonlocal pair
                    pair=original(start,end)
                    return pair
                core._radio.channel_pair=capture
                anchor=resolve_fixed_action(env,ANCHORS[v])[1]
                sizes=np.array([len(r) for r in core.joint_action_cluster_ranks])
                total=0.
                for step in range(200):
                    x,z=information(core,obs)
                    scores=np.concatenate((x,z),axis=1)@w+b+5*(net(torch.from_numpy(obs)).numpy()-center)
                    disjoint,top,_=switches(scores,anchor,core._candidate_ap_order(),sizes)
                    probe=step%20==19
                    if probe:
                        menu=action_menu(core)
                        all_actions=scores.argmax(1)
                        users=np.flatnonzero(all_actions!=anchor)
                        unilateral=np.full((len(users),len(obs)),anchor)
                        unilateral[np.arange(len(users)),users]=all_actions[users]
                        candidates=np.vstack((np.full(len(obs),anchor),all_actions,top,disjoint,unilateral))
                    obs,_,_,infos=env.step(np.eye(9,dtype=np.float32)[disjoint])
                    actual=sum(i["inst_rate"] for i in infos)/1e6
                    total+=actual
                    if probe:
                        values=score_profiles(core,menu,candidates,pair[0][None],pair[1][None],"cuda")
                        np.testing.assert_allclose(values[3],actual,rtol=1e-9,atol=1e-7)
                        individual=values[4:]-values[0]
                        for idx,label in enumerate(("all","ranked","disjoint"),1):
                            mask=candidates[idx,users]!=anchor
                            summed=individual[mask].sum()
                            joint=values[idx]-values[0]
                            records.append(dict(speed=v,train_seed=seed,scenario=sid,step=step,arm=label,
                                changed=int(mask.sum()),anchor_mbps=values[0],joint_gain_mbps=joint,
                                sum_individual_mbps=summed,interaction_mbps=joint-summed))
                np.testing.assert_allclose(total/200,float(reference[v,seed,sid]["rate_mbps"]),atol=1e-8,rtol=0)
        print(v,flush=True)
    with (folder/"switch-interactions.csv").open("w",newline="") as f:
        wri=csv.DictWriter(f,fieldnames=list(records[0]))
        wri.writeheader()
        wri.writerows(records)


if __name__=="__main__":
    main()
