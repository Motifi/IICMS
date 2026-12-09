"""Combine the causal score prior with the observation-dependent part of a trained PPO policy."""
from argparse import ArgumentParser,Namespace
import csv
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.runtime_env import normalize_thread_environment
normalize_thread_environment()
import numpy as np
import torch
from evaluate_iicms import IICMSMobileDiscreteActionEnv,initial_state_digest
from run_mobile_study import read,write
from scripts.probe_paper_actor_history import shared_network
from scripts.probe_causal_score_regression import observed
from scripts.probe_teacher_information import report_features


@torch.inference_mode()
def main():
    p=ArgumentParser(description=__doc__)
    for k in ("development_panel","teacher_data","regression"):
        p.add_argument(k,type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--calibration", action="store_true")
    a=p.parse_args()
    torch.set_num_threads(1)
    register=read(a.teacher_data/"registration.json")
    assert register["training_scenarios"]==list(range(410000,410016))
    seeds = [353,467] if a.calibration else [137,251]
    first_scene = 90600 if a.calibration else 90500
    scenes = list(range(first_scene, first_scene+8))
    write(a.out/"registration.json",dict(training=register["training_scenarios"],training_seeds=seeds,
          validation_scenes=scenes, panel="calibration" if a.calibration else "development",score_units_mbps=5,
          rule="ridge radio scores plus five times the deviation of PPO logits from their training-observation mean; argmax",
          model="existing shared four-frame PPO checkpoints; additional independent synthetic-channel supervision for the radio prior"))
    rows=[]
    for v in (0,5,15,30):
        with np.load(a.regression/f"score_v{v}_extra1.npz",allow_pickle=False) as weights:
            w,b=weights["weights"],weights["bias"]
        tensors=[]
        for s in register["training_scenarios"]:
            with np.load(a.teacher_data/f"v{v}/s{s}.npz",allow_pickle=False) as f:
                tensors.append(torch.from_numpy(f["obs"].reshape(-1,64)))
        inputs=torch.cat(tensors)
        for seed in seeds:
            for actor in ("transformer","track_mlp"):
                panel = a.development_panel
                if a.calibration:
                    panel, = panel.glob(f"mc_*_{actor}_0")
                e=read(panel/f"v{v}/{actor}_s{seed}/evaluation.json")
                assert e["evaluation_phase"]=="validation" and e["evaluation_seeds"]==scenes
                cfg = e["config"]
                assert (cfg["paper_peer_baseline"],cfg["paper_share_actor"],cfg["gamma"],
                        cfg["reward_mode"],cfg["lr"]) == (0,1,0,"team_rate",0.0003)
                env=IICMSMobileDiscreteActionEnv()
                env.configure(Namespace(**e["config"]))
                net=shared_network(env,e)
                center=torch.cat([net(x) for x in inputs.split(256)]).mean(0).numpy()
                for s in e["scenarios"]:
                    env.configure(Namespace(**(e["config"]|{"seed":s["scenario_seed"]})))
                    obs=env.reset()
                    assert initial_state_digest(env)==s["initial_state_digest"]
                    total=0.
                    changed=0
                    compared_to_actor=0
                    for _ in range(200):
                        local=observed(obs)
                        extra=report_features(env.env).reshape(len(obs),-1)
                        prior=np.concatenate((local,extra),axis=1)@w+b
                        policy=net(torch.as_tensor(obs)).numpy()
                        actions=(prior+5*(policy-center)).argmax(-1)
                        changed+=int((actions!=prior.argmax(-1)).sum())
                        compared_to_actor+=int((actions!=policy.argmax(-1)).sum())
                        obs,_,_,infos=env.step(np.eye(9,dtype=np.float32)[actions])
                        total+=sum(i["inst_rate"] for i in infos)/1e6
                    rows.append(dict(speed=v,train_seed=seed,actor=actor,scenario=s["scenario_seed"],
                                actor_mbps=s["sum_rate_mbps"],combined_mbps=total/200,
                                gain_over_actor_mbps=total/200-s["sum_rate_mbps"],
                                changed_vs_prior=changed,changed_vs_actor=compared_to_actor))
                print(v,seed,actor,flush=True)
    with (a.out/"scenes.csv").open("w",newline="") as fp:
        writer=csv.DictWriter(fp,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main()
