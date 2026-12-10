"""Collect training-only causal Monte Carlo action scores for independent PPO actors."""
from argparse import ArgumentParser,Namespace
import hashlib
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.runtime_env import normalize_thread_environment
normalize_thread_environment()
import numpy as np
import torch
from run_mobile_study import read,write,manifest
from evaluate_iicms import IICMSMobileDiscreteActionEnv, resolve_fixed_action
from scripts.probe_paper_causal_channel_search import action_menu,draw_channels
from scripts.diagnose_paper_joint_search import search


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("reference_development",type=Path)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(1)
    seeds=list(range(410000,410020))
    anchors={0:"CB_L5",5:"CB_L5",15:"CB_L5",30:"NC"}
    hashes=manifest()
    for script in ("scripts/collect_paper_teacher.py","scripts/diagnose_paper_joint_search.py",
                   "scripts/probe_paper_causal_channel_search.py"):
        hashes[script]=hashlib.sha256((ROOT/script).read_bytes()).hexdigest()
    settings=dict(training_scenarios=seeds[:16],diagnostic_scenarios=seeds[16:],steps=200,
                  queried_steps=list(range(19,200,20)),channel_draws=8,rounds=1,anchors=anchors,
                  behavior="at query execute teacher; other slots independently explore per UE with probability .15",
                  information="arrived gain and CSI correlation only; independent Monte Carlo channel draws",
                  labels="nine estimated team rates for the focal UE with peers fixed at its coordinate update",
                  sources=hashes)
    lock=args.out/"registration.json"
    import json
    if lock.exists() and read(lock)!=json.loads(json.dumps(settings)):
        raise ValueError("Source or settings differ from existing label registration")
    write(lock,settings)
    for speed,baseline in anchors.items():
        template=read(args.reference_development/f"v{speed}/transformer_s137/evaluation.json")
        assert template["evaluation_phase"]=="validation" and template["evaluation_seeds"]==list(range(90500,90508))
        for seed in seeds:
            path=args.out/f"v{speed}/s{seed}.npz"
            if path.exists():
                continue
            env=IICMSMobileDiscreteActionEnv()
            env.configure(Namespace(**(template["config"]|{"seed":seed})))
            obs=env.reset()
            core=env.env
            anchor=resolve_fixed_action(env,baseline)[1]
            # Distinct streams for trajectories, behavior exploration and teacher draws.
            rng=np.random.default_rng(np.random.SeedSequence([28891,seed-seeds[0]]))
            sampling=np.random.default_rng(np.random.SeedSequence([91387,seed-seeds[0]]))
            encoded=np.eye(len(core.action_names),dtype=np.float32)
            inputs,labels=[],[]
            for step in range(200):
                if step in settings["queried_steps"]:
                    report=core._radio_report
                    assert report.ready_at<=core._radio.time+1e-9
                    draws=draw_channels(report,core.antennas_per_ap,8,sampling)
                    _,_,actions,_,values=search(core,draws,action_menu(core),anchor,
                        sampling.permutation(env.num_agent),"cuda",rounds=1,return_scores=True)
                    inputs.append(obs.copy())
                    labels.append((values-values.max(-1,keepdims=True)).astype(np.float32))
                else:
                    actions=np.where(rng.random(env.num_agent)<.15,rng.integers(len(encoded),size=env.num_agent),anchor)
                obs,_,_,_=env.step(encoded[actions])
            path.parent.mkdir(parents=True,exist_ok=True)
            tmp=path.with_suffix(".tmp")
            with tmp.open("wb") as output:
                np.savez_compressed(output,obs=np.stack(inputs),relative_mbps=np.stack(labels),seed=seed,speed=speed)
            tmp.replace(path)
            print(speed,seed,flush=True)
    if any(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=h for name,h in hashes.items()):
        raise RuntimeError("Source changed during label generation")


if __name__=="__main__":
    main()
