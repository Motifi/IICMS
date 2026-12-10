"""Reconstruct each conditional-PPO policy and verify its actions and delivered rate by scene."""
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
from scripts.train_paper_conditional_ppo import BASE,PANEL,configure,offset
from scripts.probe_paper_actor_history import shared_network
from scripts.train_prior_residual_ppo import development_cell
from evaluate_iicms import initial_state_digest


@torch.inference_mode()
def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(1)
    with (a.run/"scenes.csv").open() as f:
        source=list(csv.DictReader(f))
    if len(source)!=128:
        raise ValueError("Expected all sixteen policies")
    rows=[]
    keys=sorted({(r["actor"],int(r["speed"]),int(r["train_seed"])) for r in source})
    for actor,v,seed in keys:
        e=development_cell(PANEL,actor,v,seed)
        env,_=configure(e,seed)
        net=shared_network(env,e)
        saved=torch.load(a.run/f"v{v}_{actor}_s{seed}.pt",weights_only=True,map_location="cpu")
        net.load_state_dict(saved["model"])
        with np.load(BASE/"causal_score_regression_checked"/f"score_v{v}_extra1.npz") as values:
            w,b=values["weights"],values["bias"]
        for r in source:
            if (r["actor"],int(r["speed"]),int(r["train_seed"]))!=(actor,v,seed):
                continue
            env,obs=configure(e,int(r["scenario"]))
            assert r["digest"]==initial_state_digest(env)
            counts=np.zeros(9,dtype=int)
            rates=[]
            for _ in range(200):
                logits=net(torch.from_numpy(obs))+offset(env.env,obs,w,b,saved["center"].numpy())
                actions=logits.argmax(-1).numpy()
                counts+=np.bincount(actions,minlength=9)
                obs,_,_,infos=env.step(np.eye(9,dtype=np.float32)[actions])
                rates.append(sum(i["inst_rate"] for i in infos)/1e6)
            assert counts.sum()==6000
            np.testing.assert_allclose(np.mean(rates),float(r["rate_mbps"]),rtol=1e-12)
            rows.append(r | dict(zip(env.env.action_names,counts)))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main()
