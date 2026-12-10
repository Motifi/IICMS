"""Package conditional-PPO policies or replay their registered development trajectories from the archive."""
from argparse import ArgumentParser,Namespace
import csv
import io
import json
from pathlib import Path
import sys
import zipfile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.runtime_env import normalize_thread_environment
normalize_thread_environment()
import numpy as np
import torch
from algorithms.algorithm.r_actor_critic import R_Actor
from evaluate_iicms import IICMSMobileDiscreteActionEnv,initial_state_digest
from scripts.train_paper_conditional_ppo import offset,BASE,PANEL
from scripts.train_prior_residual_ppo import development_cell


def pack(run,destination):
    table=(run/"scenes.csv").read_bytes()
    rows=list(csv.DictReader(io.StringIO(table.decode())))
    if len(rows)!=128:
        raise ValueError("Incomplete panel")
    with zipfile.ZipFile(destination,"w",compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("scenes.csv",table)
        for v in (0,5,15,30):
            z.write(BASE/f"causal_score_regression_checked/score_v{v}_extra1.npz",f"ridge/{v}.npz")
            for actor in ("transformer","track_mlp"):
                for seed in (137,251):
                    key=f"v{v}_{actor}_s{seed}"
                    config=development_cell(PANEL,actor,v,seed)["config"]
                    z.writestr(f"configs/{key}.json",json.dumps(config))
                    z.write(run/f"{key}.pt",f"actors/{key}.pt")


@torch.inference_mode()
def verify(archive):
    torch.set_num_threads(1)
    errors=[]
    with zipfile.ZipFile(archive) as z:
        rows=list(csv.DictReader(io.StringIO(z.read("scenes.csv").decode())))
        for v in (0,5,15,30):
            with np.load(io.BytesIO(z.read(f"ridge/{v}.npz")),allow_pickle=False) as data:
                w,b=data["weights"],data["bias"]
            for actor in ("transformer","track_mlp"):
                for seed in (137,251):
                    key=f"v{v}_{actor}_s{seed}"
                    cfg=json.loads(z.read(f"configs/{key}.json"))
                    env=IICMSMobileDiscreteActionEnv()
                    env.configure(Namespace(**cfg))
                    module=R_Actor(Namespace(**cfg),env.observation_space[0],env.action_space[0])
                    net=torch.nn.Sequential(module.base,module.act.action_out.linear).eval()
                    state=torch.load(io.BytesIO(z.read(f"actors/{key}.pt")),weights_only=True,map_location="cpu")
                    net.load_state_dict(state["model"])
                    subset=[r for r in rows if (int(r["speed"]),r["actor"],int(r["train_seed"]))==(v,actor,seed)]
                    assert sorted(int(r["scenario"]) for r in subset)==list(range(90500,90508))
                    for r in subset:
                        env.configure(Namespace(**(cfg|{"seed":int(r["scenario"])})))
                        obs=env.reset()
                        assert initial_state_digest(env)==r["digest"]
                        rates=[]
                        for _ in range(200):
                            scores=net(torch.from_numpy(obs))+offset(env.env,obs,w,b,state["center"].numpy())
                            actions=scores.argmax(-1).numpy()
                            obs,_,_,infos=env.step(np.eye(9,dtype=np.float32)[actions])
                            rates.append(sum(i["inst_rate"] for i in infos)/1e6)
                        errors.append(abs(np.mean(rates)-float(r["rate_mbps"])))
        if len(errors)!=128 or max(errors)>1e-8:
            raise ValueError("Replay differs from the registered policy results")
        print("verified",len(errors),"scenes; maximum absolute error (Mbps)",max(errors))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("--pack-from",type=Path)
    args=p.parse_args()
    if args.pack_from:
        pack(args.pack_from,args.archive)
    verify(args.archive)
