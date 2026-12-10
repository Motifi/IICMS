"""Distill causal Monte Carlo scores into both actors and fine-tune on real team returns."""
from argparse import ArgumentParser,Namespace
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.runtime_env import normalize_thread_environment
normalize_thread_environment()
import numpy as np
import torch
from algorithms.algorithm.r_actor_critic import R_Actor
from evaluate_iicms import IICMSMobileDiscreteActionEnv, initial_state_digest
from run_mobile_study import read,write,manifest
from run_paper_mobile import run_cell


def load_examples(path, speed, seeds):
    obs,targets=[],[]
    for seed in seeds:
        with np.load(path/f"v{speed}/s{seed}.npz",allow_pickle=False) as archive:
            x=archive["obs"]
            y=archive["relative_mbps"]
            if (int(archive["seed"])!=seed or int(archive["speed"])!=speed or x.shape!=(10,30,64)
                    or y.shape!=(10,30,9) or not np.isfinite(x).all() or not np.isfinite(y).all()
                    or np.any(y.max(-1)!=0)):
                raise ValueError("Unrecognized training example")
            obs.append(x.reshape(-1,64))
            targets.append(y.reshape(-1,9))
    return tuple(torch.from_numpy(np.concatenate(v)).to("cuda") for v in (obs,targets))


def distill(e, seed, training, check, out):
    args=Namespace(**e["config"])
    env=IICMSMobileDiscreteActionEnv()
    env.configure(args)
    torch.manual_seed(seed)
    model=R_Actor(args,env.observation_space[0],env.action_space[0]).to("cuda")
    def forward(x):
        return model.act.action_out.linear(model.base(x))
    opt=torch.optim.Adam(model.parameters(),lr=.001)
    x,y=training
    target=(y/5).softmax(-1)
    for _ in range(40):
        for indices in torch.randperm(len(x),device="cuda").split(256):
            logits=forward(x[indices])
            loss=-(target[indices]*logits.log_softmax(-1)).sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
    model.eval()
    with torch.no_grad():
        cx,cy=check
        action=forward(cx).argmax(-1,keepdim=True)
        regret=-cy.gather(-1,action)
        majority=y.mean(0).argmax()
        fit=dict(diagnostic_mean_estimated_regret_mbps=float(regret.mean()),
                 best_constant_estimated_regret_mbps=float(-cy[:,majority].mean()),
                 diagnostic_teacher_tie_accuracy=float((regret<=1e-6).float().mean()))
    model.cpu()
    out.mkdir(parents=True,exist_ok=True)
    torch.save(model.state_dict(),out/"initial_actor.pt")
    policy=torch.nn.Sequential(model.base,model.act.action_out.linear)
    rows=[]
    # Validate the distilled policy in closed loop before any PPO updates.
    with torch.inference_mode():
        for scene in e["scenarios"]:
            env.configure(Namespace(**(e["config"]|{"seed":scene["scenario_seed"]})))
            obs=env.reset()
            assert initial_state_digest(env)==scene["initial_state_digest"]
            rates=[]
            for _ in range(200):
                idx=policy(torch.as_tensor(obs)).argmax(-1).numpy()
                obs,_,_,infos=env.step(np.eye(9,dtype=np.float32)[idx])
                rates.append(sum(r["inst_rate"] for r in infos)/1e6)
            rows.append(dict(scenario=scene["scenario_seed"],sum_rate_mbps=float(np.mean(rates))))
    write(out/"prefit.json",fit|dict(scenarios=rows,training_seed=seed,speed=e["config"]["ue_speed"],
                                     actor=e["config"]["paper_actor"],mean_mbps=float(np.mean([r["sum_rate_mbps"] for r in rows]))))


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("labels",type=Path)
    p.add_argument("development_panel",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--jobs",type=int,default=4)
    a=p.parse_args()
    torch.set_num_threads(1)
    reg=read(a.labels/"registration.json")
    train_seeds=list(range(410000,410016))
    check=list(range(410016,410020))
    if reg["training_scenarios"]!=train_seeds or reg["diagnostic_scenarios"]!=check:
        raise ValueError("Unrecognized teacher scenario panel")
    cells=[(v,s,method) for v in (0,30,5,15) for s in (137,251) for method in ("transformer","track_mlp")]
    files={f"v{v}/s{seed}.npz" for v,_,_ in cells for seed in train_seeds+check}
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    frozen=dict(sources=manifest()|{"scripts/run_teacher_initialized_ppo.py":sha(Path(__file__))},
                labels={name:sha(a.labels/name) for name in sorted(files)},teacher_register_hash=sha(a.labels/"registration.json"),
                teacher_training_scenarios=train_seeds,teacher_diagnostic_scenarios=check,
                training_seeds=[137,251],scenarios=list(range(90500,90508)),ppo_steps=9600,
                prefit=dict(epochs=40,batch=256,lr=.001,score_temperature_mbps=5,device="cuda"),
                extra_simulation_cost="per speed: 3200 training behavior slots; 160 label queries, each 271 scored profiles x 8 synthetic channels plus 8 CPU numerical replays. Four additional teacher-diagnostic trajectories. Shared data across actors and training seeds.")
    lock=a.out/"registration.json"
    if lock.exists() and read(lock)!=frozen:
        raise ValueError("Training registration differs")
    write(lock,frozen)
    def run(task):
        v,s,actor=task
        init=(a.out/f"prefit/v{v}/{actor}_s{s}/initial_actor.pt").resolve()
        return run_cell(a.out,"dev",v,actor,s,9600,dict(device="cpu",paper_radio_device="numpy",gamma=0,
              paper_share_actor=1,reward_mode="team_rate",paper_actor_init=str(init),paper_actor_init_sha256=sha(init)))
    with ThreadPoolExecutor(max_workers=a.jobs) as pool:
        futures=[]
        for v in (0,30,5,15):
            training=load_examples(a.labels,v,train_seeds)
            diagnostic=load_examples(a.labels,v,check)
            for task in [t for t in cells if t[0]==v]:
                _,s,actor=task
                path=a.out/f"prefit/v{v}/{actor}_s{s}"
                e=read(a.development_panel/f"v{v}/{actor}_s{s}/evaluation.json")
                if e["evaluation_phase"]!="validation" or e["evaluation_seeds"]!=frozen["scenarios"]:
                    raise ValueError("Expected the development panel")
                if not (path/"prefit.json").exists():
                    distill(e,s,training,diagnostic,path)
                futures.append(pool.submit(run,task))
        for future in futures:
            future.result()
    if any(sha(ROOT/name)!=h for name,h in frozen["sources"].items()):
        raise ValueError("Source changed during teacher study")


if __name__=="__main__":
    main()
