"""Save and verify trained and zero-correction sequential deployments from a portable archive."""
import argparse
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
import torch
import numpy as np
from algorithms.algorithm.r_actor_critic import R_Actor
from scripts.train_sequential_credit import evaluate,teacher_center,shared_network,configure,labels,fit,PANEL
from run_mobile_study import read


def key(v,seed,actor):
    return f"v{v}_{actor}_s{seed}"


@torch.inference_mode()
def pack(path,run):
    teacher=ROOT/"analysis_outputs/paper_mobile/causal_teacher_training_v1"
    train=read(teacher/"registration.json")["training_scenarios"]
    assert train==list(range(410000,410016))
    with zipfile.ZipFile(path,"w",compression=zipfile.ZIP_DEFLATED) as z:
        registration=read(run/"registration.json")
        z.write(run/"registration.json","registration.json")
        z.write(run/"scenes.csv","trained.csv")
        z.write(ROOT/"reports/paper-mobile/development/sequential-decoder/scenes.csv","initial.csv")
        for v in (0,5,15,30):
            e=read(PANEL/f"v{v}/transformer_s137/evaluation.json")
            x,y=map(np.concatenate,zip(*(labels(e,teacher,v,s) for s in train)))
            w,b=fit(x.astype(float),y.astype(float),3.)
            out=io.BytesIO()
            np.savez(out,weights=w,bias=b)
            z.writestr(f"ridge/{v}.npz",out.getvalue())
            for seed in (137,251):
                for actor in ("transformer","track_mlp"):
                    tag=key(v,seed,actor)
                    e=read(PANEL/f"v{v}/{actor}_s{seed}/evaluation.json")
                    env,_=configure(e,seed)
                    net=shared_network(env,e)
                    center=teacher_center(net,teacher,v)
                    src=dict(config=e["config"],scenarios=[{k:s[k] for k in ("scenario_seed","initial_state_digest")} for s in e["scenarios"]])
                    z.writestr(f"config/{tag}.json",json.dumps(src))
                    buf=io.BytesIO()
                    torch.save(dict(model=net.state_dict(),center=torch.from_numpy(center)),buf)
                    z.writestr(f"actors/{tag}.pt",buf.getvalue())
                    if registration.get("center_updates"):
                        z.write(run/f"center_{tag}.npy",f"centers/{tag}.npy")
                    if registration.get("train_backbone"):
                        z.write(run/f"backbone_{tag}.pt",f"updated/{tag}.pt")
                    z.write(run/f"adapter_{tag}.npy",f"adapters/{tag}.npy")


def verify(path,initial):
    with zipfile.ZipFile(path) as z:
        table="initial.csv" if initial else "trained.csv"
        rows={(int(r["speed"]),int(r["train_seed"]),r["actor"],int(r["scenario"])):r
              for r in csv.DictReader(io.StringIO(z.read(table).decode())) if r.get("sequential","1")=="1"}
        if len(rows)!=128:
            raise ValueError("Expected sixteen policies and eight evaluation trajectories each")
        errors=[]
        for v in (0,5,15,30):
            with np.load(io.BytesIO(z.read(f"ridge/{v}.npz"))) as weights:
                w,b=weights["weights"],weights["bias"]
            for seed in (137,251):
                for actor in ("transformer","track_mlp"):
                    tag=key(v,seed,actor)
                    e=json.loads(z.read(f"config/{tag}.json"))
                    env,_=configure(e,seed)
                    module=R_Actor(argparse.Namespace(**e["config"]),env.observation_space[0],env.action_space[0])
                    net=torch.nn.Sequential(module.base,module.act.action_out.linear).eval()
                    state=torch.load(io.BytesIO(z.read(f"actors/{tag}.pt")),weights_only=True,map_location="cpu")
                    updated=f"updated/{tag}.pt"
                    if not initial and updated in z.namelist():
                        net.load_state_dict(torch.load(io.BytesIO(z.read(updated)),weights_only=True,map_location="cpu"))
                    else:
                        net.load_state_dict(state["model"])
                    adapter=np.load(io.BytesIO(z.read(f"adapters/{tag}.npy")),allow_pickle=False)
                    if initial:
                        adapter=np.zeros_like(adapter)
                    center=state["center"].numpy()
                    if not initial and f"centers/{tag}.npy" in z.namelist():
                        center=np.load(io.BytesIO(z.read(f"centers/{tag}.npy")),allow_pickle=False)
                    for r in evaluate(e,v,seed,actor,net,center,w,b,adapter):
                        ref=rows[v,seed,actor,r["scenario"]]
                        assert ref["digest"]==r["digest"] and int(ref["nonanchor_decisions"])==r["nonanchor_decisions"]
                        errors.append(abs(r["rate_mbps"]-float(ref["rate_mbps"])))
        if len(errors)!=128 or max(errors)>1e-8:
            raise ValueError("Checkpoint replay did not reproduce the full panel")
        print(table,len(errors),"trajectories, max error Mbps",max(errors))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--pack-from",type=Path)
    mode.add_argument("--initial",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(1)
    if a.pack_from:
        pack(a.archive,a.pack_from)
    verify(a.archive,a.initial)
