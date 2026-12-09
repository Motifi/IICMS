"""Separate the learned state-dependent PPO score from its learned action intercept."""
import argparse
import csv
import io
import json
import zipfile
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.runtime_env import normalize_thread_environment
normalize_thread_environment()
import numpy as np
import torch
from algorithms.algorithm.r_actor_critic import R_Actor
from scripts.replay_sequential_credit import key
from scripts.train_sequential_credit import configure, evaluate, teacher_center
from run_mobile_study import write


def run(archive, out, replay=False):
    torch.set_num_threads(1)
    teacher = ROOT / "analysis_outputs/paper_mobile/causal_teacher_training_v1"
    out.mkdir(parents=True, exist_ok=True)
    centers = {}
    registration = dict(transform="replace original PPO logit mean with updated model mean on training data",
                        teacher_scenes=list(range(410000,410016)), evaluation=list(range(90500,90508)))
    if replay:
        centers = json.loads((out / "training-centers.json").read_text())
        with (out / "scenes.csv").open() as stream:
            reference = {(int(r["speed"]),r["actor"],int(r["train_seed"]),int(r["scenario"])):r
                         for r in csv.DictReader(stream)}
        errors = []
    else:
        write(out / "registration.json", registration)
    rows = []
    with zipfile.ZipFile(archive) as z:
        for v in (30, 0, 15, 5):
            with np.load(io.BytesIO(z.read(f"ridge/{v}.npz"))) as weights:
                w, b = weights["weights"], weights["bias"]
            for actor in ("transformer", "track_mlp"):
                for seed in (137,251):
                    tag = key(v,seed,actor)
                    e = json.loads(z.read(f"config/{tag}.json"))
                    env, _ = configure(e,seed)
                    module = R_Actor(argparse.Namespace(**e["config"]),env.observation_space[0],env.action_space[0])
                    net = torch.nn.Sequential(module.base,module.act.action_out.linear).eval()
                    net.load_state_dict(torch.load(io.BytesIO(z.read(f"updated/{tag}.pt")),weights_only=True))
                    center = (np.asarray(centers[tag],dtype=np.float32) if replay
                              else teacher_center(net,teacher,v))
                    centers[tag] = center.tolist()
                    adapter = np.load(io.BytesIO(z.read(f"adapters/{tag}.npy")),allow_pickle=False)
                    for row in evaluate(e,v,seed,actor,net,center,w,b,adapter):
                        if replay:
                            original = reference[v,actor,seed,row["scenario"]]
                            if (original["digest"] != row["digest"] or
                                    int(original["nonanchor_decisions"]) != row["nonanchor_decisions"]):
                                raise ValueError("Mismatched replay")
                            errors.append(abs(float(original["rate_mbps"])-row["rate_mbps"]))
                        rows.append(row)
            print(v,flush=True)
    if replay:
        if len(errors) != 128 or len(reference) != 128 or max(errors) > 1e-8:
            raise ValueError("Replay trajectory differs")
        print(len(errors),"replayed, max error Mbps",max(errors))
    else:
        with (out / "scenes.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        write(out / "training-centers.json", centers)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--replay",action="store_true")
    a = p.parse_args()
    run(a.archive,a.out,a.replay)
