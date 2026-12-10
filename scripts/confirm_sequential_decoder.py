"""Freeze the initial sequential decoder and evaluate independent final policies without selection."""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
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
from run_mobile_study import manifest,read,write
from run_paper_mobile import OUT,run_cell
from scripts.confirm_matched_backbones import save_exclusive
from scripts.report_paper_pairs import compute
from scripts.train_sequential_credit import ANCHORS,configure,evaluate,shared_network

DEV=ROOT/"reports/paper-mobile/development"
POLICIES=DEV/"sequential-credit/policies.zip"
TEACHER=DEV/"causal-teacher-data.zip"
LOCK=ROOT/"reports/paper-mobile/sequential-confirmation/freeze.json"
RUN=OUT/"sequential_confirmation_107500"
ACTORS=("original","track_mlp","transformer")
SEEDS=(593,661,743,829,947)
SPEEDS=(0,5,15,30)
SCENES=list(range(107500,107520))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protocol():
    sources=manifest()
    # Include scripts imported by the decoder, data collection and statistical summaries.
    pending=[Path(__file__).resolve(),ROOT/"scripts/confirm_sequential_baselines.py"]
    while pending:
        path=pending.pop()
        rel=path.relative_to(ROOT).as_posix()
        if rel in sources:
            continue
        sources[rel]=digest(path)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
            modules=[node.module] if isinstance(node,ast.ImportFrom) else (
                [item.name for item in node.names] if isinstance(node,ast.Import) else [])
            for module in modules:
                if module and module.startswith("scripts."):
                    pending.append(ROOT/(module.replace(".","/")+".py"))
    prev=read(ROOT/"reports/paper-mobile/confirmation-92f8eaafc694/freeze.json")
    common=prev["common"]
    matched=dict(paper_share_actor=1,gamma=0.,reward_mode="team_rate",paper_peer_baseline=0,
                 paper_update_backend="batched",lr=.0003)
    return dict(seeds=list(SEEDS),speeds=list(SPEEDS),scenarios=SCENES,steps=9600,common=common,
                settings={"original":prev["settings"]["original"],"transformer":matched,"track_mlp":matched},
                policy="initial sequential decoder; causal ridge scores and fixed per-speed anchor; greedy conditional choices",
                order_rng=71104,logit_scale=5,anchors={str(v):a for v,a in ANCHORS.items()},
                teacher_training_scenes=list(range(410000,410016)),
                shared_teacher_cost="16 x 200 slots per speed; 10 sampled slots per scene with Monte Carlo coordinate-action labels; both sequential methods reuse the same fitted ridge",
                teacher_sha256=digest(TEACHER),ridge_archive_sha256=digest(POLICIES),sources=sources,
                calibration="final 9600-step checkpoint; no intermediate selection",
                hypotheses=["Transformer minus paper MAPPO","Transformer minus matched sequential MLP",
                            "static ordering versus fixed and centralized one-round causal planner",
                            "trend and three adjacent changes, report either direction"],
                comparison="200 continuous steps, 100 seconds, delivered JT-deduplicated Mbps; pair whole training seeds and scenarios across four speeds")


def center_and_weights(net,speed):
    with zipfile.ZipFile(TEACHER) as archive:
        observations=[]
        for scene in range(410000,410016):
            with np.load(io.BytesIO(archive.read(f"v{speed}/s{scene}.npz"))) as data:
                observations.append(torch.from_numpy(data["obs"]).to(torch.float32))
    with torch.inference_mode():
        center=net(torch.cat(observations).reshape(-1,64)).mean(0).numpy()
    with zipfile.ZipFile(POLICIES) as archive:
        with np.load(io.BytesIO(archive.read(f"ridge/{speed}.npz"))) as data:
            return center,data["weights"],data["bias"]


def decoded_panel(e):
    c=e["config"]
    speed,seed,actor=int(c["ue_speed"]),c["seed"],c["paper_actor"]
    env,_=configure(e,seed)
    net=shared_network(env,e)
    center,w,b=center_and_weights(net,speed)
    raw=evaluate(e,speed,seed,actor,net,center,w,b,np.zeros((20,9)),diagnostics=True)
    scenarios=[]
    for src,row in zip(e["scenarios"],raw,strict=True):
        if (src["scenario_seed"],src["initial_state_digest"])!=(row["scenario"],row["digest"]):
            raise ValueError("Scenario or digest mismatch")
        scenarios.append(dict(scenario_seed=row["scenario"],initial_state_digest=row["digest"],decision_steps=200,
                              sum_rate_mbps=row["rate_mbps"],**{k:row[k] for k in ("nonanchor_decisions","joint_action_counts",
                              "air_sum_rate_mbps","data_fronthaul_mbps","csi_age_p95_ms","fronthaul_service_utilization")}))
    return {k:e[k] for k in ("config","horizon","objective_seconds","evaluation_phase","evaluation_seeds",
                              "evaluation_protocol","run_dir")}|dict(scenarios=scenarios,
                              sum_rate_mbps=float(np.mean([s["sum_rate_mbps"] for s in scenarios])))


def train(task,reg):
    v,s,a=task
    path=RUN/"decoded"/f"v{v}/{a}_s{s}.json"
    if path.exists():
        result=read(path)
    else:
        e=run_cell(RUN/"base","dev",v,a,s,reg["steps"],reg["common"]|reg["settings"][a],
                   panel=(SCENES[0],len(SCENES),"test"),experiment_prefix="seq_confirm_107500")
        result=e if a=="original" else decoded_panel(e)
        write(path,result)
    c=result["config"]
    if (result["evaluation_phase"]!="test" or result["evaluation_seeds"]!=SCENES or
        (c["ue_speed"],c["seed"],c["paper_actor"],c["num_env_steps"])!=(v,s,a,9600) or
        any(c[k]!=value for k,value in reg["settings"][a].items()) or
        c["experiment_name"]!=f"seq_confirm_107500_v{v}_{a}_s{s}" or
        [row["scenario_seed"] for row in result["scenarios"]]!=SCENES):
        raise ValueError("Unexpected checkpoint, budget or test panel")
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("freeze","evaluate","report"))
    p.add_argument("--jobs",type=int,default=3)
    args=p.parse_args()
    reg=protocol()
    if args.stage=="freeze":
        save_exclusive(LOCK,reg)
        save_exclusive(RUN/"freeze.json",reg)
        return
    if read(LOCK)!=reg or read(RUN/"freeze.json")!=reg:
        raise ValueError("Frozen protocol differs from current inputs")
    keys=[(v,s,a) for s in SEEDS for v in SPEEDS for a in ACTORS]
    if args.stage=="evaluate":
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            for _ in pool.map(lambda task:train(task,reg),keys):
                pass
    else:
        baselines=read(RUN/"baselines.json")
        cells={a:{(v,s):read(RUN/"decoded"/f"v{v}/{a}_s{s}.json") for v in SPEEDS for s in SEEDS} for a in ACTORS}
        for name in ("fixed","planner"):
            cells[name]={(v,s):baselines[name][str(v)] for v in SPEEDS for s in SEEDS}
        contrasts={}
        for a,b in (("transformer","original"),("transformer","track_mlp"),("transformer","planner"),
                    ("track_mlp","planner"),("transformer","fixed"),("track_mlp","fixed")):
            summary,rows=compute(cells[a],cells[b])
            contrasts[f"{a}_minus_{b}"]=summary|dict(paired_scenes=rows)
        write(RUN/"summary.json",contrasts)
    if protocol()!=reg:
        raise RuntimeError("Source changed during confirmation")


if __name__=="__main__":
    torch.set_num_threads(1)
    main()
