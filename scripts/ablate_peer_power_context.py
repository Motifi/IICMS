"""Separate the mean logit offset from per-slot variation of the trained power-share features."""
import csv
import io
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.runtime_env import normalize_thread_environment
normalize_thread_environment()
import numpy as np
import torch
from evaluate_iicms import resolve_fixed_action
from run_mobile_study import write
from scripts.replay_sequential_credit import archived_actor
from scripts.train_sequential_credit import (ANCHORS, action_menu, base_scores, branches, configure,
                                             evaluate, report_features)
from scripts.report_sequential_backbone import BASE, panel_from_rows
from scripts.report_paper_pairs import compute


def training_mean(e, speed, net, center, w, b, adapter, training):
    peer = w[-20:]
    total = np.zeros(adapter.shape[0] - len(peer))
    count = 0
    encoding = np.eye(9, dtype=np.float32)
    for scene in training:
        env, obs = configure(e, scene)
        core = env.env
        anchor = resolve_fixed_action(env, ANCHORS[speed])[1]
        rng = np.random.default_rng([71104, scene])
        for _ in range(200):
            ap = report_features(core)
            base = base_scores(net, center, w, b, obs, ap)
            profiles, context, _ = branches(action_menu(core), core._candidate_ap_order(), ap, anchor,
                                            rng.permutation(env.num_agent), base, peer, adapter)
            total += context[:, len(peer):].sum(axis=0)
            count += len(context)
            obs, _, _, _ = env.step(encoding[profiles[0]])
    if count != len(training) * 200 * 30:
        raise ValueError("Incomplete training feature mean")
    return total / count


def main():
    torch.set_num_threads(1)
    original = BASE / "peer-power-context"
    training = list(range(450000, 450004))
    arms = ("removed", "mean-only", "variation-only")
    outputs = {arm: BASE / ("power-" + arm) for arm in arms}
    results = {arm: [] for arm in arms}
    means = {}
    for out in outputs.values():
        out.mkdir(exist_ok=True)
    with zipfile.ZipFile(original / "policies.zip") as z:
        reg = json.loads(z.read("registration.json"))
        if not reg["power_context"] or not set(training) <= set(reg["training_pool"]):
            raise ValueError("Wrong training policy or calibration scenes")
        for speed in (30, 0, 15, 5):
            with np.load(io.BytesIO(z.read(f"ridge/{speed}.npz"))) as data:
                w,b = data["weights"],data["bias"]
            for seed in reg["seeds"]:
                for actor in ("transformer", "track_mlp"):
                    e,net,center,adapter = archived_actor(z,speed,seed,actor,initial=False)
                    if adapter.shape != (30,9):
                        raise ValueError("Expected ten extra power-share features")
                    mean = training_mean(e,speed,net,center,w,b,adapter,training)
                    offset = mean @ adapter[20:]
                    means[f"v{speed}_{actor}_s{seed}"] = dict(mean=mean.tolist(), logit_offset=offset.tolist())
                    # The radio scores and b enter branches divided by five.
                    for arm,weights,bias in (("removed",adapter[:20],b),("mean-only",adapter[:20],b+5*offset),
                                             ("variation-only",adapter,b-5*offset)):
                        results[arm].extend(evaluate(e,speed,seed,actor,net,center,w,bias,weights))
                    print(speed,seed,actor,flush=True)
    for arm,out in outputs.items():
        rows=results[arm]
        with (out/"scenes.csv").open("w",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        tf,mlp=(panel_from_rows(out.name,a) for a in ("transformer","track_mlp"))
        write(out/"paired.json",{name:compute(left,right)[0] for name,left,right in (
                ("matched_mlp",tf,mlp),("tf_minus_full",tf,panel_from_rows(original.name,"transformer")),
                ("mlp_minus_full",mlp,panel_from_rows(original.name,"track_mlp")))})
    write(original/"training-feature-means.json",dict(scenes=training,observations_per_model=24000,models=means))


if __name__ == "__main__":
    main()
