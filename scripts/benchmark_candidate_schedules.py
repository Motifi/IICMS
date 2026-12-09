"""Benchmark candidate mask construction and a complete 200-step CPU policy rollout."""
import argparse
import io
import json
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from algorithms.algorithm.r_actor_critic import R_Actor
from envs.physical_downlink import Schedule
from run_mobile_study import write
from scripts import train_sequential_credit as policy


def scalar_menu(core):
    menu = []
    for i,(mode,_) in enumerate(core.joint_actions):
        clusters = core._clusters_for_actions(np.full(core.agent_num,i))
        menu.append(Schedule.from_clusters(np.full(core.agent_num,mode),clusters,core.ap_num))
    return tuple(np.stack([getattr(s,k) for s in menu]) for k in ("mode","serving","protect"))


def main():
    torch.set_num_threads(1)
    folder = ROOT / "reports/paper-mobile/development"
    tag = "v30_transformer_s137"
    with zipfile.ZipFile(folder / "sequential-credit/policies.zip") as z:
        e = json.loads(z.read(f"config/{tag}.json"))
        e["scenarios"] = e["scenarios"][:1]
        env,_ = policy.configure(e,137)
        module = R_Actor(argparse.Namespace(**e["config"]),env.observation_space[0],env.action_space[0])
        net = torch.nn.Sequential(module.base,module.act.action_out.linear).eval()
        state = torch.load(io.BytesIO(z.read(f"actors/{tag}.pt")),weights_only=True)
        net.load_state_dict(state["model"])
        with np.load(io.BytesIO(z.read("ridge/30.npz"))) as ridge:
            weights,bias = ridge["weights"],ridge["bias"]
        adapter = np.load(io.BytesIO(z.read(f"adapters/{tag}.npy")))
    results = {"scalar":[], "vectorized":[]}
    vectorized = policy.action_menu
    reference = None
    for lhs,rhs in zip(scalar_menu(env.env),vectorized(env.env),strict=True):
        np.testing.assert_array_equal(lhs,rhs)
    # Warm up imports and the CPU model before alternating implementations.
    net(torch.zeros((30,64)))
    try:
        for method in ("scalar","vectorized","vectorized","scalar","scalar","vectorized"):
            policy.action_menu = scalar_menu if method=="scalar" else vectorized
            start = time.perf_counter()
            for _ in range(400):
                policy.action_menu(env.env)
            menu_us = (time.perf_counter()-start)*1e6/400
            start = time.perf_counter()
            row, = policy.evaluate(e,30,137,"transformer",net,state["center"].numpy(),weights,bias,adapter)
            elapsed = time.perf_counter()-start
            if reference is None:
                reference = row
            if row != reference:
                raise ValueError("Rollout results differ")
            results[method].append(dict(menu_us=menu_us,rollout_seconds=elapsed))
    finally:
        policy.action_menu = vectorized
    write(folder/"candidate-schedule-timing.json",dict(repeats=3,menu_calls=400,decision_steps=200,
                                                    scenario_result=reference,measurements=results))
    print(results)


if __name__ == "__main__":
    main()
