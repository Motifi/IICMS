"""Development upper bound from charging each delivered UE bit to its primary AP."""
from argparse import ArgumentParser, Namespace
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.runtime_env import normalize_thread_environment
normalize_thread_environment()
import numpy as np
from evaluate_iicms import IICMSMobileDiscreteActionEnv, initial_state_digest, resolve_fixed_action
from run_mobile_study import read


def bounds(evaluation):
    if (evaluation["evaluation_seeds"] != list(range(90500, 90508))
            or evaluation["horizon"] != 200 or evaluation["fixed_action"] != "NC"):
        raise ValueError("Expected the registered 100-second NC development trajectories")
    for scene in evaluation["scenarios"]:
        env = IICMSMobileDiscreteActionEnv()
        env.configure(Namespace(**(evaluation["config"] | {"seed": scene["scenario_seed"]})))
        env.reset()
        assert initial_state_digest(env) == scene["initial_state_digest"]
        core = env.env
        if core.radio_model != "paper" or any(ranks[0] != 0 for ranks in core.joint_action_cluster_ranks):
            raise ValueError("Every admissible action must serve its primary AP")
        action = resolve_fixed_action(env,"NC")[1]
        encoded = np.eye(len(core.action_names))[np.full(env.num_agent, action)]
        cap = core.backhaul_caps / (core.paper_parameters.paper_xi * 1e6)
        capacities, rates, occupied_counts = [], [], []
        for _ in range(200):
            # Current large-scale gains fix the primary AP independently of policy.
            primary = core._candidate_ap_order()[:, 0]
            occupied = np.unique(primary)
            _, _, _, infos = env.step(encoded)
            assert np.array_equal(core._radio.schedule.serving.argmax(1), primary)
            rate = sum(item["inst_rate"] for item in infos)/1e6
            ceiling = cap[occupied].sum()
            assert rate <= ceiling + 1e-7
            capacities.append(ceiling)
            occupied_counts.append(len(occupied))
            rates.append(rate)
        np.testing.assert_allclose(np.mean(rates),scene["sum_rate_mbps"],rtol=1e-10)
        yield dict(speed=evaluation["config"]["ue_speed"],scenario=scene["scenario_seed"],
                   occupied_primary_aps=np.mean(occupied_counts), all_ap_capacity_mbps=cap.sum(),
                   upper_bound_mbps=np.mean(capacities), nc_mbps=np.mean(rates))


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("fixed_panel", type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    rows = []
    for v in (0,5,15,30):
        group = list(bounds(read(args.fixed_panel/f"v{v}/NC/evaluation.json")))
        rows.extend(group)
        print(v,np.mean([r["upper_bound_mbps"] for r in group]),flush=True)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("w",newline="",encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
