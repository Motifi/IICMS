"""Development test of argmax versus temperature-scaled sampling from the same frozen PPO actor."""
from argparse import ArgumentParser, Namespace
from collections import Counter
import csv
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.runtime_env import normalize_thread_environment
normalize_thread_environment()
import numpy as np
import torch
from scripts.probe_paper_actor_history import shared_network
from evaluate_iicms import IICMSMobileDiscreteActionEnv, initial_state_digest
from run_mobile_study import read, write


@torch.inference_mode()
def trajectory(net, e, scene, temperature):
    seed = scene["scenario_seed"]
    env = IICMSMobileDiscreteActionEnv()
    env.configure(Namespace(**(e["config"] | {"seed":seed})))
    obs = env.reset()
    assert initial_state_digest(env) == scene["initial_state_digest"]
    rng = np.random.default_rng(np.random.SeedSequence([78851, seed]))
    encode = np.eye(len(env.env.action_names),dtype=np.float32)
    rates, counts = [], Counter()
    changed = 0
    for _ in range(200):
        logits = net(torch.as_tensor(obs)).numpy()
        greedy = logits.argmax(-1)
        actions = (logits + temperature * rng.gumbel(size=logits.shape)).argmax(-1)
        changed += np.count_nonzero(actions != greedy)
        counts.update(env.env.action_names[i] for i in actions)
        obs, _, _, infos = env.step(encode[actions])
        rates.append(sum(info["inst_rate"] for info in infos)/1e6)
    rate = float(np.mean(rates))
    if temperature == 0:
        np.testing.assert_allclose(rate, scene["sum_rate_mbps"],atol=1e-8,rtol=1e-10)
        assert dict(counts) == {k:int(v) for k,v in scene["joint_action_counts"].items() if v}
    return dict(speed=e["config"]["ue_speed"],actor=e["config"]["paper_actor"],train_seed=e["config"]["seed"],
                scenario=seed, temperature=temperature, rate_mbps=rate, gain_mbps=rate-scene["sum_rate_mbps"],
                exploratory_decisions=changed,**{k:counts[k] for k in env.env.action_names})


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("development_panel",type=Path)
    p.add_argument("--out",required=True,type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    temperatures = [0, .35, 1.]
    registration = dict(speeds=[0,5,15,30],training_seeds=[137,251],scenarios=list(range(90500,90508)),
                        temperatures=temperatures,gumbel_seed_prefix=78851,actors=["transformer","track_mlp"],
                        steps=200,checkpoint="same trained shared four-frame actor, unchanged weights")
    write(args.out/"registration.json",registration)
    rows = []
    for speed in registration["speeds"]:
        for train_seed in registration["training_seeds"]:
            for actor in registration["actors"]:
                e = read(args.development_panel / f"v{speed}/{actor}_s{train_seed}/evaluation.json")
                if (e["evaluation_phase"] != "validation" or e["evaluation_seeds"] != registration["scenarios"]
                    or e["config"]["ue_speed"] != speed or e["config"]["seed"] != train_seed
                    or e["config"]["paper_actor"] != actor or e["objective_seconds"] != 100):
                    raise ValueError("Unexpected development cell")
                env = IICMSMobileDiscreteActionEnv()
                env.configure(Namespace(**e["config"]))
                network = shared_network(env,e)
                for scene in e["scenarios"]:
                    for temperature in temperatures:
                        rows.append(trajectory(network,e,scene,temperature))
                print(speed,train_seed,actor,flush=True)
    with (args.out/"scenes.csv").open("w",newline="",encoding="utf8") as output:
        writer=csv.DictWriter(output,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
