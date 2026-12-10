"""Budget-matched tuning of the history actors and the independent paper reference."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_mobile_study import manifest, write
from run_paper_mobile import COMMON, OUT, SPEEDS, run_cell


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    sources = manifest()
    sources["scripts/calibrate_paper_backbones.py"] = sha256(Path(__file__).read_bytes()).hexdigest()
    signature = sha256(json.dumps(sources,sort_keys=True).encode()).hexdigest()[:10]
    out = OUT / ("matched_cal_" + signature)
    common = dict(device="cpu",paper_radio_device="numpy",obs_frames=4)
    matched = dict(paper_share_actor=1,gamma=0.0,reward_mode="team_rate",lr=0.0003)
    settings = {
        "original":[dict(paper_share_actor=0,lr=lr) for lr in (.0001,.0003)],
        **{a:[matched | dict(paper_peer_baseline=flag) for flag in (0,1)]
           for a in ("track_mlp","transformer")},
    }
    steps = 9600
    seeds = (353,467)
    scenarios = list(range(90600,90608))
    write(out/"registration.json",dict(environment=COMMON | common,settings=settings,speeds=SPEEDS,
          steps=steps,training_seeds=seeds,scenarios=scenarios,sources=sources,
          selection="equal-weight mean delivered Mbps across all speeds, training seeds and scenarios; ties choose first configuration"))
    tasks = [(v,s,a,i) for s in seeds for v in SPEEDS for a,grid in settings.items() for i in range(len(grid))]

    def train(task):
        v,s,a,i = task
        folder = out / f"mc_{signature}_{a}_{i}"
        result = run_cell(folder,"dev",v,a,s,steps,common | settings[a][i],panel=(90600,8,"validation"))
        cfg = result["config"]
        assert all(cfg[k] == val for k,val in (common | settings[a][i]).items())
        assert cfg["seed"] == s and cfg["ue_speed"] == v and cfg["num_env_steps"] == steps
        assert result["evaluation_seeds"] == scenarios and result["objective_seconds"] == 100
        assert result["evaluation_phase"] == "validation"
        return result

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results = dict(zip(tasks,pool.map(train,tasks),strict=True))
    if any(sha256((ROOT/n).read_bytes()).hexdigest()!=h for n,h in sources.items()):
        raise RuntimeError("Source changed during matched calibration")
    for speed in SPEEDS:
        panels = {tuple(r["initial_state_digest"] for r in e["scenarios"])
                  for (v,_,_,_),e in results.items() if v == speed}
        if len(panels) != 1:
            raise RuntimeError("Scenario mismatch across candidates")
    scores = {}
    for actor, grid in settings.items():
        means = [sum(results[v,s,actor,i]["sum_rate_mbps"] for v in SPEEDS for s in seeds)
                 / (len(SPEEDS)*len(seeds)) for i in range(len(grid))]
        choice = max(range(len(grid)), key=means.__getitem__)
        scores[actor] = dict(mean_mbps=means,index=choice,settings=grid[choice])
    write(out/"selected.json",scores)
    print(json.dumps(scores),flush=True)


if __name__ == "__main__":
    main()
