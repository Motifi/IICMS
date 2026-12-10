"""Matched development experiment for group counterfactual credit in paper MAPPO."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_mobile_study import manifest, read, write
from run_paper_mobile import COMMON, OUT, run_cell


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("smoke","dev"))
    p.add_argument("--jobs",type=int,default=2)
    args=p.parse_args()
    smoke=args.stage=="smoke"
    steps=4 if smoke else 4800
    hashes=manifest()
    hashes["scripts/run_paper_paired_credit.py"]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    version=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()[:10]
    out=OUT/f"paired_credit_{version}_{args.stage}"
    settings=dict(device="cpu",paper_radio_device="numpy",paper_share_actor=1,gamma=0,
                  reward_mode="team_rate",paper_paired_group=5,obs_frames=4)
    seeds=[137] if smoke else [137,251]
    speeds=[30] if smoke else [0,30,5,15]
    actors=["track_mlp","transformer"]
    reg=dict(sources=hashes,settings=COMMON|settings,training_seeds=seeds,speeds=speeds,actors=actors,
             policy_environment_steps=steps,training_radio_slot_evaluations=2*steps,
             scenarios=[90450] if smoke else list(range(90500,90508)),checkpoint="last full update",
             primary_control="ordinary team PPO at 9600 radio slots; matched simulator-call budget",
             credit="five random focal UEs, replaced by NC in the reference simulator; team critic on all actual transitions")
    lock=out/"registration.json"
    if lock.exists() and read(lock)!=reg:
        raise ValueError("Existing registration differs")
    write(lock,reg)
    def run(task):
        v,s,a=task
        return run_cell(out,args.stage,v,a,s,steps,settings)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(run,[(v,s,a) for s in seeds for v in speeds for a in actors]))
    if any(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest for name,digest in hashes.items()):
        raise ValueError("Source changed during the experiment")


if __name__ == "__main__":
    main()
