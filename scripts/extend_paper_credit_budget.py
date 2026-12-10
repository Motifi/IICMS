"""Extend completed four-frame peer-credit runs to 19,200 steps with exact optimizer/RNG resume."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from run_mobile_study import read,write
from run_paper_mobile import SPEEDS,run_cell,summarize


def curve(run):
    with (run/"logs/curve.csv").open(encoding="utf-8-sig") as f:
        return [(int(r["environment_steps"]),float(r["sum_rate_mbps"])) for r in csv.DictReader(f)]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("--jobs",type=int,default=2)
    args=parser.parse_args()
    src=args.source.resolve()
    reg=read(src/"registration.json")
    if (reg["settings"]["obs_frames"],reg["settings"]["gamma"],reg["steps"])!=(4,0.,9600):
        raise ValueError("Expected the four-frame, one-step-advantage study")
    for name,h in reg["sources"].items():
        if sha256((ROOT/name).read_bytes()).hexdigest()!=h:
            raise ValueError(f"Cannot continue a different source version: {name}")
    out=src.parent/(src.name+"_19200_p1")
    write(out/"registration.json",reg | dict(steps=19200,source=str(src),peer_credit=[1],
          purpose="matched extra-budget sensitivity; primary final evaluation remains at 9600 steps"))
    actors=("track_mlp","transformer")
    seeds=reg["training_seeds"]
    cells=[(v,s,a) for s in seeds for v in SPEEDS for a in actors]
    def extend(cell):
        v,s,a=cell
        first=read(src/(src.name+"_p1")/f"v{v}/{a}_s{s}/evaluation.json")
        original=Path(first["run_dir"])
        state=original/"models/training_state.pt"
        if not state.is_file() or first["config"]["use_linear_lr_decay"]:
            raise ValueError(f"Exact continuation is unavailable for {original}")
        settings=reg["settings"] | dict(paper_peer_baseline=1,resume_training_state=str(state))
        e=run_cell(out,"dev",v,a,s,19200,settings)
        prefix=curve(original)
        full=curve(Path(e["run_dir"]))
        if (not prefix or prefix[-1][0]!=9600 or full[-1][0]!=19200 or full[:len(prefix)]!=prefix
                or e["evaluation_protocol"]["test_protocol_id"]!=first["evaluation_protocol"]["test_protocol_id"]):
            raise ValueError("Training prefix or evaluation protocol changed")
        return e
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        pairs={(v,s,"original" if a=="track_mlp" else "mobility"):e
               for (v,s,a),e in zip(cells,pool.map(extend,cells),strict=True)}
    summarize(out,pairs,seeds,"dev")


if __name__=="__main__":
    main()
