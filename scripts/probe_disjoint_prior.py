"""Actor-free control for disjoint AP switch selection on both existing validation panels."""
import csv
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.probe_joint_switches import trajectory,PANEL
from scripts.report_paper_pairs import panel,compute
from run_mobile_study import write
import numpy as np
import torch


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    base=ROOT/"analysis_outputs/paper_mobile"
    cal,=(base/"history_ablation_build/src/analysis_outputs/paper_mobile/matched_cal_20b895fc47").glob("mc_*_transformer_0")
    for label,folder in (("joint-switches",PANEL),("joint-switches-calibration",cal)):
        dest=ROOT/"reports/paper-mobile/development"/label
        source=panel(folder,"transformer")
        rows=[]
        for v in (0,5,15,30):
            e=next(e for (speed,_),e in source.items() if speed==v)
            with np.load(base/f"interference_feedback_v1/score_v{v}_feedback1.npz") as data:
                w,b=data["weights"],data["bias"]
            for s in e["scenarios"]:
                r=trajectory(e,s,None,None,w,b,v,"disjoint")
                rows.append(dict(speed=v,scenario=s["scenario_seed"],digest=s["initial_state_digest"],**r))
        with (dest/"no-actor.csv").open("w",newline="") as f:
            wr=csv.DictWriter(f,fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        print(label,flush=True)


def compare(folder):
    dest=ROOT/"reports/paper-mobile/development"/folder
    with (dest/"no-actor.csv").open() as f:
        prior={(int(r["speed"]),int(r["scenario"])):r for r in csv.DictReader(f)}
    with (dest/"scenes.csv").open() as f:
        tf={(int(r["speed"]),int(r["train_seed"]),int(r["scenario"])):r for r in csv.DictReader(f)
            if r["actor"]=="transformer" and (r.get("arm")=="disjoint" or r.get("sequential")=="1")}
    if len(prior)!=32 or len(tf)!=64:
        raise ValueError("Incomplete development or calibration panel")
    source=PANEL
    if folder.endswith("calibration"):
        base=ROOT/"analysis_outputs/paper_mobile/history_ablation_build/src/analysis_outputs/paper_mobile/matched_cal_20b895fc47"
        source,=base.glob("mc_*_transformer_0")
    left,right={},{}
    for (v,seed),e in panel(source,"transformer").items():
        for cells,data in ((left,tf),(right,prior)):
            scenes=[]
            for s in e["scenarios"]:
                sid=s["scenario_seed"]
                row=data[v,seed,sid] if cells is left else data[v,sid]
                assert row["digest"]==s["initial_state_digest"]
                scenes.append(s|{"sum_rate_mbps":float(row["rate_mbps"])})
            cells[v,seed]=e|{"scenarios":scenes,"sum_rate_mbps":np.mean([s["sum_rate_mbps"] for s in scenes])}
    write(dest/"tf-vs-no-actor.json",compute(left,right)[0])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-only",action="store_true")
    parser.add_argument("--sequential",action="store_true",help="compare completed sequential-decoder panels")
    args=parser.parse_args()
    if not (args.report_only or args.sequential):
        main()
    base="sequential-decoder" if args.sequential else "joint-switches"
    for suffix in ("","-calibration"):
        compare(base+suffix)
