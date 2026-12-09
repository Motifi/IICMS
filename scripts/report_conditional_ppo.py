"""Summarize conditional PPO and pair it with its inference-only starting policy."""
from argparse import ArgumentParser
import csv
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.audit_actor_attribution import STAGES
from scripts.report_paper_pairs import panel,compute
from scripts.train_paper_interference_feedback import PANEL
from run_mobile_study import read,write


def table(path):
    with path.open() as f:
        rows=list(csv.DictReader(f))
    cells={(r["actor"],int(r["speed"]),int(r["train_seed"]),int(r["scenario"])):r for r in rows}
    if len(cells)!=128 or len(rows)!=128:
        raise ValueError("Expected 128 unique scene records")
    return cells


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    rows=table(a.run/"scenes.csv")
    dev=ROOT/"reports/paper-mobile/development"
    starting=table(dev/"radio-prior-ppo.csv")
    methods={}
    for actor in ("transformer","track_mlp"):
        source=panel(PANEL,actor)
        for treatment in (False,True):
            cells={}
            for (v,s),e in source.items():
                scenes=[]
                for ref in e["scenarios"]:
                    key=(actor,v,s,ref["scenario_seed"])
                    if rows[key]["digest"]!=ref["initial_state_digest"]:
                        raise ValueError("Scenario does not match")
                    rate=float(rows[key]["rate_mbps"] if treatment else starting[key]["combined_mbps"])
                    scenes.append(ref | {"sum_rate_mbps":rate})
                cells[v,s]=e | {"scenarios":scenes,"sum_rate_mbps":sum(r["sum_rate_mbps"] for r in scenes)/len(scenes)}
            methods[actor,treatment]=cells
    results={}
    for label,ref in (("matched_mlp",methods["track_mlp",True]),("starting_tf",methods["transformer",False]),
                      ("paper_reference",panel(STAGES["independent_original"]["panel"],"original"))):
        results[label]=compute(methods["transformer",True],ref)[0]
    write(a.out/"paired.json",results)
    for name in ("scenes.csv","registration.json"):
        (a.out/name).write_bytes((a.run/name).read_bytes())
    write(a.out/"curves.json",{f.stem:read(f) for f in sorted(a.run.glob("curve_*.json"))})
    for label,r in results.items():
        print(label,r["gain_mbps"],r["slope"],r["slope_ci95"])


if __name__=="__main__":
    main()
