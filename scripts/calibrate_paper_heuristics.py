"""Calibrate fixed actions, RSSI and causal greedy on a common independent panel."""
import argparse
from hashlib import sha256
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_mobile_study import execute, read, write
from run_paper_mobile import OUT, SPEEDS


def grid():
    fixed = ["NC", *[f"{mode}_L{size}" for mode in ("CB","JT") for size in (2,3,4,5)]]
    return {
        "fixed": [{ "fixed_action": name } for name in fixed],
        "rssi": [dict(baseline_policy="rssi", rssi_cluster_size=size, rssi_threshold_lo=lo,
                      rssi_threshold_hi=hi) for size in (2,3,4,5) for lo,hi in ((.05,1),(.25,4),(1,20))],
        "greedy": [dict(baseline_policy="greedy", greedy_rounds=r) for r in (1,2)],
    }


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference_panel",type=Path,help="Paper dev panel with vSPEED/original_s137/evaluation.json")
    args=p.parse_args()
    search=grid()
    out=OUT/"heuristic_native_calibration"
    sources=("evaluate_iicms.py","utils/causal_greedy.py","envs/paper_downlink.py","envs/env_iicms_mobile.py",
             "scripts/calibrate_paper_heuristics.py")
    reg=dict(grid=search,calibration=list(range(90600,90608)),development=list(range(90500,90508)),
             horizon=200,sources={s:sha256((ROOT/s).read_bytes()).hexdigest() for s in sources},
             reference={str(v):sha256((args.reference_panel/f"v{v}/original_s137/evaluation.json").read_bytes()
                                      ).hexdigest() for v in SPEEDS})
    if (out/"registration.json").exists() and read(out/"registration.json")!=reg:
        raise ValueError("Existing calibration directory belongs to a different reference or source")
    write(out/"registration.json",reg)
    chosen={}
    for v in SPEEDS:
        ref=read(args.reference_panel/f"v{v}/original_s137/evaluation.json")
        run=Path(ref["run_dir"])
        if (ref["config"]["ue_speed"]!=v or ref["config"]["radio_model"]!="paper"
                or ref["evaluation_phase"]!="validation" or ref["evaluation_seeds"]!=reg["development"]):
            raise ValueError("Unexpected source environment")
        protocols={}
        def evaluate(family,index,first):
            settings=search[family][index]
            folder=out/f"v{v}"/f"{first}_{family}_{index}"
            path=folder/(run.name+".json")
            if not path.exists():
                execute("evaluate_iicms.py",dict(run_dir=run,episodes=8,horizon=200,seed_start=first,
                    phase="validation",device="cpu",out=folder) | settings,[],folder/"eval.log")
            e=read(path)
            if (e["evaluation_seeds"]!=list(range(first,first+8)) or e["objective_seconds"]!=100
                    or any(e[k]!=val for k,val in settings.items())):
                raise ValueError(f"Invalid cached evaluation: {path}")
            protocol=e["evaluation_protocol"]["test_protocol_id"]
            if first==90500 and protocol!=ref["evaluation_protocol"]["test_protocol_id"]:
                raise ValueError("Development scenario pairing failed")
            if protocol!=protocols.setdefault(first,protocol):
                raise ValueError("Calibration scenario pairing failed")
            return e["sum_rate_mbps"]
        families={}
        for family,configs in search.items():
            scores=[evaluate(family,i,90600) for i in range(len(configs))]
            winner=max(range(len(scores)),key=scores.__getitem__)
            families[family]=dict(index=winner,score=scores[winner],settings=configs[winner],
                                  development_mbps=evaluate(family,winner,90500))
        write(out/f"v{v}/selection.json",families)
        best=max(families,key=lambda name:families[name]["score"])
        chosen[str(v)]=dict(calibration_scores={k:x["score"] for k,x in families.items()},
                  selected_family=best,args=families[best]["settings"],development_mbps=families[best]["development_mbps"])
    path=OUT/"calibrated_baseline_comparison/choices.json"
    if path.exists():
        old=read(path)
        for v,x in chosen.items():
            if (old[v]["args"]!=x["args"] or old[v]["selected_family"]!=x["selected_family"]
                    or abs(old[v]["development_mbps"]-x["development_mbps"])>1e-6
                    or any(abs(old[v]["calibration_scores"][k]-val)>1e-6 for k,val in x["calibration_scores"].items())):
                raise ValueError("Existing selected baseline differs; retained both calibration records")
    else:
        write(path,chosen)


if __name__=="__main__":
    main()
