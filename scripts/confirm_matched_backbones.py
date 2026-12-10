"""Freeze matched development choices and evaluate them on the registered blind panel."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_mobile_study import execute, read, write
from run_paper_mobile import OUT, SPEEDS, run_cell
from scripts.report_paper_pairs import compute

TRAIN = (101,211,307,419,523)
SCENARIOS = list(range(103000,103020))
ACTORS = ("original","track_mlp","transformer")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def lock_inputs(cal):
    reg = read(cal/"registration.json")
    chosen = read(cal/"selected.json")
    if (reg["steps"] != 9600 or reg["speeds"] != list(SPEEDS) or reg["training_seeds"] != [353,467]
            or reg["scenarios"] != list(range(90600,90608)) or set(reg["settings"]) != set(ACTORS)):
        raise ValueError("Unrecognized calibration panel")
    hashes = reg["sources"].copy()
    for name, expected in hashes.items():
        if digest(ROOT/name) != expected:
            raise ValueError(f"Source differs from the calibration run: {name}")
    for name in ("scripts/confirm_matched_backbones.py","scripts/report_paper_pairs.py"):
        hashes[name] = digest(ROOT/name)
    raw = {}
    for actor in ACTORS:
        means = []
        for index, settings in enumerate(reg["settings"][actor]):
            folders = list(cal.glob(f"mc_*_{actor}_{index}"))
            if len(folders) != 1:
                raise ValueError("Missing or ambiguous calibration variant")
            rates = []
            for v in SPEEDS:
                for seed in reg["training_seeds"]:
                    path = folders[0]/f"v{v}/{actor}_s{seed}/evaluation.json"
                    e = read(path)
                    if (e["evaluation_phase"] != "validation" or e["evaluation_seeds"] != reg["scenarios"]
                            or e["config"]["seed"] != seed or e["config"]["ue_speed"] != v
                            or e["config"]["paper_actor"] != actor or e["config"]["num_env_steps"] != reg["steps"]
                            or any(e["config"][k]!=val for k,val in settings.items())):
                        raise ValueError(f"Calibration mismatch: {path}")
                    raw[path.relative_to(cal).as_posix()] = digest(path)
                    rates.append(e["sum_rate_mbps"])
            means.append(sum(rates)/len(rates))
        best = max(range(len(means)),key=means.__getitem__)
        if chosen[actor] != dict(index=best,settings=reg["settings"][actor][best],mean_mbps=means):
            raise ValueError(f"Selection does not reproduce for {actor}")
    return dict(sources=hashes,calibration_data=raw,settings={a:chosen[a]["settings"] for a in ACTORS},
                steps=reg["steps"],common=reg["environment"],train_seeds=TRAIN,scenarios=SCENARIOS,
                speeds=SPEEDS,baseline=read(OUT/"calibrated_baseline_comparison/choices.json"),
                bootstrap="paired by training seed and scenario with shared draws across speeds",
                primary="100-second delivered team Sum Rate, one count per JT payload",
                checkpoint="last full update")


def save_exclusive(path, value):
    payload = json.dumps(value, sort_keys=True, indent=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x",encoding="utf8") as stream:
            stream.write(payload)
    except FileExistsError:
        if read(path) != json.loads(payload):
            raise ValueError(f"Existing lock belongs to another selection: {path}")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("freeze","final"))
    p.add_argument("calibration",type=Path)
    p.add_argument("--jobs",type=int,default=3)
    args=p.parse_args()
    if args.jobs < 1:
        p.error("--jobs must be positive")
    freeze=lock_inputs(args.calibration)
    ident=sha256(json.dumps(freeze,sort_keys=True).encode()).hexdigest()[:12]
    out=OUT/f"matched_confirmation_{ident}"
    if args.phase=="freeze":
        save_exclusive(out/"freeze.json",freeze)
        print(out/"freeze.json")
        return
    if read(out/"freeze.json") != json.loads(json.dumps(freeze)):
        raise ValueError("Frozen protocol no longer matches calibration")
    save_exclusive(OUT/"confirmatory-103000-103019.json",dict(study=out.name,lock_sha256=digest(out/"freeze.json")))
    tasks=[(v,s,a) for s in TRAIN for v in SPEEDS for a in ACTORS]
    def train(task):
        v,s,a=task
        result=run_cell(out/f"final_{ident}_{a}","dev",v,a,s,freeze["steps"],
                        freeze["common"] | freeze["settings"][a], panel=(SCENARIOS[0],len(SCENARIOS),"test"))
        if (result["config"]["paper_actor"]!=a or result["config"]["seed"]!=s or
                any(result["config"][k]!=val for k,val in freeze["settings"][a].items())):
            raise ValueError("Final checkpoint does not match frozen settings")
        return result
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results=dict(zip(tasks,pool.map(train,tasks),strict=True))
    refs={}
    for v in SPEEDS:
        run=Path(results[v,TRAIN[0],"original"]["run_dir"])
        directory=out/f"heuristic_v{v}"
        path=directory/(run.name+".json")
        if not path.exists():
            execute("evaluate_iicms.py",dict(run_dir=run,seed_start=SCENARIOS[0],episodes=len(SCENARIOS),
                    phase="test",device="cpu",horizon=200,out=directory) | freeze["baseline"][str(v)]["args"],
                    [],directory/"eval.log")
        refs[v]=read(path)
    for a in ACTORS:
        for reference in (("original","track_mlp","heuristic") if a=="transformer" else ("heuristic",)):
            left={(v,s):results[v,s,a] for v in SPEEDS for s in TRAIN}
            right={(v,s):refs[v] if reference=="heuristic" else results[v,s,reference] for v,s in left}
            summary,rows=compute(left,right)
            if summary["phase"]!="test" or summary["scenario_seeds"]!=SCENARIOS:
                raise ValueError("Evaluation used an unexpected scenario panel")
            write(out/f"{a}_minus_{reference}.json",summary | dict(paired_scenes=rows))
    if any(digest(ROOT/name)!=h for name,h in freeze["sources"].items()):
        raise RuntimeError("Source changed during independent testing")


if __name__=="__main__":
    main()
