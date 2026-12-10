"""From-scratch AP-track MAPPO comparison with a repeated-current-frame residual baseline."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from run_mobile_study import manifest,write
from run_paper_mobile import COMMON,OUT,run_cell
from scripts.report_paper_pairs import compute


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jobs",type=int,default=2)
    p.add_argument("--smoke-only",action="store_true")
    a=p.parse_args()
    if a.jobs<1:
        p.error("jobs must be positive")
    sources=manifest()
    sources["scripts/run_paper_history_difference.py"]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    fingerprint=hashlib.sha256(json.dumps(sources,sort_keys=True).encode()).hexdigest()[:12]
    root=OUT/f"history_difference_{fingerprint}"
    settings=dict(paper_share_actor=1,reward_mode="team_rate",gamma=0.,obs_frames=4,device="cuda",
                  paper_radio_device="numpy",paper_update_backend="batched",paper_peer_baseline=0)
    speeds=(30,0,15,5)
    actors=("transformer","track_mlp")
    seeds=(137,251)
    write(root/"registration.json",dict(sources=sources,settings=COMMON|settings,actors=actors,
          speeds=speeds,seeds=seeds,development=list(range(90500,90508)),steps=9600,
          comparison="2 architectures x 2 residual readouts; identical parameter count within backbone; current repeated in all four slots for subtraction; train from scratch; final checkpoint"))
    print(root,flush=True)
    for stage in ("smoke","dev"):
        def run(task):
            v,seed,kind,actor=task
            folder=root/f"hd_{fingerprint}_{stage}_{kind}"
            if manifest()!={k:h for k,h in sources.items() if k!="scripts/run_paper_history_difference.py"}:
                raise RuntimeError("Source change during registered experiment")
            e=run_cell(folder,stage,v,actor,seed,4 if stage=="smoke" else 9600,
                       settings|{"paper_history_difference":kind})
            if (e["config"]["paper_history_difference"]!=kind or e["config"]["paper_actor"]!=actor
                    or e["objective_seconds"]!=100 or e["horizon"]!=200):
                raise ValueError("Cache or experiment configuration mismatch")
            return e
        tasks=[(v,seed,kind,actor) for seed in ((137,) if stage=="smoke" else seeds)
               for v in speeds for kind in (0,1) for actor in actors]
        with ThreadPoolExecutor(max_workers=a.jobs) as pool:
            cells=dict(zip(tasks,pool.map(run,tasks),strict=True))
        if stage=="smoke":
            write(root/"smoke.json",dict(cells=len(cells),means=[e["sum_rate_mbps"] for e in cells.values()]))
            if a.smoke_only:
                break
        else:
            panels={(kind,actor):{(v,s):cells[v,s,kind,actor] for v in speeds for s in seeds}
                    for kind in (0,1) for actor in actors}
            res={}
            for name,left,right in (("ordinary_gap",(0,"transformer"),(0,"track_mlp")),
                                    ("difference_gap",(1,"transformer"),(1,"track_mlp")),
                                    ("transformer_change",(1,"transformer"),(0,"transformer")),
                                    ("mlp_change",(1,"track_mlp"),(0,"track_mlp"))):
                res[name]=compute(panels[left],panels[right])[0]
            write(root/"paired.json",res)
            print({k:d["gain_mbps"] for k,d in res.items()},flush=True)


if __name__=="__main__":
    main()
