"""Evaluate the four remaining frozen training seeds on the original eight AP-sweep scenes."""
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.collect_figure_ap_sweep import APS,FIELDS,OUT,POLICIES,SCENES,SEEDS,evaluate_group,read_json,write_json


def main():
    cache=ROOT/"analysis_outputs/paper_mobile/figure_ap_five_seeds"
    with (OUT/"ap-scenes.csv").open() as stream:
        previous=list(csv.DictReader(stream))
    digests={(int(r["aps"]),int(r["scene"])):r["digest"] for r in previous}
    if len(previous)!=240 or len(digests)!=40:
        raise ValueError("Expected the original complete AP sweep")
    def collect(task):
        seed,name,run,aps=task
        path=cache/f"s{seed}/{name}_{aps}.json"
        if path.exists():
            rows=read_json(path)
        else:
            _,_,rows,status=evaluate_group(name,"learned",run,None,aps,cache/f"scratch/s{seed}",seed)
            if rows is None:
                raise ValueError(f"{task}: {status}")
            write_json(path,rows)
        if ([int(r["scene"]) for r in rows]!=list(SCENES)
                or any((r["policy"],int(r["training_seed"]),int(r["aps"]),r["digest"])!=
                       (name,seed,aps,digests[aps,int(r["scene"])]) for r in rows)):
            raise ValueError("Checkpoint or radio scene differs")
        return rows
    tasks=[]
    for seed in SEEDS[1:]:
        for name,kind,initial,_ in POLICIES:
            if kind=="learned":
                run=initial.parent.with_name(initial.parent.name.replace("_s101",f"_s{seed}"))/initial.name
                if read_json(run/"config.json")["seed"]!=seed:
                    raise ValueError("Wrong frozen seed")
                tasks.extend((seed,name,run,ap) for ap in APS)
    with ThreadPoolExecutor(max_workers=2) as pool:
        added=[r for group in pool.map(collect,tasks) for r in group]
    if len(added)!=480:
        raise ValueError("Incomplete seed replication")
    with (OUT/"ap-additional-seeds.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(added)
    print("480 additional matched validation trajectories",flush=True)


if __name__=="__main__":
    main()
