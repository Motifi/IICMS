"""Cross both frozen training-seed cohorts with both previously opened development scene panels."""
import csv
import hashlib
import io
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.runtime_env import normalize_thread_environment
normalize_thread_environment()
import numpy as np
import torch
from run_mobile_study import read, write
from scripts.replay_sequential_credit import archived_actor
from scripts.report_paper_pairs import compute
from scripts.report_sequential_backbone import BASE
from scripts.train_sequential_credit import PANEL, configure, evaluate, shared_network, teacher_center


def archived_rows(name):
    with (BASE/name/"scenes.csv").open() as stream:
        rows=[r for r in csv.DictReader(stream) if r["sequential"]=="1"]
    data={(int(r["speed"]),int(r["train_seed"]),r["actor"],int(r["scenario"])):r for r in rows}
    if len(rows)!=128 or len(data)!=128:
        raise ValueError("Incomplete published source panel")
    return data


def main():
    torch.set_num_threads(1)
    out=BASE/"crossed-seed-scenes"
    out.mkdir(exist_ok=True)
    seeds=(137,251,353,467)
    groups=[list(range(start,start+8)) for start in (90500,90600)]
    scenes=sum(groups,[])
    archive=BASE/"sequential-credit/policies.zip"
    calibration=ROOT/"analysis_outputs/paper_mobile/history_ablation_build/src/analysis_outputs/paper_mobile/matched_cal_20b895fc47"
    teacher=ROOT/"analysis_outputs/paper_mobile/causal_teacher_training_v1"
    diagonal=archived_rows("sequential-decoder") | archived_rows("sequential-decoder-calibration")
    write(out/"registration.json",dict(seeds=seeds,validation=scenes,speeds=[0,5,15,30],
          fitted_teacher_scenes=list(range(410000,410016)),model="initial sequential decoder, final 9600-step policies",
          initial_archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
          endpoint="matched actor difference, paired two-way resampling; both scene panels and training cohorts previously used separately"))
    rows=[]
    panels={}
    reproduced=0
    max_error=0.
    with zipfile.ZipFile(archive) as z:
        for v in (30,0,15,5):
            with np.load(io.BytesIO(z.read(f"ridge/{v}.npz"))) as weights:
                w,b=weights["weights"],weights["bias"]
            for seed in seeds:
                for actor in ("transformer","track_mlp"):
                    if seed in seeds[:2]:
                        e=read(PANEL/f"v{v}/{actor}_s{seed}/evaluation.json")
                        _,net,center,_=archived_actor(z,v,seed,actor,initial=True)
                    else:
                        folder,=calibration.glob(f"mc_*_{actor}_0")
                        e=read(folder/f"v{v}/{actor}_s{seed}/evaluation.json")
                        env,_=configure(e,seed)
                        net=shared_network(env,e)
                        center=teacher_center(net,teacher,v)
                    if e["config"]["num_env_steps"]!=9600 or e["evaluation_phase"]!="validation":
                        raise ValueError("Expected frozen development policies")
                    targets=[dict(scenario_seed=s,initial_state_digest=diagonal[v,137 if s<90600 else 353,actor,s]["digest"]) for s in scenes]
                    raw=evaluate(e|{"scenarios":targets},v,seed,actor,net,center,w,b,np.zeros((20,9)))
                    for r in raw:
                        key=(v,seed,actor,r["scenario"])
                        if key in diagonal:
                            ref=diagonal[key]
                            error=abs(r["rate_mbps"]-float(ref["rate_mbps"]))
                            if error>1e-7 or int(ref["nonanchor_decisions"])!=r["nonanchor_decisions"]:
                                raise ValueError(f"Previously published trajectory differs: {key}")
                            max_error=max(max_error,error)
                            reproduced+=1
                    rows.extend(raw)
                    for block,section in (("all",scenes),("905",groups[0]),("906",groups[1])):
                        ss=[t|{"sum_rate_mbps":r["rate_mbps"]} for t,r in zip(targets,raw,strict=True) if t["scenario_seed"] in section]
                        panels.setdefault((block,actor),{})[v,seed]=e|dict(evaluation_seeds=section,scenarios=ss,sum_rate_mbps=np.mean([s["sum_rate_mbps"] for s in ss]))
            print(v,flush=True)
    if len(rows)!=512 or reproduced!=256:
        raise ValueError("Incomplete cross-over")
    with (out/"scenes.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summaries={}
    for block in ("all","905","906"):
        for label,subset in (("all",seeds),("137-251",seeds[:2]),("353-467",seeds[2:])):
            pair=[{k:e for k,e in panels[block,a].items() if k[1] in subset} for a in ("transformer","track_mlp")]
            summaries[block+"_"+label]=compute(*pair)[0]
    write(out/"summary.json",dict(diagonal_count=reproduced,max_replay_error_mbps=max_error,contrasts=summaries))
    print(summaries["all_all"]["gain_mbps"],flush=True)


if __name__=="__main__":
    main()
