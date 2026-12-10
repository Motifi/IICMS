"""Archive the from-scratch Actor experiment and replay its development history intervention."""
import argparse
from collections import Counter
import csv
import io
import json
from pathlib import Path
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.runtime_env import normalize_thread_environment
normalize_thread_environment()
import numpy as np
import torch
from algorithms.algorithm.r_actor_critic import R_Actor
from scripts.probe_paper_actor_history import shared_network,trajectory
from scripts.train_paper_interference_feedback import configure
from run_mobile_study import read


def pack(run,archive):
    registration=read(run/"registration.json")
    if not (run/"paired.json").is_file():
        raise ValueError("The registered 32-cell comparison is incomplete")
    with zipfile.ZipFile(archive,"w",compression=zipfile.ZIP_DEFLATED) as z:
        z.write(run/"registration.json","registration.json")
        for flag in (0,1):
            folder,=run.glob(f"hd_*_dev_{flag}")
            for v in registration["speeds"]:
                for seed in registration["seeds"]:
                    for actor in registration["actors"]:
                        tag=f"{flag}/v{v}/{actor}_s{seed}"
                        e=read(folder/f"v{v}/{actor}_s{seed}/evaluation.json")
                        c=e["config"]
                        if (e["evaluation_phase"]!="validation" or e["evaluation_seeds"]!=list(range(90500,90508))
                                or (c["paper_history_difference"],c["paper_actor"],c["seed"],c["ue_speed"])!=(flag,actor,seed,v)
                                or c["num_env_steps"]!=9600 or e["horizon"]!=200):
                            raise ValueError(tag)
                        env,_=configure(e,seed)
                        net=shared_network(env,e)
                        buf=io.BytesIO()
                        torch.save(net.state_dict(),buf)
                        z.writestr(f"{tag}/actor.pt",buf.getvalue())
                        z.writestr(f"{tag}/evaluation.json",json.dumps(dict(config=c,scenarios=e["scenarios"])))
                        z.write(Path(e["run_dir"])/"logs/curve.csv",f"{tag}/curve.csv")


def replay(archive,out):
    rows=[]
    curves=[]
    with zipfile.ZipFile(archive) as z:
        for path in sorted(n for n in z.namelist() if n.endswith("/evaluation.json")):
            tag=path.rsplit("/",1)[0]
            e=json.loads(z.read(path))
            c=e["config"]
            env,_=configure(e,c["seed"])
            actor=R_Actor(argparse.Namespace(**c),env.observation_space[0],env.action_space[0])
            net=torch.nn.Sequential(actor.base,actor.act.action_out.linear).eval()
            net.load_state_dict(torch.load(io.BytesIO(z.read(f"{tag}/actor.pt")),weights_only=True,map_location="cpu"))
            meta=dict(difference=c["paper_history_difference"],actor=c["paper_actor"],speed=c["ue_speed"],seed=c["seed"])
            for row in csv.DictReader(io.StringIO(z.read(f"{tag}/curve.csv").decode())):
                curves.append(meta|{k:row[k] for k in ("environment_steps","sum_rate_mbps","rollout_seconds","update_seconds")})
            for s in e["scenarios"]:
                confidence=Counter()
                rate,changed,distance,_=trajectory(net,e,s,confidence=confidence)
                count=confidence["decisions"]
                if count!=6000:
                    raise ValueError("Incomplete action probability measurements")
                repeated=trajectory(net,e,s,True)[0] if changed else rate
                rows.append(meta|dict(scene=s["scenario_seed"],full_mbps=rate,repeated_mbps=repeated,
                                      changed_on_nominal_states=changed,mean_probability_distance=distance,
                                      mean_win_probability=confidence["max_probability_sum"]/count,
                                      mean_win_margin=confidence["probability_margin_sum"]/count,
                                      mean_entropy_nats=confidence["entropy_sum"]/count,
                                      replay_error_mbps=abs(rate-s["sum_rate_mbps"])))
            print(tag,flush=True)
    if len(rows)!=256 or len(curves)!=32*24:
        raise ValueError("Incomplete study replay")
    for name,data in (("history-replay.csv",rows),("training-curves.csv",curves)):
        with (out/name).open("w",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)
    print(len(rows),"replayed; largest absolute error Mbps",max(r["replay_error_mbps"] for r in rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("--pack-from",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(1)
    if a.pack_from:
        pack(a.pack_from,a.archive)
    replay(a.archive,a.out)
