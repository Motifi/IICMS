"""Compare held-scenario action-score prediction with local observations and arrived AP summaries."""
from argparse import ArgumentParser, Namespace
import csv
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.runtime_env import normalize_thread_environment
normalize_thread_environment()
import numpy as np
import torch
from evaluate_iicms import IICMSMobileDiscreteActionEnv, resolve_fixed_action
from run_mobile_study import read,write
from algorithms.utils.paper_track_features import track_token_features, masked_track_rows


def report_features(core):
    report=core._radio_report
    assert report.ready_at<=core._radio.time+1e-9
    order=core._candidate_ap_order()
    gain=np.take_along_axis(report.gain,order,axis=1)
    snr_db=10*np.log10(np.maximum(gain*core._radio.power/core._radio.noise,1e-20))
    primary=np.bincount(order[:,0],minlength=core.ap_num)
    top=np.bincount(order.flatten(),minlength=core.ap_num)
    caps=core.backhaul_caps[order]/1e8
    served=report.metrics.get("effective_load",np.zeros(core.ap_num))[order]/1e8
    return np.stack((snr_db/20,caps,served/caps,primary[order]/4,top[order]/10),-1).astype(np.float32)


def examples(e,folder,speed,seed,anchor_name):
    env=IICMSMobileDiscreteActionEnv()
    env.configure(Namespace(**(e["config"]|{"seed":seed})))
    obs=env.reset()
    core=env.env
    anchor=resolve_fixed_action(env,anchor_name)[1]
    rng=np.random.default_rng(np.random.SeedSequence([28891,seed-410000]))
    encoding=np.eye(9,dtype=np.float32)
    with np.load(folder/f"v{speed}/s{seed}.npz",allow_pickle=False) as data:
        original=data["obs"]
        scores=data["relative_mbps"]
    extra=[]
    for t in range(200):
        if t%20==19:
            j=t//20
            # In a single coordinate sweep each UE starts at the anchor and keeps it on ties.
            np.testing.assert_array_equal(obs,original[j])
            extra.append(report_features(core))
            actions=np.where(scores[j,:,anchor]<-1e-7,scores[j].argmax(-1),anchor)
        else:
            actions=np.where(rng.random(env.num_agent)<.15,rng.integers(9,size=env.num_agent),anchor)
        obs,_,_,_=env.step(encoding[actions])
    x=torch.from_numpy(original.reshape(-1,4,16))
    track,valid=track_token_features(x)
    return (masked_track_rows(track,valid).flatten(1),torch.from_numpy(np.stack(extra).reshape(len(x),-1)),
            torch.from_numpy(scores.reshape(-1,9)))


def score_probe(datasets,seed,extra):
    def combine(group):
        x,z,y=[torch.cat(v).to("cuda") for v in zip(*group)]
        # Match the input shape, architecture, initialization and training workload.
        return torch.cat([x,z if extra else torch.zeros_like(z)],-1),y
    x,y=combine(datasets[:16])
    check,labels=combine(datasets[16:])
    torch.manual_seed(seed)
    model=torch.nn.Sequential(torch.nn.Linear(x.shape[-1],96),torch.nn.LayerNorm(96),torch.nn.GELU(),
                              torch.nn.Linear(96,64),torch.nn.GELU(),torch.nn.Linear(64,9)).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.0005)
    soft=(y/5).softmax(-1)
    for _ in range(40):
        for idx in torch.randperm(len(x),device="cuda").split(256):
            loss=-(soft[idx]*model(x[idx]).log_softmax(-1)).sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    with torch.no_grad():
        actions=model(check).argmax(-1)
        regret=-labels.gather(1,actions[:,None]).reshape(4,-1)
        fixed=-labels[:,y.mean(0).argmax()].reshape(4,-1)
        return regret.mean(1).tolist(),fixed.mean(1).tolist()


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("labels",type=Path)
    p.add_argument("development_panel",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(1)
    reg=read(a.labels/"registration.json")
    if reg["training_scenarios"]!=list(range(410000,410016)) or reg["diagnostic_scenarios"]!=list(range(410016,410020)):
        raise ValueError("Unexpected teacher panel")
    write(a.out/"registration.json",dict(training=reg["training_scenarios"],check=reg["diagnostic_scenarios"],
          seeds=[137,251],epochs=40,batch=256,lr=.0005,label_temperature_mbps=5,
          metric="teacher-estimated focal action regret in Mbps; no deployed throughput claim",
          new_features=["reported large-scale SNR","configured capacity","reported AP utilization",
                        "current primary-AP UE count","current Top-5 candidate UE count"]))
    rows=[]
    for speed in (0,5,15,30):
        e=read(a.development_panel/f"v{speed}/transformer_s137/evaluation.json")
        assert e["evaluation_phase"]=="validation"
        data=[examples(e,a.labels,speed,s,reg["anchors"][str(speed)]) for s in range(410000,410020)]
        for seed in (137,251):
            for enriched in (False,True):
                regret,fixed=score_probe(data,seed,enriched)
                for i,scene in enumerate(reg["diagnostic_scenarios"]):
                    rows.append(dict(speed=speed,seed=seed,scene=scene,extra=enriched,
                                     regret_mbps=regret[i],constant_regret_mbps=fixed[i]))
                print(speed,seed,enriched,np.mean(regret),flush=True)
    with (a.out/"scenes.csv").open("w",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__=="__main__":
    main()
