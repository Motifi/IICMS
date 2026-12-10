"""Scale network size with exactly two editable UEs; both kernels score 81 x 8 candidates/draws."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
for key in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from envs.env_iicms_mobile import IICMSMobileDiscreteActionEnv
from scripts import benchmark_nc_switch_search as bench

OUT=ROOT/'analysis_outputs/nc_switch/scale'
COUNTS=(15,30,45)
SEEDS=(528101,528102,528103,528104)
STEPS=(4,104)
METHODS=('cuda_unique','sparse_cpu')


def contexts(n,seed,steps):
    env=IICMSMobileDiscreteActionEnv()
    settings=json.loads(bench.plan.CONFIG.read_text())['environment']
    env.configure(argparse.Namespace(**(settings|dict(seed=seed,num_agents=n,num_aps=n,ue_speed=15))))
    obs=env.reset().reshape(n,4,16);core=env.env;nc=np.eye(9)[np.full(n,core.action_names.index('NC'))]
    for t in range(max(steps)+1):
        if t in steps:
            h,g=bench.plan.draw_channels(core._radio_report,core.antennas_per_ap,8,np.random.default_rng([528005,seed,t,n]))
            yield t,(core,obs,h,g)
        obs=env.step_compact(nc)[0].reshape(n,4,16)
    env.close()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--stage',choices=('preflight','idle'),required=True);args=p.parse_args()
    out=OUT/args.stage;out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    previously=bench.OUT/'gpu_tuning.csv'
    with previously.open() as f:prior=min((r for r in csv.DictReader(f) if r['method']=='cuda_unique' and r['status']=='ok'),key=lambda r:float(r['median_ms']))
    cfg={'cuda_unique':(prior['backend'],int(prior['chunk']))}
    reg=dict(stage=args.stage,counts=COUNTS,seeds=SEEDS,steps=STEPS,edits=2,candidates=81,channel_draws=8,configuration=cfg,threads=1,
             scope='End-to-end selector latency with common pregenerated simulated draws, geometry generation, nomination, host/device transfer, exact delivered rate, guarded and unguarded selection, GPU synchronization. Excludes common conditional draw generation and environment stepping.',
             torch=torch.__version__,numpy=np.__version__,device=torch.cuda.get_device_name(),host=platform.processor(),
             warmup='Two unmeasured calls per method per network size on excluded seed 528100 step 4; alternate method order for paired inputs.',
             tuning_digest=hashlib.sha256(previously.read_bytes()).hexdigest(),source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),Path(bench.__file__),Path(bench.plan.__file__),bench.plan.CONFIG)})
    (out/'registration.json').write_text(json.dumps(reg,indent=2))
    rows=[];details=[];stats=[]
    for n in COUNTS:
        for _,ctx in contexts(n,528100,(4,)):
            for method in METHODS:
                for _ in range(2):bench.timed(ctx,method,cfg)
        subset=[]
        for s in SEEDS:
            for t,ctx in contexts(n,s,STEPS):
                order=METHODS if len(subset)%2==0 else METHODS[::-1];times={};rates={};choices={}
                for method in order:
                    times[method],(rates[method],choices[method])=bench.timed(ctx,method,cfg)
                a,b=rates.values();req=ctx[0]._rate_req_mbps
                if a.shape!=(81,8,n):raise AssertionError(a.shape)
                np.testing.assert_allclose(a,b,atol=1e-6,rtol=1e-8)
                np.testing.assert_array_equal(a>=req,b>=req)
                if choices['sparse_cpu']!=choices['cuda_unique']:raise ValueError('Selected candidate differs')
                errors=np.abs(a-b);details.extend(dict(n=n,seed=s,step=t,candidate=j,max_error_mbps=err) for j,err in enumerate(errors.max((1,2))))
                item=dict(n=n,seed=s,step=t,first=order[0],cuda_ms=times['cuda_unique'],sparse_ms=times['sparse_cpu'],paired_ratio=times['cuda_unique']/times['sparse_cpu'],winner=choices['sparse_cpu'][0],guarded=choices['sparse_cpu'][1],max_error_mbps=errors.max());subset.append(item);rows.append(item)
        stat=dict(ues=n,aps=n,paired_inputs=len(subset),per_ue_comparisons=81*8*n*len(subset),max_abs_mbps=max(r['max_error_mbps'] for r in subset))
        for key in ('cuda_ms','sparse_ms','paired_ratio'):
            stat[key+'_p50'],stat[key+'_p95']=np.percentile([r[key] for r in subset],[50,95])
        stats.append(stat);bench.write(out/'timings.csv',rows);bench.write(out/'summary.csv',stats);bench.write(out/'candidate_errors.csv',details);print(stat,flush=True)

if __name__=='__main__':main()
