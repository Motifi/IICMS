"""Paired exact-kernel timing on 81 schedules x 8 common conditional channel draws."""
import csv
import hashlib
import json
import os
import platform
import sys
from pathlib import Path
from time import perf_counter
for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[var]='1'
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from envs.paper_downlink import paper_beams,feasible_rates
from envs.physical_downlink import Schedule,downlink_links
from envs.paper_torch import paper_radio_slots
from scripts import nc_switch_planner as plan
from scripts.nc_switch_equivalence import signature

OUT=ROOT/'analysis_outputs/nc_switch/search_benchmark'
METHODS=('numpy','numpy_unique','torch_cpu','cuda_dense','cuda_unique','sparse_cpu')
SEEDS=(521000,521005,521011,521019,521026,521041,522000,522003,522006,522009,522012,522015)
STEPS=(4,104)


def groups(geo):
    keys={};ids=[];inv=[]
    for i,parts in enumerate(zip(*geo)):
        key=signature(Schedule(*parts))
        if key not in keys:
            keys[key]=len(ids);ids.append(i)
        inv.append(keys[key])
    return np.asarray(ids),np.asarray(inv)


def scalar(geo,h,g,radio):
    data=[]
    for parts in zip(*geo):
        sched=Schedule(*parts)
        row=[]
        for est,act in zip(h,g):
            w=paper_beams(est,sched,radio.power,radio.noise)
            snr=downlink_links(act,w,radio.noise,'power')[2]
            air=radio.bandwidth/1e6*np.log2(1+snr)
            row.append(feasible_rates(air,sched.serving,radio.capacity/1e6,radio.params.paper_xi)[0])
        data.append(row)
    return np.array(data)


@torch.inference_mode()
def cuda_rates(geo,h,g,r,chunk):
    """Rate-only dense complex128 path: share inputs across draws on device; group by padded width."""
    h=torch.as_tensor(h,device='cuda');g=torch.as_tensor(g,device='cuda')
    caps=torch.as_tensor(r.capacity/1e6/r.params.paper_xi,device='cuda')
    mode,serving,protect=geo
    counts=serving.sum(-1);N,U,M=serving.shape;D=len(h);A=h.shape[-1]
    user=torch.arange(U,device='cuda')
    result=torch.empty((N,D,U),dtype=torch.float64,device='cuda')
    for width in np.unique(counts.max(1)):
        indexes=np.flatnonzero(counts.max(1)==width)
        for start in range(0,len(indexes),chunk):
            take=indexes[start:start+chunk]
            s=serving[take]
            cluster=np.zeros((len(take),U,width),int)
            b,u,m=np.nonzero(s)
            cluster[b,u,s.cumsum(-1)[b,u,m]-1]=m
            ids=torch.as_tensor(cluster,device='cuda')
            valid=torch.as_tensor(np.arange(width)<counts[take,:,None],device='cuda')
            # [C,D,beam UE,receive UE,width*A], no link/schedule approximation.
            hh=h.transpose(1,2)[:,ids].permute(1,0,2,4,3,5)
            hh=(hh*valid[:,None,:,None,:,None]).flatten(-2)
            desired=hh[:,:,user,user]
            neighbors=s @ (s|protect[take]).transpose(0,2,1)
            neighbors[:,np.arange(U),np.arange(U)]=False
            neighbors[mode[take]==2]=False
            if np.any(neighbors):
                near=torch.as_tensor(neighbors,device='cuda')
                leaking=hh*near[:,None,:,:,None]
                gram=leaking.transpose(-2,-1)@leaking.conj()
                gram.diagonal(dim1=-2,dim2=-1).add_(r.noise)
                # Positive diagonal regularization; solve all UEs densely. Empty
                # neighbor rows are MRT, including those exact NC branches.
                solved=torch.linalg.solve_ex(gram,desired.unsqueeze(-1)).result.squeeze(-1)
                desired=torch.where(near.any(-1)[:,None,:,None],solved,desired)
            norm=torch.linalg.vector_norm(desired,dim=-1,keepdim=True)
            direction=(desired/torch.where(norm>0,norm,1)).reshape(len(take),D,U,width,A)
            idx=torch.where(valid,ids,M)[:,None,:,:,None].expand(-1,D,-1,-1,A)
            beams=h.new_zeros((len(take),D,U,M+1,A))
            beams.scatter_(3,idx,direction);beams=beams[:,:,:,:M]
            share=torch.as_tensor(r.power/s.sum(1).clip(min=1),device='cuda')
            bp=beams.abs().square().sum(-1)
            scale=torch.where(bp>0,share[:,None,None]/bp,torch.inf).amin(-1)
            beams*=torch.where(torch.isfinite(scale),scale,0).sqrt()[:,:,:,None,None]
            fields=g.permute(0,2,1,3).conj()@beams.permute(0,1,3,4,2)
            received=fields.abs().square().sum(2)
            sig=received.diagonal(dim1=-2,dim2=-1)
            air=(r.bandwidth/1e6)*torch.log2(1+sig/((received.sum(-1)-sig).clamp_min(0)+r.noise))
            served=torch.as_tensor(s,device='cuda')
            offered=air@served.double()
            factor=torch.where(offered>0,caps/offered,1).clamp_max(1.)
            value=air*torch.where(served[:,None,:,:],factor[:,:,None,:],1).amin(-1)
            result[torch.as_tensor(take,device='cuda')]=value
    return result.cpu().numpy()


def public_cuda(geo,h,g,r,chunk):
    out=[]
    for start in range(0,len(geo[0]),chunk):
        small=[np.repeat(x[start:start+chunk],len(h),axis=0) for x in geo]
        n=len(small[0])//len(h)
        y=paper_radio_slots(np.tile(h,(n,1,1,1)),np.tile(g,(n,1,1,1)),*small,np.tile(r.capacity,(n*len(h),1)),
                            r.power,r.noise,r.bandwidth,r.params.paper_xi,'cuda')[5]
        out.append(y.reshape(n,len(h),-1)/1e6)
    return np.concatenate(out)


def evaluate(ctx,method,tune):
    core,obs,h,g=ctx
    req=core._rate_req_mbps;cap=core.backhaul_caps/1e6
    profiles,labels=plan.menu(obs,req,cap,core.action_names)
    pair=plan.choose_pair(obs,req,profiles,labels,core.action_names.index('NC'))
    joint,geo=plan.alternatives(core,pair)
    weak=np.argsort(obs[:,-1,0]*100/req,kind='stable')[:3]
    inverse=None;r=core._radio
    if method.endswith('_unique'):
        ids,inverse=groups(geo)
        geo=tuple(x[ids] for x in geo)
    if method=='sparse_cpu':rates,unique,_=plan.sparse_rates(h,g,geo,pair,r)
    elif method.startswith('numpy'):rates=scalar(geo,h,g,r)
    elif method=='torch_cpu':rates=plan.reference_rates(h,g,geo,r)
    else:
        backend,chunk=tune[method]
        rates=(cuda_rates if backend=='rate_only' else public_cuda)(geo,h,g,r,chunk)
    if inverse is not None:rates=rates[inverse]
    decisions=[plan.choose(rates,req,weak,guarded) for guarded in (False,True)]
    return rates,decisions


def contexts(seed,steps):
    env,obs=plan.make_env(seed)
    core=env.env;nc=np.eye(9)[np.full(30,core.action_names.index('NC'))]
    for t in range(max(steps)+1):
        if t in steps:
            h,g=plan.draw_channels(core._radio_report,core.antennas_per_ap,8,np.random.default_rng([527881,seed,t]))
            yield t,(core,obs,h,g)
        obs=env.step_compact(nc)[0].reshape(30,4,16)
    env.close()


def timed(ctx,method,config):
    if method.startswith('cuda'):torch.cuda.synchronize()
    start=perf_counter()
    result=evaluate(ctx,method,config)
    if method.startswith('cuda'):torch.cuda.synchronize()
    return 1000*(perf_counter()-start),result


def write(path,rows):
    with path.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if not torch.cuda.is_available():raise RuntimeError('CUDA required to reproduce all comparisons')
    torch.backends.cuda.matmul.allow_tf32=False
    reg=dict(seeds=SEEDS,steps=STEPS,draws=8,train_anchor='all NC, 30 UE / 30 AP / 4 antennas, 15 m/s',
        timing='From arrived observation and 8 pre-generated same channel draws to host rates and both selected actions, including UE nomination, all 81 geometries, signatures where used, and host/GPU transfers.',
        warmup='Extra 521047 step 4, excluded from test. GPU tune public full-metrics kernel and independent dense rate-only kernel over candidate chunk sizes; each timed config twice after warmup.',
        methods=METHODS,source={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(plan.__file__),ROOT/'envs/paper_torch.py',ROOT/'envs/paper_downlink.py',ROOT/'scripts/nc_switch_equivalence.py']},
        torch=torch.__version__,numpy=np.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),
        cpu=platform.processor(),cpu_threads=1,logical_cores=os.cpu_count(),initial_free_gpu_bytes=torch.cuda.mem_get_info()[0])
    if os.name=='nt':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            reg['cpu_name']=winreg.QueryValueEx(key,'ProcessorNameString')[0].strip()
    (OUT/'registration.json').write_text(json.dumps(reg,indent=2))
    config={};tuning=[]
    for _,ctx in contexts(521047,(4,)):
        ref=evaluate(ctx,'numpy',{})[0]
        for method in ('cuda_dense','cuda_unique'):
            for backend in ('public','rate_only'):
                for chunk in (8,24,81):
                    trial={method:(backend,chunk)}
                    try:
                        _,(pred,_)=timed(ctx,method,trial)
                        np.testing.assert_allclose(pred,ref,rtol=1e-8,atol=1e-6)
                        costs=[timed(ctx,method,trial)[0] for _ in range(2)]
                        tuning.append(dict(method=method,backend=backend,chunk=chunk,median_ms=np.median(costs),status='ok'))
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        tuning.append(dict(method=method,backend=backend,chunk=chunk,median_ms=None,status='out_of_memory'))
            usable=[r for r in tuning if r['method']==method and r['status']=='ok']
            best=min(usable,key=lambda r:r['median_ms']);config[method]=(best['backend'],best['chunk'])
        for method in METHODS:evaluate(ctx,method,config)
    write(OUT/'gpu_tuning.csv',tuning)
    print('GPU configs:',config,flush=True)
    rows=[];case=0;detail=[]
    for seed in SEEDS:
        for t,ctx in contexts(seed,STEPS):
            outputs={}
            order=METHODS[case%len(METHODS):]+METHODS[:case%len(METHODS)]
            for rank,method in enumerate(order):
                elapsed,(rates,actions)=timed(ctx,method,config)
                outputs[method]=(rates,actions,elapsed,rank)
            ref,dec,_,_=outputs['numpy']
            req=ctx[0]._rate_req_mbps
            for method,(rates,actions,elapsed,rank) in outputs.items():
                np.testing.assert_allclose(rates,ref,rtol=1e-8,atol=1e-6)
                np.testing.assert_array_equal((rates>=req).all(-1),(ref>=req).all(-1))
                assert dec==actions
                errors=abs(rates-ref).max(axis=(1,2))
                detail.extend(dict(seed=seed,step=t,method=method,candidate=i,max_abs_mbps=err) for i,err in enumerate(errors))
                rows.append(dict(seed=seed,step=t,method=method,position=rank,ms=elapsed,
                                 choice=actions[0],guarded_choice=actions[1],max_abs_mbps=errors.max()))
            case+=1
        print(seed,case,flush=True)
    write(OUT/'timings.csv',rows);write(OUT/'candidate_errors.csv',detail)
    results=[]
    for method in METHODS:
        times=np.array([r['ms'] for r in rows if r['method']==method])
        sparse=np.array([r['ms'] for r in rows if r['method']=='sparse_cpu'])
        results.append(dict(method=method,p50_ms=np.median(times),p95_ms=np.percentile(times,95),
                            paired_ratio_to_sparse=np.median(times/sparse),
                            max_error_mbps=max(r['max_abs_mbps'] for r in rows if r['method']==method)))
    write(OUT/'summary.csv',results)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,4.2))
    labels=['NumPy scalar','NumPy + equivalence','Dense Torch CPU','Tuned dense CUDA','Tuned CUDA + equivalence','Sparse CPU']
    for i,r in enumerate(results):
        marker='#126e67' if i==5 else '#38557a'
        ax.plot([r['p50_ms'],r['p95_ms']],[i,i],color=marker,lw=2)
        ax.scatter(r['p50_ms'],i,color=marker,s=34);ax.scatter(r['p95_ms'],i,edgecolors=marker,facecolors='white',s=34)
        ax.text(r['p95_ms']*1.06,i,f"{r['p50_ms']:.1f} / {r['p95_ms']:.1f}",va='center',fontsize=9)
    ax.set_yticks(range(6),labels);ax.invert_yaxis();ax.set_xscale('log');ax.set_xlim(right=max(r['p95_ms'] for r in results)*2.8)
    ax.set_xlabel('Latency (ms, logarithmic scale)');ax.set_title('Two-UE search with 81 candidates and 8 channel draws',loc='left')
    ax.grid(axis='x',alpha=.2);ax.spines[['top','right']].set_visible(False)
    fig.text(.05,.02,'Filled: median   Open: 95th percentile   |   24 paired decisions; geometry, transfers and selection included.',fontsize=8)
    fig.tight_layout(rect=(0,.06,1,1));fig.savefig(OUT/'latency.pdf');fig.savefig(OUT/'latency.png',dpi=175);plt.close(fig)
    print(results,flush=True)
if __name__=='__main__':main()
