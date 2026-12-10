"""Same-speed train, calibration, freeze, then paired development evaluation."""
import argparse
import csv
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor,as_completed
from contextlib import redirect_stdout
from pathlib import Path
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[var]='1'
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from scripts import nc_switch_mappo as m
from scripts.nc_switch_data import menu
REG=ROOT/'configs/nc_switch_same_speed.json'
STUDY=json.loads(REG.read_text())
OUT=ROOT/'analysis_outputs/nc_switch/same_speed'
PRIOR=ROOT/'configs/nc_switch_study.json'
ARCH=STUDY['mappo']['architectures']
SEEDS=STUDY['mappo']['seeds']
SPEEDS=STUDY['speeds_mps']
CASES=range(STUDY['independent_development_scenarios'][0],STUDY['independent_development_scenarios'][1]+1)


def path_for(v,arch,seed):
    base=OUT.parent/'mappo' if v==15 else OUT/f'v{v}'/'models'
    return base/f'{arch}_s{seed}'


def setup(v):
    if v not in SPEEDS:raise ValueError('Unregistered speed')
    m.torch.set_num_threads(1)
    m.PROTOCOL=PRIOR if v==15 else OUT/f'v{v}'/'protocol.json'
    m.STUDY=json.loads(m.PROTOCOL.read_text())
    if m.STUDY['speed_mps']!=v:raise ValueError('Wrong environment speed')
    m.REG=m.STUDY['mappo'];m.HORIZON=m.STUDY['trajectory_steps']
    m.OUTPUT=path_for(v,ARCH[0],SEEDS[0]).parent


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    for v in SPEEDS:
        if v==15:continue
        protocol=OUT/f'v{v}'/'protocol.json'
        protocol.parent.mkdir(exist_ok=True)
        blob=dict(STUDY,speed_mps=v,study_sha256=m.hash_file(REG))
        if protocol.exists() and json.loads(protocol.read_text())!=blob:raise ValueError('Speed protocol drift')
        m.save_json(protocol,blob)


def fit(task):
    v,arch,seed=task
    setup(v);folder=path_for(v,arch,seed)
    if v==15:raise ValueError('15 m/s weights were already frozen')
    folder.parent.mkdir(exist_ok=True)
    with (folder.parent/f'{arch}_s{seed}.log').open('a') as log,redirect_stdout(log):
        if not folder.exists():m.train(arch,seed,folder,48,m.torch.device('cpu'))
        with (folder/'curve.csv').open() as f:rows=list(csv.DictReader(f))
        meta=json.loads((folder/'config.json').read_text())
        if len(rows)!=48 or int(rows[-1]['steps'])!=9600 or meta['protocol_sha256']!=m.hash_file(m.PROTOCOL):
            raise ValueError(f'Incomplete training run {folder}')
        if not (folder/'gate.json').exists():m.calibrate(folder)
    return v,arch,seed


def parallel(fn,tasks,workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(fn,t) for t in tasks]
        for i,f in enumerate(as_completed(futures),1):
            res=f.result()
            print(i,'/',len(tasks),res,flush=True)


def snapshots():
    bank={}
    for v in SPEEDS:
        setup(v)
        for arch in ARCH:
            for seed in SEEDS:
                directory=path_for(v,arch,seed)
                run=json.loads((directory/'config.json').read_text())
                gate=json.loads((directory/'gate.json').read_text())
                if run['protocol_sha256']!=m.hash_file(m.PROTOCOL) or gate['protocol_sha256']!=run['protocol_sha256'] or gate['actor_sha256']!=m.hash_file(directory/'actor.pt'):
                    raise ValueError('Unverified checkpoint/gate')
                with (directory/'curve.csv').open() as f:
                    lines=list(csv.DictReader(f))
                if len(lines)!=48 or int(lines[-1]['steps'])!=9600:raise ValueError('Invalid final checkpoint length')
                bank[f'{v}_{arch}_{seed}']={k:m.hash_file(directory/k) for k in ('actor.pt','critic.pt','config.json','gate.json','curve.csv')}
    return bank


def run_training(workers):
    prepare()
    if (OUT/'frozen_models.json').exists():
        verify_frozen()
        print('All checkpoints and gates already frozen',flush=True)
        return
    tasks=[(v,arch,seed) for arch in ARCH for seed in SEEDS for v in SPEEDS if v!=15]
    parallel(fit,tasks,workers)
    m.save_json(OUT/'frozen_models.json',dict(models=snapshots(),protocol=m.hash_file(REG)))


def policy_ids():
    return [f'{arch}_s{seed}' for arch in ARCH for seed in SEEDS]


def evaluation_signature():
    return dict(models=m.hash_file(OUT/'frozen_models.json'),study=m.hash_file(REG),
        files={src.relative_to(ROOT).as_posix():m.hash_file(src) for src in (
           Path(__file__).resolve(),Path(m.__file__).resolve(),m.CONFIG,
           ROOT/'scripts/nc_switch_data.py',ROOT/'scripts/qos_candidate_radio.py',
           ROOT/'envs/env_iicms_mobile.py',ROOT/'envs/paper_downlink.py',ROOT/'envs/physical_downlink.py',
           ROOT/'utils/paper_observation.py',ROOT/'algorithms/algorithm/r_actor_critic.py',
           ROOT/'algorithms/utils/mlp.py',ROOT/'algorithms/utils/transformer.py',ROOT/'scripts/train_qos_mappo.py')})


def verify_frozen():
    freeze=json.loads((OUT/'frozen_models.json').read_text())
    if freeze!={'models':snapshots(),'protocol':m.hash_file(REG)}:
        raise ValueError('Altered training or calibration after freeze')


def evaluate_one(speed,scene,method,model,freeze):
    raw=OUT/'raw'/f'v{speed}'/method/f's{scene}.npz'
    if raw.exists():
        with np.load(raw) as d:
            if str(d['freeze'])!=freeze:raise ValueError(f'Obsolete sample: {raw}')
        return
    env,obs=m.scene(scene)
    radio=env.env._radio;core=env.env
    cap=core.backhaul_caps/1e6;req=core._rate_req_mbps
    layout=hashlib.sha256(core.aps_xy.tobytes()+core.users_xy.tobytes()+cap.tobytes()+req.tobytes()).hexdigest()
    trace=hashlib.sha256();draw=radio.channel_pair
    def capture(*args):
        h,g=draw(*args);trace.update(h.tobytes());trace.update(g.tobytes());return h,g
    radio.channel_pair=capture
    eye=np.eye(9);values=[];acts=[]
    try:
        for t in range(200):
            if model is not None or method.startswith('strong'):
                profiles,labels=menu(obs,req,cap,core.action_names)
                act=model(obs,req,cap,profiles,labels) if model is not None else profiles[labels.index(method)]
            else:act=np.full(30,core.action_names.index(method))
            obs=env.step_compact(eye[act])[0].reshape(30,4,16)
            metrics=core._last_physical_metrics;rates=metrics['rate']/1e6
            excess=(rates@metrics['served_by_ap']-cap/core.paper_parameters.paper_xi).max()
            if excess>1e-8:raise AssertionError('AP limit exceeded')
            values.append((rates.sum(),(rates-req).min(),excess));acts.append(act)
            trace.update(core.users_xy.tobytes())
    finally:env.close()
    raw.parent.mkdir(parents=True,exist_ok=True)
    tmp=raw.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,values=values,action=np.asarray(acts,dtype=np.uint8),layout=layout,
                        trace=trace.hexdigest(),freeze=freeze,names=core.action_names)
    tmp.replace(raw)


def evaluate_task(task):
    v,method,cases,freeze=task
    setup(v)
    if method in policy_ids():
        arch,seed=method.rsplit('_s',1)
        model=m.Deployed(path_for(v,arch,int(seed)))
    else:model=None
    for s in cases:evaluate_one(v,s,method,model,freeze)
    return v,method,cases[0],cases[-1]


def run_eval(workers):
    verify_frozen()
    registry=OUT/'evaluation_freeze.json';current=evaluation_signature()
    if registry.exists() and json.loads(registry.read_text())!=current:
        raise ValueError('Changed execution sources after opening independent development')
    m.save_json(registry,current);freeze=m.hash_file(registry)
    tasks=[(v,method,list(CASES)[i:i+5],freeze) for i in range(0,len(CASES),5)
           for v in SPEEDS for method in STUDY['baselines']+policy_ids()]
    parallel(evaluate_task,tasks,workers)
    if evaluation_signature()!=current:raise ValueError('Inputs changed during replay')
    summarize(freeze)


def boot_arrays(mlp,tf):
    """Arrays are [speed, paired training seed, paired complete scene]."""
    v=np.asarray(SPEEDS,dtype=float)
    rng=np.random.default_rng(529071)
    i=rng.integers(0,mlp.shape[1],(20000,mlp.shape[1]))
    j=rng.integers(0,mlp.shape[2],(20000,mlp.shape[2]))
    means=lambda a:a[:,i[:,:,None],j[:,None,:]].mean((2,3))
    mm,tt=means(mlp),means(tf)
    mmean=mlp.mean((1,2));point=tf.mean((1,2))-mmean
    b=tt-mm
    rows=[]
    def add(label,name,p,r,num):
        lo,hi=np.percentile(r,[2.5,97.5])
        slo,shi=np.percentile(r,[2.5/num,100-2.5/num])
        rows.append(dict(contrast=label,speed_or_interval=name,estimate=p,ci95_lo=lo,ci95_hi=hi,
                         simultaneous95_lo=slo,simultaneous95_hi=shi))
    for ix,vv in enumerate(v):
        add('TF_minus_MLP_Mbps',str(int(vv)),point[ix],b[ix],4)
        add('relative_to_MLP_pct',str(int(vv)),point[ix]/mmean[ix]*100,b[ix]/mm[ix]*100,4)
    for ix in range(3):
        add('adjacent_delta_difference_Mbps',f'{int(v[ix])}-{int(v[ix+1])}',point[ix+1]-point[ix],b[ix+1]-b[ix],3)
    c=(v-v.mean())/np.sum((v-v.mean())**2)
    add('OLS_delta_slope_Mbps_per_mps','all',c@point,c@b,1)
    return rows


def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def summarize(freeze):
    rec=[];points=[];comparisons=[];layouts={}
    table=np.zeros((2,4,2,20))
    for vi,v in enumerate(SPEEDS):
        bank={}
        paths=STUDY['baselines']+policy_ids()
        for method in paths:bank[method]=[]
        for ix,s in enumerate(CASES):
            case={}
            for method in paths:
                with np.load(OUT/'raw'/f'v{v}'/method/f's{s}.npz') as d:
                    if str(d['freeze'])!=freeze:raise ValueError('Foreign result')
                    vals=d['values'];a=d['action'];names=list(d['names']);sha=str(d['trace']);layout=str(d['layout'])
                    if len(vals)!=200 or a.shape!=(200,30):raise ValueError('Truncated trajectory')
                    if case and next(iter(case.values()))[2]!=sha:raise ValueError('Different radio histories')
                    if layouts.setdefault(s,layout)!=layout:raise ValueError('Different initial topology/contracts')
                    ok=vals[:,1]>=0;case[method]=(a,vals,sha)
                    row=dict(speed=v,scene=s,method=method,sum_mbps=vals[:,0].mean(),full=int(ok.all()),
                             feasible_slots=int(ok.sum()),worst_margin_mbps=vals[:,1].min(),max_ap_excess_mbps=vals[:,2].max(),
                             changes_vs_nc=int((a!=names.index('NC')).sum()))
                    bank[method].append(row)
                    if method in policy_ids():
                        arch,seed=method.rsplit('_s',1);table[ARCH.index(arch),vi,SEEDS.index(int(seed)),ix]=row['sum_mbps']
            for method in policy_ids():
                a,vals,_=case[method]
                for ref in STUDY['baselines']+[f"{'transformer' if method.startswith('track') else 'track_mlp'}_s{method.rsplit('_s',1)[1]}"]:
                    other,ov,_=case[ref]
                    same=a==other;same_joint=same.all(1)
                    if same_joint.any():
                        np.testing.assert_allclose(vals[same_joint,0],ov[same_joint,0],atol=1e-9,rtol=1e-12)
                    comparisons.append(dict(speed=v,scene=s,method=method,reference=ref,identical_ue_actions=int(same.sum()),
                                       identical_joint_steps=int(same_joint.sum()),trajectory_actions_identical=int(same.all()),
                                       both_full=int((vals[:,1]>=0).all() and (ov[:,1]>=0).all()),
                                       lost_steps=int(((vals[:,1]<0)&(ov[:,1]>=0)).sum()),
                                       rescued_steps=int(((vals[:,1]>=0)&(ov[:,1]<0)).sum())))
        for method,rows in bank.items():
            rec.extend(rows)
            k=''
            if method in policy_ids():
                arch,seed=method.rsplit('_s',1);k=json.loads((path_for(v,arch,int(seed))/'gate.json').read_text())['nominees']
            points.append(dict(speed=v,method=method,k=k,sum_mbps=np.mean([r['sum_mbps'] for r in rows]),
                               passing_trajectories=sum(r['full'] for r in rows),passing_slots=sum(r['feasible_slots'] for r in rows),
                               changed_ue_actions=sum(r['changes_vs_nc'] for r in rows)))
    write_csv(OUT/'scenarios.csv',rec);write_csv(OUT/'points.csv',points);write_csv(OUT/'raw_action_comparisons.csv',comparisons)
    contrast=boot_arrays(*table);write_csv(OUT/'paired_contrasts.csv',contrast)
    static=[]
    rng=np.random.default_rng(529071)
    samples=rng.integers(0,len(SEEDS),(20000,len(SEEDS)))
    scenes=rng.integers(0,len(CASES),(20000,len(CASES)))
    for method in STUDY['baselines']:
        baseline=np.array([r['sum_mbps'] for r in rec if r['speed']==0 and r['method']==method])
        for i,arch in enumerate(ARCH):
            paired=table[i,0]-baseline
            replicates=paired[samples[:,:,None],scenes[:,None,:]].mean((1,2))
            lo,hi=np.percentile(replicates,[2.5,97.5])
            static.append(dict(backbone=arch,baseline=method,difference_mbps=paired.mean(),ci95_lo=lo,ci95_hi=hi))
    write_csv(OUT/'paired_static.csv',static)
    render(points,contrast)
    print('Verified',len(rec),'trajectories and',len(layouts),'paired topologies',flush=True)


def render(points,contrast):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,1,figsize=(8.2,8),sharex=True,gridspec_kw={'height_ratios':[1.2,.85,.8]})
    plot=STUDY['baselines']+ARCH
    colors=['#545f70','#145c87','#8c690d','#19836d','#743eb2','#bd375d']
    for j,(name,color) in enumerate(zip(plot,colors)):
        chosen=[r for r in points if r['method']==name or r['method'].startswith(name+'_s')]
        sr=[np.mean([r['sum_mbps'] for r in chosen if r['speed']==v]) for v in SPEEDS]
        pct=[5*np.mean([r['passing_trajectories'] for r in chosen if r['speed']==v]) for v in SPEEDS]
        label={'strong1_CB_L2':'Strong 1, CB-L2','strong3_CB_L2':'Strong 3, CB-L2','track_mlp':'MAPPO-MLP','transformer':'MAPPO-Transformer'}.get(name,name.replace('_','-'))
        for a,metric in zip(axes[:2],[sr,pct]):
            a.plot(SPEEDS,metric,label=label,color=color,marker=('o','s','v','^','D','P')[j],ms=5,mfc='white',ls=('-','--','-.',':','--','-')[j],lw=1.6)
    ds=[r for r in contrast if r['contrast']=='TF_minus_MLP_Mbps']
    y=np.asarray([r['estimate'] for r in ds])
    axes[2].errorbar(SPEEDS,y,yerr=[np.maximum(0,y-[r['ci95_lo'] for r in ds]),np.maximum(0,np.asarray([r['ci95_hi'] for r in ds])-y)],color='#853851',marker='o',capsize=4)
    axes[2].axhline(0,ls='--',color='gray',lw=.8)
    for a in axes:a.grid(axis='y',alpha=.2);a.spines[['right','top']].set_visible(False)
    axes[0].set_ylabel('Delivered sum rate (Mbps)');axes[1].set_ylabel('All 200 slots feasible (%)')
    axes[2].set_ylabel('Transformer − MLP (Mbps)');axes[2].set_xlabel('UE speed (m/s)');axes[2].set_xticks(SPEEDS)
    fig.suptitle('NC-anchored MAPPO trained and calibrated at each speed',fontsize=14,y=.98)
    h,l=axes[0].get_legend_handles_labels();fig.legend(h,l,loc='upper center',bbox_to_anchor=(.5,.94),ncol=3,frameon=False)
    fig.subplots_adjust(top=.84,bottom=.13,left=.15,right=.96,hspace=.23)
    fig.text(.15,.035,'20 paired development scenes × 100 s. Two training seeds per backbone.\nIntervals resample training seeds and complete scenes; all throughput averages include infeasible trajectories.',fontsize=8)
    fig.savefig(OUT/'same_speed.pdf');fig.savefig(OUT/'same_speed.png',dpi=180);plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=['train','evaluate','report'])
    parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args()
    if args.command=='train':run_training(args.workers)
    elif args.command=='evaluate':run_eval(args.workers)
    else:
        verify_frozen()
        if json.loads((OUT/'evaluation_freeze.json').read_text())!=evaluation_signature():raise ValueError('Changed deployment')
        summarize(m.hash_file(OUT/'evaluation_freeze.json'))
