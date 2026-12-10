"""Frozen supervised repair and greedy sweep on the 513000--513019 development panel."""
import argparse
import ast
import inspect
import io
import re
import csv
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[var]='1'
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from scripts import eval_qos_candidates as evaluator
from argparse import Namespace

OUT=evaluator.OUT/'transfer_sweeps'
METHODS=('NC','CB_L5','greedy','greedy_pair','current_mlp','history_transformer')
LABELS=('NC','CB-L5','Greedy, one UE','Greedy, up to two UEs','Current-frame MLP','Four-frame Transformer')
APS=(10,20,30,40,50)
SPEEDS=(0,5,15,30)
SEEDS=range(513000,513020)


def cached(a,v,name,seed,*,independent=False):
    if v==15 and not independent:
        original=evaluator.DEST/'dev'/f'ap{a}'/name/f's{seed}.npz'
        if original.exists():
            return original
    return OUT/'trajectories'/f'v{v}_ap{a}'/name/f's{seed}.npz'


def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def protocol():
    return dict(seeds=list(SEEDS),speed_mps=list(SPEEDS),ap_count=list(APS),
                frozen_evaluator_revision={m:evaluator.replay_identity(m,30,SEEDS.start,0,None)[1] for m in METHODS})


def replay_digest():
    definitions=[ast.dump(ast.parse(inspect.getsource(f))) for f in (settings,replay)]
    return hashlib.sha256(json.dumps(definitions).encode()).hexdigest()


def identity(a,v,seed,name,revision,execution):
    return json.dumps([a,v,seed,seed-SEEDS.start,name,revision,execution],separators=(',',':'))


def validate_manifest(previous,current,execution):
    if previous is None:
        return
    if any(previous.get(k)!=value for k,value in current.items()):
        raise ValueError('Frozen scenarios, evaluator, protocol or predictor changed; use a separate output archive.')
    if previous.get('replay_sha256')!=execution:
        # Upgrade the audited pre-versioned archive without altering its 960 raw files.
        legacy='216d97f57345af3a72e35d823492ce3db72c2d01fa49d8f3b5926f5c7716d5c5'
        if 'replay_sha256' in previous or previous.get('source_sha256')!=legacy:
            raise ValueError('Unrecognized transfer replay implementation; refusing mixed-version results.')
    for relative,expected in previous['raw_sha256'].items():
        raw=ROOT/Path(relative.replace(chr(92),'/'))
        if raw.exists() and file_digest(raw)!=expected:
            raise ValueError(f'Frozen trajectory hash changed: {raw}')


def settings(a,v,seed):
    env=evaluator.IICMSMobileDiscreteActionEnv()
    config=json.loads(evaluator.CONFIG.read_text())['environment']
    env.configure(Namespace(**(config|dict(ue_speed=v,num_aps=a,seed=seed))))
    obs=env.reset().reshape(30,4,16)
    return env,obs


def replay(task):
    a,v,seed,name,revision,execution,raw_path,check_cached=task
    path=Path(raw_path)
    if path.exists() and not check_cached:
        return
    env,obs=settings(a,v,seed)
    c=env.env
    cap=c.backhaul_caps/1e6; req=c._rate_req_mbps; names=c.action_names
    anchor=names.index('CB_L5'); eye=np.eye(9)
    pair_ids=np.array([[names.index(x),names.index(y)] for x,y in evaluator.PAIR_ACTIONS])
    alg=None if name in ('NC','CB_L5') else evaluator.policy(name,revision)
    trace=hashlib.sha256(c.aps_xy.tobytes()+cap.tobytes()+req.tobytes())
    initial=hashlib.sha256(trace.digest()+c.users_xy.tobytes()).hexdigest()
    data=[];actions=[]
    for t in range(200):
        act=np.full(30,anchor if alg else names.index(name),dtype=int)
        if alg is not None:
            idx=(t//10+t%10-4)%60
            ue,pair,_=evaluator.intervention_targets(obs,req,seed-SEEDS.start,idx)
            if name.startswith('greedy'):
                choice=alg.decide(evaluator.features(obs[:,-1],req,cap,ue,pair))[0]
            else:
                choice=alg.decide(obs,req,cap,ue)[0]
            if choice<9:
                act[ue]=choice
            else:
                act[pair]=pair_ids[choice-9]
        obs=env.step_compact(eye[act])[0].reshape(30,4,16)
        m=c._last_physical_metrics;r=m['rate']/1e6
        excess=(r@m['served_by_ap']-cap/c.paper_parameters.paper_xi).max()
        assert excess<=1e-8
        data.append((r.sum(),(r-req).min(),np.nan,np.count_nonzero(act!=anchor) if alg else 0,excess))
        actions.append(act)
        trace.update(c.users_xy.tobytes());trace.update(c._radio.state.tobytes())
    env.close()
    if check_cached:
        with np.load(path) as ref:
            np.testing.assert_array_equal(ref['action'],actions)
            np.testing.assert_allclose(ref['metrics'][:,[0,1,4]],np.array(data)[:,[0,1,4]],rtol=1e-12,atol=1e-9)
            assert str(ref['trace'])==trace.hexdigest()
        return
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,metrics=data,action=actions,trace=trace.hexdigest(),initial=initial,identity=identity(a,v,seed,name,revision,execution))
    tmp.replace(path)


def write(path,rows):
    with path.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def render(points,key,values,title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42})
    colors=['#6b6b6b','#24364a','#14786c','#b26800','#6648a1','#b33453']
    markers=['o','s','v','^','D','P']; styles=['--','-',':','-.','--','-']
    fig,ax=plt.subplots(2,2,figsize=(10.5,6.3),sharex=True,gridspec_kw={'width_ratios':[1.45,1]})
    for i,name in enumerate(METHODS):
        rows=[r for r in points if r['method']==name and r['axis']==key]
        x=[r[key] for r in rows]
        style=dict(color=colors[i],marker=markers[i],linestyle=styles[i],ms=5,mfc='white',lw=1.6,label=LABELS[i])
        for j,(raw,delta) in enumerate([('sum_mbps','diff_mbps'),('slot_pass_pct','diff_slot_pp')]):
            ax[j,0].plot(x,[r[raw] for r in rows],**style)
            if i>=2:
                ax[j,1].plot(x,[r[delta] for r in rows],**style)
    for side in range(2):
        for j in range(2):
            a=ax[j,side];a.grid(axis='y',alpha=.19);a.spines[['top','right']].set_visible(False)
            a.axvline(30 if key=='aps' else 15,ls=':',lw=1,color='#808080',alpha=.8)
            a.set_xticks(values);a.yaxis.set_major_locator(MaxNLocator(5))
            if side==1:a.axhline(0,color='#515151',lw=.7)
        ax[1,side].set_xlabel('Number of APs' if key=='aps' else 'UE speed (m/s)')
    ax[0,0].set_ylabel('Delivered sum rate (Mbps)')
    ax[1,0].set_ylabel('All-UE feasible slots (%)')
    ax[0,1].set_ylabel('Difference (Mbps)')
    ax[1,1].set_ylabel('Difference (percentage points)')
    ax[0,0].set_title('All six policies',loc='left',fontsize=11)
    ax[0,1].set_title('Repair policies minus fixed CB-L5',loc='left',fontsize=11)
    fig.suptitle(title,x=.075,y=.99,ha='left',fontsize=15,fontweight='semibold')
    handles,labels=ax[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.50,.948),fontsize=9)
    fig.subplots_adjust(top=.78,hspace=.2,wspace=.30,left=.085,right=.98,bottom=.145)
    fig.text(.085,.035,'20 paired development scenes × 200 slots (100 s). Dotted vertical line: training setting (30 APs, 15 m/s).\nMLP and Transformer are frozen supervised repair policies. Curves include all trajectories.',fontsize=8,color='#404040')
    for ext in ('png','pdf'):
        dest=OUT/f'transfer_{key}.{ext}'
        buf=io.BytesIO()
        fig.savefig(buf,format=ext,dpi=180)
        payload=buf.getvalue()
        if dest.exists():
            old=dest.read_bytes()
            # Matplotlib embeds generation time in PDFs. Preserve the exact archived file
            # when every other byte of the independently rebuilt figure is unchanged.
            strip_date=lambda blob:re.sub(rb'/CreationDate\s*\([^)]*\)',b'',blob) if ext=='pdf' else blob
            if strip_date(old)==strip_date(payload):
                continue
        dest.write_bytes(payload)
    plt.close(fig)


def main():
    global OUT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--check-cache',action='store_true',help='Replay seed 513000 at every AP count and method against the inherited cache')
    parser.add_argument('--output',type=Path,
                        help='Independent directory under the project; use only trajectories stored in this directory')
    args=parser.parse_args()
    independent=args.output is not None
    if independent:
        output=(ROOT/args.output).resolve()
        if not output.is_relative_to(ROOT) or output==ROOT or output==OUT.resolve():
            parser.error('--output requires a separate directory inside this project')
        OUT=output
    OUT.mkdir(parents=True,exist_ok=True)
    cells=list(dict.fromkeys([(a,15) for a in APS]+[(30,v) for v in SPEEDS]))
    current=protocol()
    execution=replay_digest()
    manifest_path=OUT/'manifest.json'
    previous=json.loads(manifest_path.read_text(encoding='utf8')) if manifest_path.exists() else None
    validate_manifest(previous,current,execution)
    registered={k.replace(chr(92),'/') for k in previous['raw_sha256']} if previous else set()
    tasks=[]
    checks=set()
    for a,v in cells:
        for seed in SEEDS:
            for name in METHODS:
                revision=current['frozen_evaluator_revision'][name]
                path=cached(a,v,name,seed,independent=independent)
                task=(a,v,seed,name,revision,execution,str(path))
                if not path.exists():
                    tasks.append((*task,False))
                elif path.relative_to(ROOT).as_posix() not in registered:
                    with np.load(path) as data:
                        if 'identity' in data:
                            expected=identity(a,v,seed,name,revision,execution)
                            inherited=evaluator.replay_identity(name,a,seed,seed-SEEDS.start,None)[0] if v==15 and not independent else None
                            if str(data['identity']) not in (expected,inherited):
                                raise ValueError(f'Cached trajectory has obsolete provenance: {path}')
                        else:
                            # Every unversioned trajectory outside a verified manifest requires replay.
                            checks.add((*task,True))
                if args.check_cache and v==15 and seed==SEEDS.start:
                    checks.add((*task,True))
    print(f'{len(tasks)} missing trajectories of {len(cells)*len(SEEDS)*len(METHODS)}',flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,done in enumerate(as_completed([pool.submit(replay,t) for t in tasks]),1):
            done.result()
            if i%30==0:print(i,'/',len(tasks),flush=True)
        # Run only after all missing trajectories have been generated.
        for done in as_completed([pool.submit(replay,t) for t in sorted(checks)]):
            done.result()
    print(f'Exactly replayed {len(checks)} complete cached trajectories',flush=True)
    if protocol()!=current:
        raise ValueError('Frozen inputs changed during evaluation; refusing to publish mixed results.')
    rows=[];initial_by_seed={}
    for a,v in cells:
        for s in SEEDS:
            traces=set()
            for m in METHODS:
                path=cached(a,v,m,s,independent=independent)
                with np.load(path) as d:
                    t=d['metrics']; traces.add(str(d['trace']))
                    if 'initial' in d and a==30:
                        assert initial_by_seed.setdefault(s,str(d['initial']))==str(d['initial'])
                    assert len(t)==200 and t[:,4].max()<=1e-8
                    ok=t[:,1]>=0
                    rows.append(dict(aps=a,speed=v,scenario=s,method=m,sum_mbps=t[:,0].mean(),feasible_slots=int(ok.sum()),
                                     full_trajectory=int(ok.all()),trace=str(d['trace']),raw_path=str(path.relative_to(ROOT))))
            assert len(traces)==1
    for s in SEEDS:
        env,_=settings(30,15,s);c=env.env
        sig=hashlib.sha256(c.aps_xy.tobytes()+(c.backhaul_caps/1e6).tobytes()+c._rate_req_mbps.tobytes())
        assert hashlib.sha256(sig.digest()+c.users_xy.tobytes()).hexdigest()==initial_by_seed[s]
        env.close()
    write(OUT/'trajectories.csv',rows)
    points=[]
    for axis,values in [('aps',APS),('speed',SPEEDS)]:
        for x in values:
            a,v=(x,15) if axis=='aps' else (30,x)
            here=[r for r in rows if (r['aps'],r['speed'])==(a,v)]
            base=[r for r in here if r['method']=='CB_L5']
            for method in METHODS:
                rr=[r for r in here if r['method']==method]
                assert [r['scenario'] for r in rr]==list(SEEDS)
                mean=lambda key:np.mean([r[key] for r in rr])
                points.append(dict(axis=axis,aps=a,speed=v,method=method,scenes=20,
                                   sum_mbps=mean('sum_mbps'),slot_pass_pct=mean('feasible_slots')/2,
                                   full_trajectories=sum(r['full_trajectory'] for r in rr),
                                   diff_mbps=np.mean([r['sum_mbps']-b['sum_mbps'] for r,b in zip(rr,base)]),
                                   diff_slot_pp=np.mean([r['feasible_slots']-b['feasible_slots'] for r,b in zip(rr,base)])/2))
    write(OUT/'points.csv',points)
    render(points,'aps',APS,'Frozen repair policies across AP counts at 15 m/s')
    render(points,'speed',SPEEDS,'Frozen repair policies across UE speeds with 30 APs')
    manifest=dict(scope='Frozen supervised candidate repair and report-based greedy methods on development panel 513000–513019; no training.',
                  training_setting='30 AP, 15 m/s',seeds=list(SEEDS),speed_mps=SPEEDS,ap_count=APS,
                  measurement='200 continuous half-second slots per scene, actual post-backhaul sum rate; all-UE QoS and per-AP capacity required for a passing slot; all 200 passing slots required for a passing trajectory.',
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  frozen_evaluator_revision=current['frozen_evaluator_revision'],replay_sha256=execution,
                  raw_sha256={r['raw_path']:hashlib.sha256((ROOT/r['raw_path']).read_bytes()).hexdigest() for r in rows})
    manifest['independent_output']=independent
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    print('Verified',len(rows),'trajectories and',len(points),'points',flush=True)
if __name__=='__main__':
    main()

