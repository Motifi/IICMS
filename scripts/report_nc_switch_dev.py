"""Paired, trajectory-level analysis of the 523 development confirmation; no policy selection on 523."""
from argparse import ArgumentParser
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'analysis_outputs/nc_switch/closed_loop'
OUT=ROOT/'analysis_outputs/nc_switch/dev_report'
TRAIN=(137,251)
SCENES=tuple(range(523000,523040))
VAL=tuple(range(522000,522016))
MENU=('NC',*[f'strong{k}_CB_L{n}' for n in (2,5) for k in (1,3,6,12)],
      'weak1_CB_L2','weak1_JT_L2','strong1_JT_L2')
UNIVERSAL=('NC',*[f'{m}_L{n}' for m in ('CB','JT') for n in (2,3,4,5)])
RESAMPLES=10000


def save_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_case(split,name,s):
    path=RUN/split/name/f's{s}.npz'
    with np.load(path) as d:
        arr=d['metrics']
        if arr.shape!=(200,8) or d['action'].shape!=(200,30) or not np.isfinite(arr).all():
            raise ValueError(f'Incomplete trajectory {path}')
        feasible=(arr[:,2]>=0)&(arr[:,3]<=1e-8)
        identity=json.loads(str(d['identity']))
        if identity[:3]!=[split,s,name] or len(identity)!=4:
            raise ValueError(f'Mismatched result identity {path}')
        return (float(arr[:,0].mean()),bool(feasible.all()),int(feasible.sum())),str(d['trace']),identity[3]


def matrix(split,methods,scenes):
    cells={}
    shared={}
    revisions={}
    for name in methods:
        records=[]
        for sid in scenes:
            row,digest,rev=read_case(split,name,sid)
            if rev!=revisions.setdefault(name,rev) or len(digest)!=64:
                raise ValueError(f'Mismatched policy artifacts or empty trace {name}/{sid}')
            if digest!=shared.setdefault(sid,digest):
                raise ValueError(f'Unpaired exogenous trace {sid}/{name}')
            records.append(row)
        cells[name]=np.asarray(records)
    return cells,shared,revisions


def preregister():
    """Apply the validation selection rule before inspecting the new development panel."""
    methods=[*UNIVERSAL,*MENU[1:],'greedy']
    val,_,revs=matrix('val',methods,VAL)
    nc=val['NC']
    entries=[]
    for priority,name in enumerate(methods):
        a=val[name]
        common=(a[:,1]*nc[:,1]).astype(bool)
        lost=int(((nc[:,1]==1)&(a[:,1]==0)).sum())
        entries.append(dict(method=name,lost=lost,full=int(a[:,1].sum()),common=int(common.sum()),
             common_delta=float((a[:,0]-nc[:,0])[common].mean()) if common.any() else None,order=priority))
    def best(group):
        eligible=[r for r in group if r['lost']==0]
        if not eligible:
            return None
        return max(eligible,key=lambda r:(r['full'],r['common_delta'] if r['common_delta'] is not None else -np.inf,-r['order']))['method']
    selection=dict(validation_scenes=VAL,training_seeds=TRAIN,development_scenes=SCENES,
        strongest_nonlearning=best(entries),strongest_template_including_nc=best([r for r in entries if r['method'] in MENU]),
        strongest_non_nc_template=best([r for r in entries if r['method'] in MENU[1:]]),
        strongest_universal=best(entries[:len(UNIVERSAL)]),greedy='greedy',validation_table=entries,control_revisions=revs,
        rule='zero lost NC-passing validation trajectories, most full trajectories, highest paired Mbps on common full trajectories, then registration order',
        resamples=RESAMPLES,rng=593071)
    OUT.mkdir(parents=True,exist_ok=True)
    file=OUT/'validation_reference.json'
    encoded=json.dumps(selection,indent=2,allow_nan=False)
    if file.exists() and json.loads(file.read_text())!=json.loads(encoded):
        raise ValueError('Prior validation selection differs')
    file.write_text(encoded)
    return selection


def bootstrap(arr,mask,draw):
    """A crossed draw of two whole training seeds and 40 whole scenarios; common indices for paired arms."""
    si,ji=draw
    denom=mask[si[:,:,None],ji[:,None,:]].sum((1,2))
    num=(arr*mask)[si[:,:,None],ji[:,None,:]].sum((1,2))
    usable=denom>0
    if not mask.any():
        return None,None,None,0
    lo,hi=np.quantile(num[usable]/denom[usable],[.025,.975])
    return float(arr[mask].mean()),float(lo),float(hi),int(usable.sum())


def run(selection):
    panel=[*UNIVERSAL,*MENU[1:],'greedy','current_mlp','history_mlp','history_transformer',
           'coverage_current_mlp','coverage_history_mlp','coverage_history_transformer',
           *[f'mappo_{m}_{seed}' for m in ('mlp','tf') for seed in TRAIN]]
    d,traces,revisions=matrix('dev',panel,SCENES)
    for name,revision in selection['control_revisions'].items():
        if revisions[name]!=revision:
            raise ValueError(f'Control changed since validation: {name}')
    families={name:[name] for name in panel if not name.startswith('mappo_')}
    families|={'MAPPO-MLP':[f'mappo_mlp_{seed}' for seed in TRAIN],
               'MAPPO-Transformer':[f'mappo_tf_{seed}' for seed in TRAIN]}
    raw=[dict(method=n,scenario=s,rate_mbps=row[0],full=int(row[1]),feasible_steps=int(row[2]))
         for n,records in d.items() for s,row in zip(SCENES,records)]
    save_csv(OUT/'per_case.csv',raw)
    def stacks(name):
        return np.stack([d[n] for n in families[name]])
    def draw(rows):
        rng=np.random.default_rng(selection['rng'])
        return rng.integers(0,rows,(RESAMPLES,rows)),rng.integers(0,len(SCENES),(RESAMPLES,len(SCENES)))
    draws={k:draw(k) for k in (1,2)}
    nc=stacks('NC')
    methods=[]
    per_seed=[]
    for n in families:
        a=stacks(n)
        nr=np.broadcast_to(nc,a.shape)
        valid=a[:,:,1].astype(bool)
        ncvalid=nr[:,:,1].astype(bool)
        common=valid&ncvalid
        opportunities=int(ncvalid.sum())
        delta,lo,hi,k=bootstrap(a[:,:,0]-nr[:,:,0],common,draws[len(a)])
        full,fl,fh,_=bootstrap(a[:,:,1],np.ones_like(valid),draws[len(a)])
        methods.append(dict(method=n,trained_replicates=len(a) if n.startswith('MAPPO-') else None,
             trajectories=valid.size,full=int(valid.sum()),full_fraction=full,full_lo=fl,full_hi=fh,
             nc_full=opportunities,lost=int((ncvalid&~valid).sum()),rescued=int((~ncvalid&valid).sum()),
             common=int(common.sum()),common_distinct_scenes=int(common.any(0).sum()),
             gain_mbps=delta,gain_lo=lo,gain_hi=hi,usable_draws=k,descriptive_sum_mbps=float(a[:,:,0].mean()),
             feasible_steps=int(a[:,:,2].sum())))
        if n.startswith('MAPPO-'):
            for i,seed in enumerate(TRAIN):
                p=common[i]
                per_seed.append(dict(method=n,seed=seed,full=int(valid[i].sum()),lost=int((ncvalid[i]&~valid[i]).sum()),
                    rescued=int((~ncvalid[i]&valid[i]).sum()),common=int(p.sum()),
                    gain_mbps=float((a[i,:,0]-nr[i,:,0])[p].mean()) if p.any() else None))
    save_csv(OUT/'methods.csv',methods)
    save_csv(OUT/'training_seeds.csv',per_seed)
    comparisons=[]
    def contrast(left,right,mask,scope):
        a,b=stacks(left),stacks(right)
        diff=a[:,:,0]-b[:,:,0]
        pt,lo,hi,k=bootstrap(diff,mask,draws[len(diff)])
        rp,rl,rh,rk=bootstrap(100*diff/b[:,:,0],mask,draws[len(diff)])
        comparisons.append(dict(left=left,right=right,scope=scope,common_pairs=int(mask.sum()),
            distinct_scenes=int(mask.any(0).sum()),delta_mbps=pt,lo=lo,hi=hi,
            mean_paired_relative_pct=rp,relative_lo=rl,relative_hi=rh,usable_draws=k,
            rate_lower_bound_positive=bool(lo>0) if lo is not None else None))
    tf,mlp='MAPPO-Transformer','MAPPO-MLP'
    both=(stacks(tf)[:,:,1]*stacks(mlp)[:,:,1]).astype(bool)
    triple=both&nc[:,:,1].astype(bool)
    strict=np.broadcast_to(triple.all(0),triple.shape)
    contrast(tf,mlp,triple,'TF/MLP/NC full, matched seed')
    contrast(tf,mlp,strict,'TF/MLP at both seeds and NC full')
    for n in (tf,mlp):
        contrast(n,'NC',triple,'TF/MLP/NC full, matched seed')
        for ref in dict.fromkeys([selection['strongest_nonlearning'],selection['strongest_template_including_nc'],
                selection['strongest_non_nc_template'],selection['strongest_universal'],'greedy']):
            if ref:
                mask=(stacks(n)[:,:,1]*stacks(ref)[:,:,1]*nc[:,:,1]).astype(bool)
                contrast(n,ref,mask,'actor/control/NC full')
    for control in ('coverage_history_mlp','coverage_current_mlp'):
        model='coverage_history_transformer'
        mask=(stacks(model)[:,:,1]*stacks(control)[:,:,1]*nc[:,:,1]).astype(bool)
        contrast(model,control,mask,'exploratory supervised models and NC full')
    save_csv(OUT/'paired_contrasts.csv',comparisons)
    actions=[]
    template=selection['strongest_non_nc_template']
    if template:
        for seed in TRAIN:
            keys=(f'mappo_mlp_{seed}',f'mappo_tf_{seed}',template)
            for sid in SCENES:
                series=[]
                for key in keys:
                    with np.load(RUN/'dev'/key/f's{sid}.npz') as data:
                        series.append(data['action_names'][data['action']])
                for i,j in ((0,1),(0,2),(1,2)):
                    diff=series[i]!=series[j]
                    actions.append(dict(seed=seed,scenario=sid,left=keys[i],right=keys[j],
                            different_ue_actions=int(diff.sum()),different_joint_slots=int(diff.any(1).sum()),
                            ue_decisions=diff.size,slots=len(diff)))
        save_csv(OUT/'action_equivalence.csv',actions)
    plot(methods,selection)
    def fmt(value):
        return '不可估' if value is None else f'{value:+.2f}'
    if compar:=next((r for r in comparisons if r['scope']=='TF/MLP/NC full, matched seed'),None):
        memo=['# NC 切换开发确认结果','',
            '15 m/s，30 AP，30 UE；各场景连续 200 步、100 秒。整轨成功要求每一时隙的每个 UE 和 AP 均达标。',
            '训练种子 137、251 和 40 个场景形成交叉面板。监督策略是两个权重的集成，每场仅计一次。',
            f"验证预选的最强非学习对照是 {selection['strongest_nonlearning']}。失守和救回分别是相对 NC 的整轨配对计数。",'',
            '| 策略 | 整轨通过 | 相对 NC 失守/救回 | 双方共同可行轨迹 | 配对增益 Mbps [95% CI] |',
            '|---|---:|---:|---:|---:|']
        for r in methods:
            memo.append(f"| {r['method']} | {r['full']}/{r['trajectories']} | {r['lost']}/{r['rescued']} | {r['common']} | "
                f"{fmt(r['gain_mbps'])} [{fmt(r['gain_lo'])}, {fmt(r['gain_hi'])}] |")
        memo.extend(['',f"MAPPO-Transformer 与 MAPPO-MLP 的严格三方比较使用 {compar['common_pairs']} 个共同可行的种子–场景对，"
            f"涵盖 {compar['distinct_scenes']} 个场景。其差值为 {fmt(compar['delta_mbps'])} Mbps，"
            f"95% 配对区间 [{fmt(compar['lo'])}, {fmt(compar['hi'])}]。",
            '区间使用 10,000 次完整场景和训练种子配对重采样。只有两个独立 MAPPO 训练种子，区间不能充分刻画跨训练种子的不确定性。',
            '某对照共同可行数为零时，其条件吞吐差不可估。各方法自己的条件均值对应不同场景，直接相减可能产生选择偏差。'])
        (OUT/'summary.md').write_text('\n'.join(memo)+'\n',encoding='utf8')
    (OUT/'audit.json').write_text(json.dumps(dict(phase='independent development, 523000–523039',
        trajectory_steps=200,validation_reference_sha256=sha(OUT/'validation_reference.json'),
        methods=len(panel),scenarios=len(SCENES),raw_trajectories=len(raw),trace_fields_available=all(bool(t) for t in traces.values()),
        interval='95% paired percentile bootstrap of crossed whole scenario/seed draws; supervised seed ensemble is one policy',
        limits='Two independent MAPPO seeds; no final blind claim; separate denominators for conditional rate and full feasibility.'),indent=2))


def plot(methods,selection):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels={'NC':'Fixed NC','greedy':'Causal greedy','coverage_current_mlp':'Supervised current MLP',
            'coverage_history_mlp':'Supervised history MLP','coverage_history_transformer':'Supervised history Transformer'}
    names=['NC',selection['strongest_universal'],selection['strongest_non_nc_template'],'greedy','coverage_current_mlp','coverage_history_mlp',
           'coverage_history_transformer','MAPPO-MLP','MAPPO-Transformer']
    names=list(dict.fromkeys(n for n in names if n))
    lookup={r['method']:r for r in methods}
    fig,(ax,ay)=plt.subplots(1,2,figsize=(9.2,4.2),sharey=True,gridspec_kw={'width_ratios':[1,1.45]})
    for i,n in enumerate(names):
        r=lookup[n]
        color='#b44722' if n.startswith('MAPPO') else '#39768c' if n.startswith('coverage') else '#515862'
        for axis,pt,lo,hi in [(ax,100*r['full_fraction'],100*r['full_lo'],100*r['full_hi']),
                              (ay,r['gain_mbps'],r['gain_lo'],r['gain_hi'])]:
            if pt is not None:
                axis.hlines(i,lo,hi,color=color,lw=1.8)
                axis.plot(pt,i,'o',color=color,ms=5)
            else:
                axis.text(.03,i,'no common trajectories',transform=axis.get_yaxis_transform(),va='center',fontsize=8)
    ax.set_yticks(range(len(names)),[labels.get(n,n.replace('_',' ')) for n in names])
    ax.invert_yaxis()
    ax.set_xlabel('Fully feasible 100-s trajectories (%)')
    ay.set_xlabel('Delivered sum-rate gain vs NC (Mbps)\non trajectories where both pass')
    ay.axvline(0,color='.65',linestyle=':',lw=1)
    for axis in (ax,ay):
        axis.grid(axis='x',alpha=.18)
        axis.spines[['top','right','left']].set_visible(False)
        axis.tick_params(axis='y',length=0)
    fig.suptitle('Closed-loop NC switching at 15 m/s, 30 APs',x=.52,y=.99)
    fig.tight_layout()
    for ext in ('pdf','png'):
        fig.savefig(OUT/f'closed_loop_comparison.{ext}',dpi=220,bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=('register','report'),default='register')
    args=p.parse_args()
    if args.stage=='register':
        print(preregister()['strongest_nonlearning'])
    else:
        f=OUT/'validation_reference.json'
        if not f.exists():
            raise SystemExit('Run the validation registration first')
        run(json.loads(f.read_text()))
