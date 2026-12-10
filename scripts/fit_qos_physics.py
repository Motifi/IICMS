"""Physics-based candidate ranking from predecision paper reports; runs on CPU."""
import argparse
import csv
import json
import os
import sys
from pathlib import Path
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.fit_qos_candidates import DATA, SPLITS, val_cut

MODELS=DATA/'physics'
NAMES=('JT_L2','JT_L3','JT_L4','JT_L5','CB_L2','CB_L3','CB_L4','CB_L5','NC')
BASE=NAMES.index('CB_L5')
KINDS=('physics_current','physics_history')
TRANSFORMER='physics_transformer'
EPOCHS=10
SEED=8231


def single_actions(users,focal,base_action=BASE):
    anchor=np.broadcast_to(np.asarray(base_action,dtype=int),(users,))
    if np.any((anchor<0)|(anchor>=len(NAMES))):
        raise ValueError('Invalid anchor action')
    choices=np.tile(anchor,(len(NAMES),1))
    choices[:,focal]=np.arange(9)
    return choices


def membership(frame,cap,joint):
    ids=frame[:,11:16].astype(int)-1
    if np.any(ids<0) or np.any(ids>=len(cap)):
        raise ValueError('Current five candidate AP identities must be available')
    size=np.array([2,3,4,5,2,3,4,5,1])[joint]
    rank=np.arange(5)
    selected=rank<size[...,None]
    carrying=selected & ((joint<4)[...,None] | (rank==0))
    protected=selected & ~carrying
    masks=[]
    for role in (carrying,protected):
        mask=np.zeros((*joint.shape,len(cap)),bool)
        b,k,r=np.nonzero(role)
        mask[b,k,ids[k,r]]=True
        masks.append(mask)
    return ids,carrying,protected,*masks


def inputs(obs,req,cap,joint,history):
    """IDs only index APs. All mutable inputs come from the observations before execution."""
    obs=np.asarray(obs).reshape(len(req),4,16)
    req=np.asarray(req)
    cap=np.asarray(cap)
    ids,local_s,local_p,serving,protect=membership(obs[:,-1],cap,joint)
    batch,users=joint.shape
    aps=len(cap)
    sf=serving.astype(np.float32)
    cnt=sf.sum(1)
    nprotect=protect.sum(1)
    frames=range(4) if history else [3]
    useq=[]
    aseq=[]
    for t in frames:
        f=obs[:,t]
        old=f[:,11:16].astype(int)-1
        matches=(old[:,None,:]==ids[:,:,None]) & (old[:,None,:]>=0)
        found=matches.any(-1)
        dist=(matches*f[:,None,1:6]).sum(-1)
        load=(matches*f[:,None,6:11]).sum(-1)
        urate=f[:,0]*100
        roles=np.stack([np.broadcast_to(v,local_s.shape) for v in (dist,load,found,cap[ids]/300)]+
                       [local_s,local_p,np.log1p(cnt[:,ids]),np.log1p(nprotect[:,ids])],axis=-1)
        uf=np.concatenate([np.broadcast_to(np.stack((np.log1p(urate),np.log1p(urate/req),req),axis=-1),(batch,users,3)),
                           roles.reshape(batch,users,-1)],axis=-1)
        # Multiple UEs report the same AP counter. Its mean over observed IDs recovers
        # that counter; a separate mask distinguishes missing observations from zero load.
        valid=old>=0
        reports=np.bincount(old[valid],minlength=aps)
        ap_hist=np.bincount(old[valid],weights=f[:,6:11][valid],minlength=aps)/np.maximum(1,reports)
        af=np.stack([np.broadcast_to(v,cnt.shape) for v in (cap/300,ap_hist,reports>0)]+
                    [np.log1p(cnt),np.log1p(nprotect),np.log1p(np.einsum('bkm,k->bm',sf,urate)),
                     np.log1p(np.einsum('bkm,k->bm',protect,urate))],axis=-1)
        u_seq=uf.astype('float32')
        useq.append(u_seq)
        aseq.append(af.astype('float32'))
    def combine(seq):
        if history=='attention':
            return np.stack(seq,axis=-2)
        # Deterministic recency-weighted temporal pooling with exactly matching MLP widths.
        context=np.average(seq,axis=0,weights=2.**np.arange(len(seq)))
        return np.concatenate((seq[-1],context),axis=-1).astype('float32')
    return combine(useq),combine(aseq),serving,protect


def read(split,history,include_pairs):
    records=[]
    for seed in SPLITS[split]:
        with np.load(DATA/split/f's{seed}.npz') as d:
            assert tuple(d['action_names'])==NAMES
            req,cap=d['req_mbps'],d['cap_mbps']
            fields=('obs','ue','step','single_air_mbps','single_ap_offered_mbps','single_serving','single_protect',
                    'single_rates_mbps','single_feasible','single_sum_mbps','single_worst_ratio')
            if include_pairs:
                fields+=('pair_ue','pair_actions','pair_air_mbps','pair_ap_offered_mbps','pair_serving','pair_protect')
            source={name:d[name] for name in fields}
            for t,obs in enumerate(source['obs']):
                joint=single_actions(len(req),source['ue'][t])
                prefixes=['single']
                if include_pairs:
                    p=source['pair_actions'][t]
                    pj=np.full((len(p),len(req)),BASE)
                    pj[:,source['pair_ue'][t]]=p
                    joint=np.concatenate((joint,pj))
                    prefixes+=['pair']
                cat=lambda key:np.concatenate([source[prefix+'_'+key][t] for prefix in prefixes])
                u,a,s,protect=inputs(obs,req,cap,joint,history)
                np.testing.assert_array_equal(s,cat('serving'))
                np.testing.assert_array_equal(protect,cat('protect'))
                records.append(dict(u=u,a=a,s=s,air=cat('air_mbps'),off=cat('ap_offered_mbps'),req=req,cap=cap,
                                    seed=seed,step=source['step'][t],ue=source['ue'][t],
                                    ok=source['single_feasible'][t],total=source['single_sum_mbps'][t],
                                    actual_M=source['single_worst_ratio'][t]))
    return records


class Head(nn.Sequential):
    def __init__(self,dim):
        super().__init__(nn.Linear(dim,32),nn.ReLU(),nn.Linear(32,32),nn.ReLU(),nn.Linear(32,2))

    def forward(self,x):
        return F.softplus(super().forward(x))


class TemporalHead(nn.Module):
    """Final observed frame queries all arrived AP-aligned frames, including itself."""
    def __init__(self,dim):
        super().__init__()
        width=20 if dim==43 else 12
        self.embedding=nn.Linear(dim,width)
        self.position=nn.Parameter(torch.zeros(4,width))
        self.attn=nn.MultiheadAttention(width,2,dropout=0,batch_first=True)
        self.norm=nn.LayerNorm(width)
        self.ff=nn.Sequential(nn.Linear(width,32),nn.GELU(),nn.Linear(32,width))
        self.out_norm=nn.LayerNorm(width)
        self.out=nn.Linear(width,2)

    def forward(self,x):
        shape=x.shape[:-2]
        tokens=self.embedding(x.reshape(-1,4,x.shape[-1]))+self.position
        query=tokens[:,-1:]
        attended,_=self.attn(query,tokens,tokens,need_weights=False)
        fused=self.norm(query+attended)
        readout=self.out_norm(fused+self.ff(fused))
        return F.softplus(self.out(readout[:,0])).reshape(*shape,2)


def pinball(pred,truth,qs):
    err=truth[:,None]-pred
    return torch.maximum(err*qs,err*(qs-1)).mean()


def train_head(x,y,qs,attention=False):
    torch.manual_seed(SEED)
    rng=np.random.default_rng(SEED)
    stats=x.reshape(-1,x.shape[-1])
    mean=stats.mean(0,dtype=np.float64).astype('float32')
    std=stats.std(0,dtype=np.float64).clip(.01).astype('float32')
    x=torch.from_numpy((x-mean)/std)
    y=torch.from_numpy(np.log1p(y).astype('float32'))
    qs=torch.tensor(qs)
    model=TemporalHead(x.shape[-1]) if attention else Head(x.shape[-1])
    device=torch.device("cuda" if attention and torch.cuda.is_available() else "cpu")
    model.to(device)
    qs=qs.to(device)
    x,y=x.to(device),y.to(device)
    opt=torch.optim.Adam(model.parameters(),lr=.002)
    for epoch in range(EPOCHS):
        for ids in np.array_split(rng.permutation(len(x)),max(1,len(x)//2048)):
            opt.zero_grad()
            loss=pinball(model(x[ids]),y[ids],qs)
            loss.backward()
            opt.step()
    return dict(mean=torch.from_numpy(mean),std=torch.from_numpy(std),weights=model.cpu().state_dict())


def score_components(uq,um,aq,am,serving,req,cap):
    """Risk ratio uses an independently predicted upper offered load; medians estimate bits."""
    active=serving.any(axis=1)
    def factors(off):
        return np.minimum(1,np.divide(cap,off,out=np.ones_like(off),where=off>0))
    f=factors(aq)
    min_ratio=np.where(serving,(uq/req)[:,:,None],np.inf).min(axis=1)
    margin=np.where(active,min_ratio*f,np.inf).min(axis=1)
    med_scale=np.where(serving,factors(am)[:,None,:],1).min(axis=-1)
    goodput=(um*med_scale).sum(axis=-1)
    feasible=margin>=1
    if feasible.any():
        chosen=int(np.argmax(np.where(feasible,goodput,-np.inf)))
    else:
        chosen=int(np.lexsort((goodput,margin))[-1])
    return margin,goodput,chosen


class PhysicsPolicy:
    def __init__(self,name,*,calibration=False):
        if name not in (*KINDS,TRANSFORMER):
            raise ValueError(name)
        self.history='attention' if name==TRANSFORMER else name=='physics_history'
        folder=DATA/TRANSFORMER if name==TRANSFORMER else MODELS
        self.name=name
        self.cut=0. if calibration else json.loads((folder/'cuts.json').read_text())[name]
        self.heads=[]
        for key in ('u','a'):
            saved=torch.load(folder/f'{name}_{key}.pt',map_location='cpu',weights_only=True)
            net=(TemporalHead if name==TRANSFORMER else Head)(len(saved['mean']))
            net.load_state_dict(saved['weights'])
            self.heads.append((net.eval(),saved['mean'],saved['std']))

    def predict(self,u,a,s,req,cap):
        predictions=[]
        with torch.inference_mode():
            for x,(net,mean,std) in zip((u,a),self.heads):
                out=net((torch.from_numpy(x)-mean)/std)
                predictions.append(torch.expm1(out.clamp(max=16)).numpy())
        # Enforce quantile order if separate fitted outputs cross.
        uq,um=np.moveaxis(np.sort(predictions[0],axis=-1),-1,0)
        am,aq=np.moveaxis(np.sort(predictions[1],axis=-1),-1,0)
        m,total,choice=score_components(uq,um,aq,am,s,req,cap)
        return m,total,choice,uq,aq

    def decide(self,obs,req_mbps,cap_mbps,ue,base_action=None,previous_action=None):
        anchor=base_action if base_action is not None else previous_action
        anchor=BASE if anchor is None else anchor
        if isinstance(anchor,str):
            anchor=NAMES.index(anchor)
        joint=single_actions(len(req_mbps),ue,anchor)
        base=int(np.broadcast_to(anchor,(len(req_mbps),))[ue])
        u,a,s,_=inputs(obs,req_mbps,cap_mbps,joint,self.history)
        m,_,choice,_,_=self.predict(u,a,s,req_mbps,cap_mbps)
        score=-float(np.log(np.maximum(m[base],1e-12)))
        gate=bool(score>self.cut and choice!=base)
        return (choice if gate else base),score,gate


def evaluate(policy,records):
    results=[]
    for r in records:
        m,tot,choice,uq,aq=policy.predict(r['u'],r['a'],r['s'],r['req'],r['cap'])
        active=r['s'].any(1)
        score=-float(np.log(max(m[BASE],1e-12)))
        gate=score>policy.cut and choice!=BASE
        selected=choice if gate else BASE
        cu=uq<=r['air']
        ca=aq>=r['off']
        results.append(dict(scenario=int(r['seed']),step=int(r['step']),ue=int(r['ue']),fail=int(not r['ok'][BASE]),
                            repairable=int(not r['ok'][BASE] and r['ok'].any()),score=score,
                            pred_base_M=m[BASE],pred_selected_M=m[selected],pred_selected_sum=tot[selected],
                            selected_M=r['actual_M'][selected],proposal=choice,selected=selected,gate=int(gate),
                            rescued=int(not r['ok'][BASE] and r['ok'][selected]),harmed=int(r['ok'][BASE] and not r['ok'][selected]),
                            delta=r['total'][selected]-r['total'][BASE],u_covered=int(cu.sum()),u_n=cu.size,
                            a_covered=int(ca[active].sum()),a_n=active.sum(),chosen_ue_coverage=cu[selected].mean(),
                            chosen_ap_coverage=ca[selected,active[selected]].mean(),
                            chosen_M_covered=int(m[selected]<=r['actual_M'][selected])))
    return results


def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main():
    torch.set_num_threads(1)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--transformer',action='store_true',help='Fit only the exploratory temporal head in its own directory')
    opts=parser.parse_args()
    kinds=(TRANSFORMER,) if opts.transformer else KINDS
    folder=DATA/TRANSFORMER if opts.transformer else MODELS
    folder.mkdir(exist_ok=True,parents=True)
    if opts.transformer:
        registration=dict(stage='exploratory addition after previous dev results; no new 514 panel used for fitting',
                          attention='two-head latest query over four arrived frames, learned time embedding, residual FFN; widths UE=20/AP=12, FFN=32',
                          splits={k:list(v) for k,v in SPLITS.items()},training_seed=SEED,epochs=EPOCHS,batch_target=2048,
                          quantiles=[[.1,.5],[.5,.9]],validation_false_alarm_target=.05,
                          parameters={k:sum(p.numel() for p in TemporalHead(d).parameters()) for k,d in [('ue',43),('ap',7)]},
                          matched_mlp_parameters={k:sum(p.numel() for p in Head(2*d).parameters()) for k,d in [('ue',43),('ap',7)]})
        (folder/'registration.json').write_text(json.dumps(registration,indent=2))
    cuts={}
    # Both models, thresholds and training budgets freeze before reading dev outcomes.
    for name in kinds:
        history='attention' if name==TRANSFORMER else name=='physics_history'
        records=read('train',history,True)
        for key,label,qs in [('u','air',[.1,.5]),('a','off',[.5,.9])]:
            x=np.concatenate([r[key].reshape(-1,*r[key].shape[2:]) for r in records])
            y=np.concatenate([r[label].ravel() for r in records])
            if key=='a':
                active=np.concatenate([r['s'].any(axis=1).ravel() for r in records])
                x,y=x[active],y[active]
            torch.save(train_head(x,y,qs,name==TRANSFORMER),folder/f'{name}_{key}.pt')
            del x,y
        del records
        val=read('val',history,False)
        pol=PhysicsPolicy(name,calibration=True)
        res=evaluate(pol,val)
        cuts[name]=val_cut(np.array([r['score'] for r in res]),np.array([not r['fail'] for r in res]))
        print(name,'validation cutoff',cuts[name],flush=True)
    (folder/'cuts.json').write_text(json.dumps(cuts,indent=2))
    allrows=[]; summary=[]
    for split in ('val','dev'):
        for name in kinds:
            p=PhysicsPolicy(name)
            rows=evaluate(p,read(split,p.history,False))
            for r in rows:
                r.update(method=name,split=split)
            allrows.extend(rows)
            n=len(rows)
            summ=lambda key:sum(r[key] for r in rows)
            fails=summ('fail')
            false=sum(r['gate'] and not r['fail'] for r in rows)
            summary.append(dict(method=name,split=split,n=n,base_fails=fails,repairable=summ('repairable'),modified=summ('gate'),
                                false_alarm=false/(n-fails),recall=(summ('gate')-false)/fails,rescued=summ('rescued'),
                                harmed=summ('harmed'),delta_mbps=summ('delta')/n,air_lower_coverage=summ('u_covered')/summ('u_n'),
                                offered_upper_coverage=summ('a_covered')/summ('a_n'),
                                chosen_ue_coverage=summ('chosen_ue_coverage')/n,chosen_ap_coverage=summ('chosen_ap_coverage')/n,
                                chosen_M_bound_coverage=summ('chosen_M_covered')/n))
    write_csv(folder/'decisions.csv',allrows)
    write_csv(folder/'metrics.csv',summary)
    (folder/'protocol.json').write_text(json.dumps(dict(seed=SEED,epochs=EPOCHS,methods=kinds,
        inputs='Predecision observed native UE/AP reports; AP-aligned lag context with weights 1,2,4,8 vs last report, QoS, capacity, proposed serving/protection.' if not opts.transformer else 'Four AP-aligned frames, explicit frame positions, latest frame attends over all four arrived frames, plus known QoS, capacity and candidate serving/protection.',
        targets='log1p air at q=.1,.5 and offered at q=.5,.9, active APs only; pinball loss; fixed epochs. Single+pair training; nine single changes at test.',
        selection='Max predicted median delivered sum among M>=1; else max M then sum. Gate strict validation score cutoff targeting <=5% false alarms. Marginal coverage is empirical only.',
        splits={k:list(v) for k,v in SPLITS.items()}),indent=2))
    print(summary)
if __name__=='__main__':
    main()

