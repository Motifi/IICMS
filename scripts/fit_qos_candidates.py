"""Predict single-UE rescue opportunities from arrived reports on disjoint development scenes."""
from pathlib import Path
import csv
import json
import sys
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'analysis_outputs/qos_candidates'
MODELS=DATA/'models'
METHODS=('threshold','current_mlp','history_mlp','history_transformer')
SPLITS={'train':range(511000,511048),'val':range(512000,512016),'dev':range(513000,513020)}
SEEDS=(211,419)
EPOCHS=40
MARGIN_TARGET=.05


def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf8')
    tmp.replace(path)


def features(obs,req,cap,focal):
    """Align each selected UE's top five current APs by identity across four frames."""
    x=np.asarray(obs).reshape(-1,30,4,16)
    n=len(x)
    req=np.asarray(req).reshape(1,30,1)
    reported=x[:,:,:,0]*100
    ratio=reported/req
    weakest=ratio[:,:,-1].argmin(axis=1)
    chosen=np.stack((np.asarray(focal).reshape(n),weakest),axis=1)
    row=np.arange(n)[:,None]
    selected=x[row,chosen]
    ids=selected[:,:,:,11:].astype(np.int64)
    current=ids[:,:,-1]
    match=(current[:,:,None,:,None]==ids[:,:,:,None,:])&(current[:,:,None,:,None]>0)
    present=match.any(-1)
    distance=(match*selected[:,:,:,None,1:6]).sum(-1)
    ap_rate=(match*selected[:,:,:,None,6:11]).sum(-1)*100
    capacity=np.asarray(cap)[np.maximum(current-1,0)][:,:,None,:]
    local=np.stack((distance,ap_rate/capacity,present*capacity/300,present),-1)
    per_user=np.concatenate((np.log1p(ratio[row,chosen])[...,None],
                             np.broadcast_to(req.ravel()[chosen][...,None,None],(n,2,4,1)),
                             local.reshape(n,2,4,-1)),axis=-1)
    # Statistics retain weak-UE signals even when the nominated UE is not the weakest.
    global_features=np.log1p(np.sort(ratio,axis=1)[:,[0,1,2,7,15],:]).transpose(0,2,1)
    out=np.concatenate((per_user.transpose(0,2,1,3).reshape(n,4,-1),global_features),axis=-1)
    return out.astype('float32'),-ratio[:,:,-1].min(axis=1)


def load(split):
    parts=[]
    names=None
    for sid in SPLITS[split]:
        with np.load(DATA/split/f's{sid}.npz') as d:
            ids=d['action_names'].astype(str).tolist()
            if names is not None and ids!=names:
                raise ValueError('Action label order changed')
            names=ids
            x,risk=features(d['obs'],d['req_mbps'],d['cap_mbps'],d['ue'])
            ok=d['single_feasible'].astype(bool)
            fail=d['base_fail'].astype(bool)
            steps=d['step']
            if len(x)!=20 or len(set(steps))!=20 or not np.array_equal(~ok[:,names.index('CB_L5')],fail):
                raise ValueError(f'Inconsistent scenario {sid}')
            q=d['req_mbps']
            np.testing.assert_array_equal(ok,(d['single_rates_mbps']>=q).all(-1))
            parts.append((x,risk,ok,fail,d['single_sum_mbps'],np.full(len(x),sid),steps))
    return (tuple(np.concatenate(col) for col in zip(*parts)),names)


class CandidateNet(nn.Module):
    def __init__(self,name,dim):
        super().__init__()
        self.name=name
        if name=='history_transformer':
            width=32
            self.inp=nn.Linear(dim,width)
            self.position=nn.Parameter(torch.zeros(1,4,width))
            self.layer=nn.TransformerEncoderLayer(width,4,64,dropout=0,batch_first=True)
            self.out=nn.Linear(width,19)
        else:
            inputs=dim if name=='current_mlp' else dim*4
            # Match total parameters to the four-frame Transformer within one hidden unit.
            target=(dim+1)*32+4*32+8544+33*19
            width=min(range(1,180),key=lambda w:abs((inputs+1)*w+(w+1)*w+(w+1)*19-target))
            self.mlp=nn.Sequential(nn.Linear(inputs,width),nn.ReLU(),nn.Linear(width,width),nn.ReLU(),nn.Linear(width,19))

    def forward(self,x):
        if self.name=='history_transformer':
            return self.out(self.layer(self.inp(x)+self.position)[:,-1])
        return self.mlp(x[:,-1] if self.name=='current_mlp' else x.flatten(1))


def objective(logits,fail,ok,weights):
    detection=F.binary_cross_entropy_with_logits(logits[:,0],fail,pos_weight=weights[0])
    # Conditional feasibility given baseline failure, and damage given baseline success.
    rescue=F.binary_cross_entropy_with_logits(logits[:,1:10],ok,reduction='none',pos_weight=weights[1])
    harm=F.binary_cross_entropy_with_logits(logits[:,10:],1-ok,reduction='none',pos_weight=weights[2])
    return detection+(rescue.mean(1)*fail).sum()/fail.sum().clamp_min(1)+(harm.mean(1)*(1-fail)).sum()/(1-fail).sum().clamp_min(1)


def predict(net,x):
    with torch.inference_mode():
        net.eval()
        return torch.sigmoid(net(x)).numpy()


def make_tensors(d,mean,std):
    return torch.from_numpy((d[0]-mean)/std),torch.from_numpy(d[3].astype('float32')),torch.from_numpy(d[2].astype('float32'))


def fit(name,tr,va,mean,std,seed):
    torch.manual_seed(seed)
    net=CandidateNet(name,tr[0].shape[-1])
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    x,f,o=make_tensors(tr,mean,std)
    vx,vf,vo=make_tensors(va,mean,std)
    # Weights depend only on training frequencies; cap at 20 for sparse events.
    rates=torch.stack((f.mean(),o[f.bool()].mean(),(1-o[~f.bool()]).mean()))
    weights=((1-rates)/rates.clamp_min(1e-5)).clamp(1,20)
    rng=np.random.default_rng(seed)
    best=float('inf')
    history=[]
    for ep in range(EPOCHS):
        net.train()
        for ids in np.array_split(rng.permutation(len(x)),10):
            opt.zero_grad()
            loss=objective(net(x[ids]),f[ids],o[ids],weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
        with torch.inference_mode():
            net.eval()
            vloss=float(objective(net(vx),vf,vo,weights))
        history.append(vloss)
        if vloss<best:
            best=vloss
            torch.save(net.state_dict(),MODELS/f'{name}_{seed}.pt')
    return dict(seed=seed,parameters=sum(p.numel() for p in net.parameters()),validation_loss=history,
                selected_epoch=int(np.argmin(history))+1)


def choose(pred,base):
    # Rescue and damage heads are used only for ranking alternative actions.
    score=pred[:,1:10]-pred[:,10:]
    score[:,base]=-np.inf
    return score.argmax(1)


def val_cut(score,negative):
    vals=np.sort(score[negative])[::-1]
    # Strict > plus tied values yields an observed false-positive rate at or below 5%.
    return float(vals[int(np.floor(len(vals)*MARGIN_TARGET))])


class LoadedPolicy:
    def __init__(self,name):
        self.name=name
        self.reg=json.loads((MODELS/'policy.json').read_text())
        self.base=self.reg['names'].index('CB_L5')
        self.mean=np.array(self.reg['mean'],dtype='float32')
        self.std=np.array(self.reg['std'],dtype='float32')
        self.nets=[]
        if name!='threshold':
            for seed in SEEDS:
                net=CandidateNet(name,self.mean.shape[-1])
                net.load_state_dict(torch.load(MODELS/f'{name}_{seed}.pt',map_location='cpu',weights_only=True))
                self.nets.append(net.eval())

    def scores(self,x,risk):
        if self.name=='threshold':
            return risk,np.full(len(x),self.reg['threshold_action'])
        preds=np.mean([predict(net,torch.from_numpy((x-self.mean)/self.std)) for net in self.nets],axis=0)
        return preds[:,0],choose(preds,self.base)

    def decide(self,obs,req_mbps,cap_mbps,ue):
        x,risk=features(obs,req_mbps,cap_mbps,[ue])
        score,act=self.scores(x,risk)
        gate=bool(score[0]>self.reg['cuts'][self.name])
        return int(act[0]) if gate else self.base,float(score[0]),gate


def metrics(d,score,choice,gate,base):
    ok,fail,total=d[2:5]
    n=len(fail)
    out=np.where(gate,choice,base)
    result=ok[np.arange(n),out]
    rescued=fail&result
    harmed=~fail&~result
    possible=fail&ok.any(1)
    delta=total[np.arange(n),out]-total[:,base]
    return dict(n=n,positives=int(fail.sum()),negatives=int((~fail).sum()),repairable=int(possible.sum()),
                modified=int(gate.sum()),detected=int((gate&fail).sum()),false_alarms=int((gate&~fail).sum()),
                rescued=int(rescued.sum()),harmed=int(harmed.sum()),net_steps=int(rescued.sum()-harmed.sum()),
                rescue_fraction=rescued.sum()/max(1,fail.sum()),repairable_hit_fraction=int(rescued.sum())/max(1,possible.sum()),
                false_alarm_fraction=(gate&~fail).sum()/max(1,(~fail).sum()),mean_sum_delta_mbps=delta.mean())


def audit_export():
    """Rebuild all per-decision audit rows from frozen weights without fitting."""
    torch.set_num_threads(1)
    policies={name:LoadedPolicy(name) for name in METHODS}
    with (DATA/'predictive_decisions.csv').open('w',newline='') as f:
        writer=None
        for split in SPLITS:
            data,names=load(split)
            x,risk,ok,fail,total,scenarios,steps=data
            base=names.index('CB_L5')
            margins=[]
            ratios=[]
            focal=[]
            for sid in SPLITS[split]:
                with np.load(DATA/split/f's{sid}.npz') as src:
                    margins.append(src['single_margin_mbps'])
                    ratios.append(src['single_worst_ratio'])
                    focal.append(src['ue'])
            margins=np.concatenate(margins)
            ratios=np.concatenate(ratios)
            focal=np.concatenate(focal)
            for name,p in policies.items():
                score,proposal=p.scores(x,risk)
                cut=p.reg['cuts'][name]
                gate=score>cut
                outcome=np.where(gate,proposal,base)
                if split=='dev':
                    with np.load(DATA/f'predictions_{name}.npz') as old:
                        np.testing.assert_array_equal(outcome,np.where(old['gate'],old['choice'],base))
                for i,a in enumerate(outcome):
                    baseline_ok=not fail[i]
                    best=total[i][ok[i]].max() if ok[i].any() else None
                    row=dict(split=split,scenario=int(scenarios[i]),step=int(steps[i]),ue=int(focal[i]),method=name,
                             anchor_M_ratio=float(ratios[i,base]),anchor_margin_mbps=float(margins[i,base]),
                             feasible_actions=' '.join(names[j] for j in np.flatnonzero(ok[i])),
                             risk_score=float(score[i]),validation_cutoff=float(cut),gate=int(gate[i]),
                             proposed=names[proposal[i]],executed=names[a],selected_M_ratio=float(ratios[i,a]),
                             selected_margin_mbps=float(margins[i,a]),selected_feasible=int(ok[i,a]),
                             anchor_sum_mbps=float(total[i,base]),selected_sum_mbps=float(total[i,a]),
                             destroyed=int(baseline_ok and not ok[i,a]),rescued=int(not baseline_ok and ok[i,a]),
                             best_feasible_sum_mbps=best,selected_qos_deficit_mbps=max(0,-margins[i,a]),
                             feasible_throughput_regret_mbps=(best-total[i,a]) if ok[i,a] else None)
                    if writer is None:
                        writer=csv.DictWriter(f,fieldnames=row)
                        writer.writeheader()
                    writer.writerow(row)


def main():
    torch.set_num_threads(1)
    MODELS.mkdir(parents=True,exist_ok=True)
    tr,names=load('train')
    va,valnames=load('val')
    assert names==valnames
    base=names.index('CB_L5')
    # Shared normalization fits channels of the current frame only, then also applies to lagged frames.
    mean=tr[0][:,-1].mean(0)
    std=tr[0][:,-1].std(0).clip(.02)
    registry=dict(names=names,mean=mean.tolist(),std=std.tolist(),cuts={},seeds=SEEDS,epochs=EPOCHS,
                  threshold_action=None,training={},split={k:list(v) for k,v in SPLITS.items()})
    viable=tr[2][tr[3]].mean(0)-(~tr[2][~tr[3]]).mean(0)
    viable[base]=-np.inf
    registry['threshold_action']=int(viable.argmax())
    for name in METHODS[1:]:
        registry['training'][name]=[fit(name,tr,va,mean,std,s) for s in SEEDS]
    dump(MODELS/'policy.json',registry)
    for name in METHODS:
        policy=LoadedPolicy(name)
        vs,_=policy.scores(va[0],va[1])
        registry['cuts'][name]=val_cut(vs,~va[3])
    dump(MODELS/'policy.json',registry)
    print('Policy weights and validation cutoffs frozen',flush=True)
    dev,devnames=load('dev')
    assert names==devnames
    rows=[]
    by={}
    for name in METHODS:
        policy=LoadedPolicy(name)
        for split,d in [('val',va),('dev',dev)]:
            scores,choices=policy.scores(d[0],d[1])
            gates=scores>registry['cuts'][name]
            # Exact intervention budget is a retrospective ranking diagnostic, not an online gate.
            top=np.zeros(len(scores),dtype=bool)
            top[np.argsort(-scores,kind='stable')[:round(len(scores)*.05)]]=True
            for mode,gate in [('validation_fpr',gates),('fixed_5pct_changes',top)]:
                rows.append(dict(method=name,split=split,gate=mode,**metrics(d,scores,choices,gate,base)))
            if split=='dev':
                ok=d[2][np.arange(len(scores)),np.where(gates,choices,base)]
                by[name]=np.stack([np.bincount(d[5]-min(SPLITS['dev']),weights=z,minlength=len(SPLITS['dev']))
                                   for z in (d[3]&ok,(~d[3])&(~ok),d[3],(~d[3])&gates,~d[3])],axis=-1)
                np.savez_compressed(DATA/f'predictions_{name}.npz',scenario=d[5],step=d[6],fail=d[3],ok=d[2],
                                    score=scores,choice=choices,gate=gates,base=base)
    rng=np.random.default_rng(21019)
    idx=rng.integers(0,len(SPLITS['dev']),(10000,len(SPLITS['dev'])))
    def ratios(a):
        return np.stack((a[...,0]/a[...,2].clip(1),a[...,1]/a[...,4].clip(1),
                         a[...,3]/a[...,4].clip(1), (a[...,0]-a[...,1])/(a[...,2]+a[...,4])),axis=-1)
    intervals={}
    for name in METHODS:
        a=by[name]
        b=by['current_mlp']
        v=ratios(a[idx].sum(1))-ratios(b[idx].sum(1))
        endpoints=np.percentile(v,[2.5,97.5],axis=0).T
        intervals[name]={k:[float(p),*map(float,ci)] for k,p,ci in
                         zip(('rescue_fraction','harm_fraction','false_alarm_fraction','net_feasible_step_fraction'),
                             ratios(a.sum(0))-ratios(b.sum(0)),endpoints)}
    with (DATA/'predictive_metrics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    dump(DATA/'predictive_intervals.json',dict(reference='current_mlp',paired_scene_draws=10000,intervals=intervals,
         event_counts={k:{'samples':len(d[3]),'fail':int(d[3].sum()),'repairable':int((d[3]&d[2].any(1)).sum())}
                       for k,d in [('train',tr),('val',va),('dev',dev)]}))
    audit_export()
    print('Development evaluation complete',flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['--audit-only']:
        audit_export()
    else:
        main()
