"""Train supervised, causal joint NC-switch policies and freeze their validation gates."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
for variable in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[variable]='1'
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scripts.nc_switch_data import OUT, SPLITS, MENU_NAMES, menu

DIR=OUT/'models'
METHODS=('current_mlp','history_mlp','history_transformer')
SEEDS=(211,419)
CAPS=(0.,.05,.1,.2,.4,.8,1.2,2.)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False))
    tmp.replace(path)


def candidate_features(obs,req,cap,actions,names):
    """Summarize the actual selected UEs and proposed AP roles for each candidate."""
    req,cap=np.asarray(req),np.asarray(cap)
    x=np.asarray(obs).reshape(-1,len(req),4,16)
    T,U=x.shape[:2]
    actions=np.asarray(actions).reshape(T,-1,U)
    C=actions.shape[1]
    if C!=len(MENU_NAMES) or (actions[:,0]!=names.index('NC')).any():
        raise ValueError('Expected registered joint menu with NC in position zero')
    ids=x[...,11:].astype('int32')
    curr=ids[:,:,-1]
    if (ids<0).any() or (ids>len(cap)).any() or (curr==0).any():
        raise ValueError('Invalid reported AP IDs')
    match=(curr[:,:,None,:,None]==ids[:,:,:,None,:])&(curr[:,:,None,:,None]>0)
    present=match.any(-1)
    dist=(match*x[:,:,:,None,1:6]).sum(-1)
    caps=cap[curr-1]
    util=(match*x[:,:,:,None,6:11]).sum(-1)*100/caps[:,:,None]
    ratio=x[:,:,:,0]*100/req[None,:,None]
    service=np.log1p(ratio)
    weak=np.argmin(ratio[:,:,-1],axis=1)
    levels=np.array([1 if n=='NC' else int(n.split('_L')[1]) for n in names])
    jt=np.array([n.startswith('JT') for n in names])[actions]
    changed=actions!=names.index('NC')
    active=(np.arange(5)<levels[actions][...,None])&changed[...,None]
    serving=active&(jt[...,None]|(np.arange(5)==0))
    protect=active&~serving
    def rows(z):
        return np.broadcast_to(z[:,:,None],(T,C,4))
    def pooled_ue(z,sel):
        return np.einsum('tcu,tuf->tcf',sel,z)/sel.sum(2).clip(1)[:,:,None]
    def pooled_ap(z,roles):
        denom=np.einsum('tcuk,tufk->tcf',roles.astype(float),present.astype(float)).clip(1)
        return np.einsum('tcuk,tufk->tcf',roles,z)/denom
    selected_count=changed.sum(2)
    parts=[rows(selected_count/U),rows(jt.sum(2)/U),rows(protect.sum((2,3))/U),
           pooled_ue(service,changed),pooled_ue(np.broadcast_to(req[None,:,None],service.shape),changed),
           rows(changed[np.arange(T)[:,None],np.arange(C)[None,:],weak[:,None]]),
           np.broadcast_to(service[np.arange(T),weak][:,None,:],(T,C,4))]
    for role in (serving,protect):
        touched=np.zeros((T,C,len(cap)),dtype='int32')
        batch,cand,user,rank=np.nonzero(role)
        np.add.at(touched,(batch,cand,curr[batch,user,rank]-1),1)
        peer=np.take_along_axis(touched,np.broadcast_to((curr[:,:,0]-1)[:,None,:],(T,C,U)),axis=2)
        neighbors=(peer>0)&~changed
        vulnerable=np.where(neighbors[:,:,:,None],service[:,None],np.inf).min(2)
        parts.extend((pooled_ap(dist,role),pooled_ap(util,role),
                      pooled_ap(caps[:,:,None,:]*present/300,role),
                      np.einsum('tcuk,tufk->tcf',role.astype(float),present.astype(float))/role.sum((2,3)).clip(1)[:,:,None],
                      rows((touched>0).sum(-1)/len(cap)),rows(neighbors.sum(2)/U),
                      rows(peer[np.arange(T)[:,None],np.arange(C)[None,:],weak[:,None]]),
                      pooled_ue(service,neighbors),np.where(np.isfinite(vulnerable),vulnerable,0)))
    global_pct=np.sort(service,axis=1)[:,[0,2,7,15],:].transpose(0,2,1)
    indicators=np.broadcast_to(np.eye(C)[None,:,None,:],(T,C,4,C))
    return np.concatenate((np.stack(parts,axis=-1),np.broadcast_to(global_pct[:,None],(T,C,4,4)),indicators),-1).astype('float32')


def read_split(split):
    if split not in ('train','val'):
        raise ValueError('Only registered training and validation splits are accessible')
    blocks=[]
    names=None
    for seed in SPLITS[split]:
        with np.load(OUT/split/f's{seed}.npz') as d:
            these=d['action_names'].astype(str).tolist()
            if (names and names!=these) or list(d['menu_names'])!=list(MENU_NAMES) or int(d['scene'])!=seed:
                raise ValueError('Action ordering, menu or scenario mismatch')
            names=these
            if list(d['step'])!=list(range(4,200,10)):
                raise ValueError('Incomplete probe set')
            obs,actions,req,cap=(d[k] for k in ('obs','actions','req','cap'))
            for o,a in zip(obs,actions):
                np.testing.assert_array_equal(menu(o,req,cap,names)[0],a)
            x=candidate_features(obs,req,cap,actions,names)
            ok=d['feasible'].astype(bool)
            margin=d['margin_mbps']
            np.testing.assert_array_equal(ok,margin>=0)
            blocks.append((x,d['sum_mbps'],margin,ok))
    return tuple(np.concatenate(col) for col in zip(*blocks)),names


class CandidateModel(nn.Module):
    def __init__(self,method,dim):
        super().__init__()
        self.method=method
        width=24
        if method=='history_transformer':
            self.embed=nn.Linear(dim,width)
            self.time=nn.Parameter(torch.zeros(1,4,width))
            self.layer=nn.TransformerEncoderLayer(width,3,width*2,dropout=0,batch_first=True)
            self.head=nn.Linear(width,4)
        else:
            # For the registered 41 features, widths 28 and 44 yield exactly
            # the Transformer's 6,076 trainable parameters with no unused weights.
            if dim!=41:
                raise ValueError('Changed feature count requires rematching the control architecture')
            self.net=nn.Sequential(nn.Linear(dim*4,28),nn.ReLU(),nn.Linear(28,44),nn.ReLU(),nn.Linear(44,4))

    def forward(self,x):
        shape=x.shape[:2]
        if self.method=='current_mlp':
            x=x[:,:,-1:].expand(-1,-1,4,-1)
        if self.method!='history_transformer':
            return self.net(x.flatten(2))
        t=self.embed(x.flatten(0,1))+self.time
        return self.head(self.layer(t)[:,-1]).reshape(*shape,4)


def targets(data,gain_scale):
    _,rate,margin,ok=data
    z=np.arcsinh(margin/.5)
    return torch.from_numpy(np.stack(((rate-rate[:,:1])/gain_scale,z,z-z[:,:1],ok[:,:1]&~ok),axis=-1).astype('float32'))


def loss(pred,y,w):
    return F.smooth_l1_loss(pred[...,:3],y[...,:3])+F.binary_cross_entropy_with_logits(pred[...,3],y[...,3],pos_weight=w)


def tensors(data,stats):
    return torch.from_numpy((data[0]-np.array(stats['mean'],dtype='float32'))/np.array(stats['std'],dtype='float32'))


def fit_one(method,seed,tx,ty,vx,vy,w):
    torch.manual_seed(seed)
    model=CandidateModel(method,tx.shape[-1])
    opt=torch.optim.Adam(model.parameters(),lr=.001)
    rng=np.random.default_rng(seed)
    best=float('inf')
    curve=[]
    path=DIR/f'{method}_{seed}.pt'
    for epoch in range(20):
        model.train()
        train=[]
        for idx in np.array_split(rng.permutation(len(tx)),12):
            opt.zero_grad()
            obj=loss(model(tx[idx]),ty[idx],w)
            obj.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            train.append(float(obj.detach()))
        with torch.inference_mode():
            model.eval()
            v=float(loss(model(vx),vy,w))
        curve.append([float(np.mean(train)),v])
        if v<best:
            tmp=path.with_suffix('.tmp')
            torch.save(model.state_dict(),tmp)
            tmp.replace(path)
            best=v
    return dict(seed=seed,parameters=sum(p.numel() for p in model.parameters()),curve_train_val=curve,
                selected_epoch=int(np.argmin(np.array(curve)[:,1]))+1,sha256=digest(path))


def choose(pred,cap):
    # Ensembling converted the gain and margin axes back to physical units in predict.
    if cap==0:
        return np.zeros(len(pred),dtype=np.int64)
    risk=pred[:,:,3]+np.clip(-pred[:,:,1],0,1)
    score=np.where((risk<=cap)&(pred[:,:,0]>0),pred[:,:,0],-np.inf)
    score[:,0]=0
    return score.argmax(1)


def evaluate(choice,data):
    _,sr,_,ok=data
    a=np.arange(len(choice))
    good=ok[a,choice]
    common=good&ok[:,0]
    delta=sr[a,choice]-sr[:,0]
    return dict(modified=int((choice!=0).sum()),rescued=int((good&~ok[:,0]).sum()),
                harmed=int((~good&ok[:,0]).sum()),common_feasible=int(common.sum()),
                feasible_steps=int(good.sum()),sum_mbps=float(sr[a,choice].mean()),
                common_delta_mbps=float(delta[common].mean()) if common.any() else None)


class SwitchPolicy:
    def __init__(self,name):
        if name not in METHODS:
            raise ValueError(name)
        self.reg=json.loads((DIR/'frozen.json').read_text())
        if self.reg['source']!=digest(Path(__file__)) or self.reg['protocol']!=digest(DIR/'protocol.json'):
            raise ValueError('Policy code or protocol differs from freeze')
        self._initialize(name,self.reg)

    def _initialize(self,name,reg):
        self.name=name
        self.reg=reg
        self.nets=[]
        for meta in reg['methods'][name]['fits']:
            p=DIR/f'{name}_{meta["seed"]}.pt'
            if digest(p)!=meta['sha256']:
                raise ValueError(f'Changed checkpoint {p}')
            model=CandidateModel(name,len(reg['mean']))
            model.load_state_dict(torch.load(p,map_location='cpu',weights_only=True))
            self.nets.append(model.eval())

    @torch.inference_mode()
    def predict(self,x):
        tx=tensors((x,),self.reg)
        pred=torch.stack([net(tx) for net in self.nets])
        pred[:,:,:,3]=pred[:,:,:,3].sigmoid()
        pred=pred.mean(0).numpy()
        pred[:,:,0]=(pred[:,:,0]-pred[:,:1,0])*self.reg['gain_scale']
        return pred

    def decide(self,obs,req,cap,actions):
        x=candidate_features(obs,req,cap,actions,self.reg['action_names'])
        if len(x)!=1:
            raise ValueError('decide expects one online state')
        return int(choose(self.predict(x),self.reg['methods'][self.name]['risk_cap'])[0])


def main():
    torch.set_num_threads(1)
    paths=[OUT/s/f's{i}.npz' for s in ('train','val') for i in SPLITS[s]]
    files={p.relative_to(OUT).as_posix():digest(p) for p in paths}
    stamp=dict(source=digest(Path(__file__)),protocol=digest(DIR/'protocol.json'),
               collection_source=digest(ROOT/'scripts/nc_switch_data.py'),training_validation_files=files)
    dest=DIR/'frozen.json'
    if dest.exists():
        old=json.loads(dest.read_text())
        if any(old.get(k)!=v for k,v in stamp.items()):
            raise ValueError('Cached training artifact does not match code, protocol or data')
        for method in METHODS:
            SwitchPolicy(method)
        print('Verified frozen model hashes',flush=True)
        return
    tr,names=read_split('train')
    va,val_names=read_split('val')
    assert val_names==names
    latest=tr[0][:,:,-1]
    gain=tr[1]-tr[1][:,:1]
    reg=stamp|dict(action_names=names,menu_names=list(MENU_NAMES),mean=latest.mean((0,1)).tolist(),
            std=latest.std((0,1)).clip(.02).tolist(),gain_scale=max(1.,float(gain.std())),
            epochs=20,minibatches_per_epoch=12,training_scenes=list(SPLITS['train']),validation_scenes=list(SPLITS['val']),
            train_groups=len(tr[0]),val_groups=len(va[0]),methods={})
    tx,vx=tensors(tr,reg),tensors(va,reg)
    ty,vy=targets(tr,reg['gain_scale']),targets(va,reg['gain_scale'])
    f=float(ty[...,3].mean())
    w=torch.tensor(min(20.,max(1.,(1-f)/max(f,1e-8))))
    reg['training_harm_count']=int(ty[...,3].sum())
    reg['val_harm_count']=int(vy[...,3].sum())
    reg['harm_pos_weight']=float(w)
    validation={}
    for method in METHODS:
        fits=[fit_one(method,s,tx,ty,vx,vy,w) for s in SEEDS]
        rec=reg['methods'][method]=dict(fits=fits)
        p=SwitchPolicy.__new__(SwitchPolicy)
        p._initialize(method,reg)
        pred=p.predict(va[0])
        saved=[]
        for cap in CAPS:
            a=choose(pred,cap)
            saved.append(dict(risk_cap=cap,**evaluate(a,va)))
        clean=[r for r in saved if r['harmed']<=int(.01*va[3][:,0].sum()) and r['rescued']>=r['harmed']]
        best=max(clean,key=lambda r:(r['common_delta_mbps'],-r['risk_cap']))
        rec.update(risk_cap=best['risk_cap'],validation=best,calibration=saved)
        validation[method]=choose(pred,rec['risk_cap'])
        print(method,best,flush=True)
    dump(dest,reg)
    for method in METHODS:
        p=SwitchPolicy(method)
        with np.load(paths[len(SPLITS['train'])]) as d:
            assert p.decide(d['obs'][0],d['req'],d['cap'],d['actions'][0])==validation[method][0]
    np.savez_compressed(DIR/'validation_choices.npz',**validation)


if __name__=='__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
