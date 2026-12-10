"""Frozen development experiment separating single-UE targeting, action choice, and gate effects."""
from argparse import ArgumentParser, Namespace
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import csv
import hashlib
import json
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.fit_qos_candidates import DATA, MODELS, SEEDS, SPLITS, LoadedPolicy, dump, features
from scripts.collect_qos_candidates import CONFIG, IICMSMobileDiscreteActionEnv, Schedule, radio_label
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

OUT=DATA/'focus'
NAMES=('reported_weakest','current','aligned_history')
PANEL=range(514000,514020)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tokens(obs,req,cap):
    x=np.asarray(obs).reshape(-1,30,4,16)
    ids=x[:,:,:,11:].astype('int32')
    curr=ids[:,:,-1,:]
    match=(curr[:,:,None,:,None]==ids[:,:,:,None,:])&(curr[:,:,None,:,None]>0)
    seen=match.any(-1)
    capacity=np.asarray(cap)[(curr-1).clip(min=0)][:,:,None,:]
    ap=np.stack(((match*x[:,:,:,None,1:6]).sum(-1),
                 (match*x[:,:,:,None,6:11]).sum(-1)*100/capacity,
                 capacity*seen/300,seen),-1)
    req=np.broadcast_to(np.asarray(req)[None,:,None],x.shape[:3])
    return np.concatenate((np.log1p(x[:,:,:,0]*100/req)[...,None],req[...,None],
                           ap.reshape(*x.shape[:3],20)),axis=-1).astype('float32')


def samples(split):
    xs,ys=[],[]
    for sid in SPLITS[split]:
        with np.load(DATA/split/f's{sid}.npz') as d:
            xs.append(tokens(d['obs'],d['req_mbps'],d['cap_mbps']))
            ys.append((1-d['base_rates_mbps']/d['req_mbps']).clip(min=0).astype('float32'))
    return np.concatenate(xs),np.concatenate(ys)


class Ranker(nn.Module):
    def __init__(self):
        super().__init__()
        self.model=nn.Sequential(nn.Linear(4*22,48),nn.ReLU(),nn.Linear(48,48),nn.ReLU(),nn.Linear(48,2))

    def forward(self,x,current):
        if current:
            x=x[:,:,-1:].expand(-1,-1,4,-1)
        return self.model(x.flatten(2))


def objective(pred,y,posw):
    fail=(y>0).float()
    return (F.binary_cross_entropy_with_logits(pred[...,0],fail,pos_weight=posw)+
            ((torch.sigmoid(pred[...,1])-y).square()*(1+fail*(posw-1))).mean())


def fit():
    x,y=samples('train')
    vx,vy=samples('val')
    mean=x[:,:,-1].mean((0,1))
    std=x[:,:,-1].std((0,1)).clip(.02)
    posw=torch.tensor(min(100,(y==0).sum()/(y>0).sum()),dtype=torch.float32)
    meta=dict(mean=mean.tolist(),std=std.tolist(),training_positive_ue=int((y>0).sum()),
              validation_positive_ue=int((vy>0).sum()),training_rows=y.size,validation_rows=vy.size,
              positive_weight=float(posw),fits={},protocol_sha256=sha(OUT/'protocol.json'),
              action_assets={p.name:sha(p) for p in [MODELS/'policy.json',*[MODELS/f'current_mlp_{s}.pt' for s in SEEDS]]})
    xt=torch.from_numpy((x-mean)/std)
    vt=torch.from_numpy((vx-mean)/std)
    yt=torch.from_numpy(y)
    vyt=torch.from_numpy(vy)
    for name in NAMES[1:]:
        for seed in SEEDS:
            torch.manual_seed(seed)
            rng=np.random.default_rng(seed)
            net=Ranker()
            opt=torch.optim.Adam(net.parameters(),lr=.001)
            history=[]
            best=float('inf')
            for ep in range(20):
                net.train()
                for idx in np.array_split(rng.permutation(len(x)),10):
                    opt.zero_grad()
                    loss=objective(net(xt[idx],name=='current'),yt[idx],posw)
                    loss.backward()
                    opt.step()
                with torch.inference_mode():
                    val=float(objective(net(vt,name=='current'),vyt,posw))
                history.append(val)
                if val<best:
                    best=val
                    torch.save(net.state_dict(),OUT/f'{name}_{seed}.pt')
            meta['fits'][f'{name}_{seed}']=dict(validation=history,selected=int(np.argmin(history))+1,
                sha256=sha(OUT/f'{name}_{seed}.pt'),parameters=sum(p.numel() for p in net.parameters()))
    dump(OUT/'weights.json',meta)


class FocusSelector:
    def __init__(self):
        reg=json.loads((OUT/'weights.json').read_text())
        self.mean=np.array(reg['mean'],dtype='float32')
        self.std=np.array(reg['std'],dtype='float32')
        self.nets={name:[] for name in NAMES[1:]}
        for name,nets in self.nets.items():
            for seed in SEEDS:
                model=Ranker()
                model.load_state_dict(torch.load(OUT/f'{name}_{seed}.pt',weights_only=True,map_location='cpu'))
                nets.append(model.eval())

    @torch.inference_mode()
    def select(self,obs,req,cap):
        x=np.asarray(obs).reshape(1,30,4,16)
        scores=tokens(x,req,cap)
        t=torch.from_numpy((scores-self.mean)/self.std)
        indices={'reported_weakest':int(np.argmin(x[0,:,-1,0]*100/req))}
        for name,nets in self.nets.items():
            values=sum(torch.sigmoid(net(t,name=='current')).mean(-1) for net in nets)
            indices[name]=int(values[0].argmax().item())
        return indices


def run_scene(sid):
    torch.set_num_threads(1)
    targeting=FocusSelector()
    policy=LoadedPolicy('current_mlp')
    settings=json.loads(CONFIG.read_text())['environment']|dict(seed=sid,ue_speed=15,num_aps=30)
    out=[]
    for variant in ('common',*NAMES):
        env=IICMSMobileDiscreteActionEnv()
        env.configure(Namespace(**settings))
        obs=env.reset()
        core=env.env
        radio=core._radio
        req=core._rate_req_mbps
        cap=core.backhaul_caps/1e6
        draw=radio.channel_pair
        def capture(*args):
            capture.pair=draw(*args)
            return capture.pair
        radio.channel_pair=capture
        base=core.action_names.index('CB_L5')
        assert base==policy.base
        joint=np.full(30,base)
        enc=np.eye(9)
        digest=hashlib.sha256()
        for t in range(200):
            chosen=targeting.select(obs,req,cap)
            active=NAMES if variant=='common' else (variant,)
            focus=np.array([chosen[m] for m in active])
            inputs,risk=features(np.repeat(obs.reshape(1,30,4,16),len(focus),axis=0),req,cap,focus)
            gate=bool(risk[0]>policy.reg['cuts']['threshold'])
            _,proposal=policy.scores(inputs,risk)
            joint.fill(base)
            if variant!='common' and gate:
                joint[focus[0]]=proposal[0]
            # Snapshot candidate assignments before advancing the channel.
            order=core._candidate_ap_order().copy()
            base_cls=core._clusters_for_actions(np.full(30,base))
            base_modes=np.full(30,core.joint_actions[base][0])
            def sched(u,a):
                modes=base_modes.copy()
                clusters=list(base_cls)
                modes[u]=core.joint_actions[a][0]
                clusters[u]=order[u,core.joint_action_cluster_ranks[a]]
                return Schedule.from_clusters(modes,clusters,core.ap_num)
            obs=env.step_compact(enc[joint])[0]
            est,actual=capture.pair
            digest.update(actual.tobytes())
            actual_rates=core._last_physical_metrics['rate']/1e6
            carried=actual_rates@core._last_physical_metrics['served_by_ap']
            assert np.all(carried<=cap/radio.params.paper_xi+1e-8)
            cache={(0,base):actual_rates} if variant=='common' or not gate else {}
            def rates(u,a):
                key=(0,base) if a==base else (int(u),int(a))
                if key not in cache:
                    cache[key]=radio_label(est,actual,sched(u,a),radio)[1]
                return cache[key]
            baseline=rates(0,base)
            fail=bool((baseline<req).any())
            for name,u,a in zip(active,focus,proposal):
                potential=rates(u,a) if variant=='common' else None
                deployed=(potential if gate else baseline) if variant=='common' else actual_rates
                ok=bool((deployed>=req).all())
                possible=(any((rates(u,k)>=req).all() for k in range(9)) if variant=='common' and fail else None)
                out.append(dict(scenario=sid,step=t,trajectory=variant,selector=name,ue=int(u),action=int(a),
                        gate=int(gate),base_fail=int(fail),selected_failing_ue=int(baseline[u]<req[u]),
                        focus_repairable=None if possible is None else int(possible),
                        ungated_rescue=None if potential is None else int(fail and (potential>=req).all()),
                        rescued=int(fail and ok),destroyed=int(not fail and not ok),delivered_ok=int(ok),
                        sum_mbps=float(deployed.sum()),baseline_sum_mbps=float(baseline.sum())))
        checksum=digest.hexdigest()
        if variant=='common':
            first=checksum
        assert checksum==first
        env.close()
    dump(OUT/'cells'/f's{sid}.json',out)
    return sid


def csv_out(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def summarize():
    allrows=[]
    scenes=[]
    for sid in PANEL:
        cell=json.loads((OUT/'cells'/f's{sid}.json').read_text())
        assert len(cell)==1200
        allrows.extend(cell)
        for path in ('common','closed'):
            for name in NAMES:
                group=[r for r in cell if r['selector']==name and r['trajectory']==('common' if path=='common' else name)]
                assert [r['step'] for r in group]==list(range(200))
                info={k:sum((r[k] or 0) for r in group) for k in ['base_fail','gate','selected_failing_ue',
                    'focus_repairable','ungated_rescue','rescued','destroyed','delivered_ok']}
                if path=='closed':
                    for k in ('focus_repairable','ungated_rescue'):
                        info[k]=None
                scenes.append(dict(scenario=sid,path=path,selector=name,**info,full=int(info['delivered_ok']==200),
                     sum_mbps=np.mean([r['sum_mbps'] for r in group]),baseline_sum_mbps=np.mean([r['baseline_sum_mbps'] for r in group])))
    csv_out('slots.csv',allrows)
    csv_out('scenarios.csv',scenes)
    res=[]
    intervals={}
    boots=np.random.default_rng(727013).integers(0,len(PANEL),(10000,len(PANEL)))
    for path in ('common','closed'):
        def vals(name,k):
            return np.asarray([r[k] for r in scenes if r['path']==path and r['selector']==name])
        for name in NAMES:
            group=[r for r in scenes if r['path']==path and r['selector']==name]
            d={}
            for k in group[0]:
                if k in ('scenario','path','selector'):
                    continue
                v=vals(name,k)
                d[k]=None if group[0][k] is None else (float(v.mean()) if k.endswith('mbps') else int(v.sum()))
            res.append(dict(path=path,selector=name,**d))
        intervals[path]={}
        for k in ['selected_failing_ue','rescued','destroyed','full','sum_mbps']:
            h=vals('aligned_history',k)
            c=vals('current',k)
            den=vals('current','base_fail') if path=='common' and k in ('selected_failing_ue','rescued') else np.full(len(h),1 if k in ('full','sum_mbps') else 200)
            b=(h-c)[boots].sum(1)/den[boots].sum(1).clip(1)
            intervals[path][k]=[float((h-c).sum()/den.sum()),*map(float,np.percentile(b,[2.5,97.5]))]
    csv_out('summary.csv',res)
    dump(OUT/'intervals.json',intervals)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--fit-only',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(1)
    source=ROOT/'configs/qos_focus_protocol.json'
    published=OUT/'protocol.json'
    OUT.mkdir(parents=True,exist_ok=True)
    if published.exists() and json.loads(published.read_text())!=json.loads(source.read_text()):
        raise ValueError('The cached targeting protocol differs from the registered configuration')
    if not published.exists():
        published.write_bytes(source.read_bytes())
    if not (OUT/'weights.json').exists():
        fit()
    reg=json.loads((OUT/'weights.json').read_text())
    if sha(published) != reg['protocol_sha256']:
        raise ValueError('The targeting model was fitted under another protocol')
    for f,digest in reg['action_assets'].items():
        if sha(MODELS/f) != digest:
            raise ValueError(f'Frozen action asset changed: {f}')
    for name, fit_result in reg['fits'].items():
        if sha(OUT / f'{name}.pt') != fit_result['sha256']:
            raise ValueError(f'Frozen selector weights changed: {name}')
    if args.fit_only:
        return
    tasks=[s for s in PANEL if not (OUT/'cells'/f's{s}.json').exists()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for job in as_completed([pool.submit(run_scene,s) for s in tasks]):
            print(job.result(),flush=True)
    summarize()


if __name__=='__main__':
    main()
