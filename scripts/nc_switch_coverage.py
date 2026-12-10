"""Post-hoc training-quantile coverage calibration using 522000--522015 closed loops only."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.nc_switch_policy import DIR, METHODS, OUT, SwitchPolicy, candidate_features, choose, digest, dump, read_split
from scripts.nc_switch_data import CONFIG, IICMSMobileDiscreteActionEnv, STEPS, SPLITS, menu
import numpy as np
import torch

DEST=OUT/'coverage'
FRACTIONS=(0,.01,.05,.15,.33,.66,1.)


def register():
    DEST.mkdir(parents=True,exist_ok=True)
    registration=dict(exploratory=True,reason='Proposed after seeing original 522000 validation caps. Original policies retained.',
        original_freeze_sha256=digest(DIR/'frozen.json'),source_sha256=digest(Path(__file__)),
        training=list(SPLITS['train']),validation=list(SPLITS['val']),fractions=FRACTIONS,
        score='minimum original harm probability + clipped negative transformed margin over non-NC candidates with positive predicted gain',
        thresholds='ceil(target fraction * all training groups)-th score. Zero explicitly forces NC; last cap=2 includes all eligible states.',
        selection='zero loss of previously feasible NC trajectories, maximize count of full feasible trajectories, then maximize paired throughput difference on common fully feasible trajectories, then minimize nominal coverage',
        data_sha256={f'{s}/s{i}.npz':digest(OUT/s/f's{i}.npz') for s in ('train','val') for i in SPLITS[s]})
    regpath=DEST/'registration.json'
    if regpath.exists() and json.loads(regpath.read_text())!=json.loads(json.dumps(registration)):
        raise ValueError('Existing registration differs')
    dump(regpath,registration)


def thresholds():
    tr,_=read_split('train')
    out={}
    for name in METHODS:
        model=SwitchPolicy(name)
        pred=model.predict(tr[0])
        risk=pred[:,1:,3]+np.clip(-pred[:,1:,1],0,1)
        best=np.where(pred[:,1:,0]>0,risk,np.inf).min(1)
        ordered=np.sort(best)
        cut=[0]+[float(min(2,ordered[int(np.ceil(q*len(best)))-1])) for q in FRACTIONS[1:-1]]+[2.]
        out[name]=dict(caps=cut,achieved_training=[float((choose(pred,c)!=0).mean()) for c in cut])
    dump(DEST/'training_thresholds.json',out)


class CoveragePolicy(SwitchPolicy):
    def __init__(self,name):
        super().__init__(name)
        freeze=json.loads((DEST/'frozen.json').read_text())
        if freeze['source_sha256']!=digest(Path(__file__)) or freeze['original_freeze_sha256']!=digest(DIR/'frozen.json'):
            raise ValueError('Coverage freeze or original checkpoint registration changed')
        self.cap=freeze['selected'][name]['cap']

    def decide(self,obs,req,cap,actions):
        if self.cap==0:
            return 0
        x=candidate_features(obs,req,cap,actions,self.reg['action_names'])
        if len(x)!=1:
            raise ValueError('Expected one decision')
        return int(choose(self.predict(x),self.cap)[0])


def cell(task):
    method,sid=task
    if sid not in SPLITS['val']:
        raise ValueError('Unauthorized validation case')
    torch.set_num_threads(1)
    caps=json.loads((DEST/'training_thresholds.json').read_text())[method]['caps']
    policy=SwitchPolicy(method)
    settings=json.loads(CONFIG.read_text())['environment']|dict(seed=sid,ue_speed=15,num_aps=30)
    envs=[]
    hist=[]
    for _ in caps:
        env=IICMSMobileDiscreteActionEnv()
        env.configure(argparse.Namespace(**settings))
        hist.append(env.reset().reshape(30,4,16))
        envs.append(env)
    q=envs[0].env._rate_req_mbps.copy()
    cap=envs[0].env.backhaul_caps.copy()/1e6
    enc=np.eye(9)
    rates=np.zeros((len(caps),200))
    good=np.zeros_like(rates,dtype=bool)
    picks=np.zeros_like(rates,dtype=int)
    names=policy.reg['action_names']
    for t in range(200):
        acts=[menu(o,q,cap,names)[0] for o in hist]
        x=candidate_features(np.stack(hist),q,cap,np.stack(acts),names)
        preds=policy.predict(x)
        for j,(env,c) in enumerate(zip(envs,caps)):
            act=int(choose(preds[j:j+1],c)[0])
            picks[j,t]=act
            hist[j]=env.step_compact(enc[acts[j][act]])[0].reshape(30,4,16)
            core=env.env
            metrics=core._last_physical_metrics
            delivered=metrics['rate']/1e6
            rates[j,t]=delivered.sum()
            ap_ok=np.all(delivered@metrics['served_by_ap']<=cap/core.paper_parameters.paper_xi+1e-8)
            good[j,t]=bool(ap_ok and (delivered>=q).all())
    for env in envs:
        env.close()
    with np.load(OUT/'val'/f's{sid}.npz') as d:
        np.testing.assert_allclose(rates[0,list(STEPS)],d['sum_mbps'][:,0],rtol=1e-11,atol=1e-8)
        np.testing.assert_array_equal(good[0,list(STEPS)],d['feasible'][:,0])
    path=DEST/'cells'/f'{method}_s{sid}.npz'
    path.parent.mkdir(exist_ok=True)
    tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,rate=rates,ok=good,pick=picks,method=method,sid=sid,
                        registration_sha256=digest(DEST/'registration.json'))
    tmp.replace(path)
    return task


def summarize():
    rows=[]
    selected={}
    thresholds=json.loads((DEST/'training_thresholds.json').read_text())
    for name in METHODS:
        groups=[]
        for sid in SPLITS['val']:
            with np.load(DEST/'cells'/f'{name}_s{sid}.npz') as d:
                if str(d['registration_sha256'])!=digest(DEST/'registration.json') or int(d['sid'])!=sid:
                    raise ValueError('Mismatched cached cell')
                groups.append([d[k] for k in ('rate','ok','pick')])
        rates,ok,picks=map(np.stack,zip(*groups))
        full=ok.all(-1)
        candidates=[]
        for j,q in enumerate(FRACTIONS):
            common=full[:,0]&full[:,j]
            delta=rates[:,j].mean(-1)-rates[:,0].mean(-1)
            row=dict(method=name,coverage=q,cap=thresholds[name]['caps'][j],
                     training_achieved=thresholds[name]['achieved_training'][j],
                     actual_switch_fraction=float((picks[:,j]!=0).mean()),feasible_steps=int(ok[:,j].sum()),
                     full_trajectories=int(full[:,j].sum()),lost_nc_full=int((full[:,0]&~full[:,j]).sum()),
                     new_full=int((~full[:,0]&full[:,j]).sum()),common_full=int(common.sum()),
                     common_full_delta_mbps=float(delta[common].mean()) if common.any() else None,
                     descriptive_sum_mbps=float(rates[:,j].mean()))
            rows.append(row)
            if not row['lost_nc_full']:
                candidates.append(row)
        selected[name]=max(candidates,key=lambda r:(r['full_trajectories'],
                           r['common_full_delta_mbps'] if r['common_full_delta_mbps'] is not None else -np.inf,-r['coverage']))
    with (DEST/'validation.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    dump(DEST/'frozen.json',dict(selected=selected,source_sha256=digest(Path(__file__)),
          original_freeze_sha256=digest(DIR/'frozen.json'),registration_sha256=digest(DEST/'registration.json'),
          calibration_csv_sha256=digest(DEST/'validation.csv')))
    for name in METHODS:
        CoveragePolicy(name)
        print(selected[name],flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args()
    torch.set_num_threads(1)
    register()
    thresholds()
    todo=[(m,s) for s in SPLITS['val'] for m in METHODS if not (DEST/'cells'/f'{m}_s{s}.npz').exists()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for job in as_completed([pool.submit(cell,t) for t in todo]):
            print(job.result(),flush=True)
    summarize()


if __name__=='__main__':
    main()
