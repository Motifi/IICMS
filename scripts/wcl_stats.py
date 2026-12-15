"""Registered trajectory-level inference for the paired CoMP mobility trials."""
import argparse
import csv
from math import comb
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np

from scripts.peer_control import PEAKS, digest, write
from scripts.wcl_data import PLAN
from scripts.wcl_eval import check_pairing, fingerprint, tasks, verify
from scripts.wcl_policy import read


METRICS = ('mbps','p05','qos','jt','cb','nc','change','tx0','tx1','tx2',
           'data','dl_ctl','ul_ctl','extra_dl','drop','copies','air','decision_ms','decision_p95_ms')


def csv_table(path, rows):
    with path.open('w',newline='',encoding='utf8') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_rows(root, *, traces=True):
    meta = read(root/'completed.json')
    if (not meta['paired'] or not meta['verified'] or
            set(meta['hashes']) != {'config.json','source_sha256.json','results.csv'}):
        raise ValueError('Unverified trials')
    for file,sha in meta['hashes'].items():
        if digest(root/file) != sha:
            raise ValueError(f'Changed trial manifest {file}')
    cfg = read(root/'config.json')
    key = fingerprint([read(root/'source_sha256.json'),cfg])
    if (key!=meta['trial'] or cfg['execution']!='deterministic' or cfg['period']!=10
            or cfg['protocol']!='wcl-trials-v2'):
        raise ValueError('Wrong protocol')
    with (root/'results.csv').open(encoding='utf8', newline='') as f:
        rows = list(csv.DictReader(f))
    planned = tasks(root,cfg,key,None)
    if len(rows) != meta['traces'] or len(rows) != len(planned):
        raise ValueError('Incomplete trials')
    for row,t in zip(rows,planned):
        _,arm,i,v,steps = t[:5]
        if (row['name']!=arm['name'] or int(row['seed'])!=arm['seed'] or int(row['layout'])!=i
                or int(row['speed'])!=v or int(row['steps'])!=steps or row['trial']!=key):
            raise ValueError('Incompatible trial order or signature')
        if traces:
            r = verify(t,True)
            if row != {k:str(x) if x is not None else '' for k,x in r.items()}:
                raise ValueError('Summary differs from trajectory')
    check_pairing(rows)
    return cfg,rows


def panel(cfg, rows):
    """Return metric -> policy -> [speed, seed, layout] without duplicating fixed controls."""
    names = [recipe['name'] for recipe in cfg['recipes']]
    speeds, seeds, layout = cfg['speeds'],cfg['train_seeds'],cfg['layouts']
    if (any(not s or len(set(s))!=len(s) for s in [names,speeds,seeds,layout]) or
            sorted(speeds)!=speeds or not set(arm['name'] for arm in cfg['arms'])==set(names)):
        raise ValueError('Invalid study axes')
    expected = {n:[arm['seed'] for arm in cfg['arms'] if arm['name']==n] for n in names}
    if any(ids not in ([0],seeds) for ids in expected.values()):
        raise ValueError('Missing or duplicated policy seed')
    data = {n:np.full((len(speeds),len(expected[n]),len(layout),len(METRICS)),np.nan) for n in names}
    for row in rows:
        n = row['name']
        if n not in data:
            raise ValueError('Unregistered policy')
        pos = speeds.index(int(row['speed'])),expected[n].index(int(row['seed'])),layout.index(int(row['layout']))
        x = np.array([float(row[k]) for k in METRICS])
        if np.isfinite(data[n][pos]).any() or not np.isfinite(x).all() or x[0]<=0:
            raise ValueError('Repeated or invalid observation')
        data[n][pos] = x
    if any(not np.isfinite(x).all() for x in data.values()):
        raise ValueError('Incomplete panel')
    return {key:{n:arr[...,j] for n,arr in data.items()} for j,key in enumerate(METRICS)}


def bootstrap(rates, draws, seed, *, independent=False):
    """Same layout and speed resampling for all arms. Singletons have no seed variance."""
    if draws<=0 or seed<0:
        raise ValueError('Invalid bootstrap parameters')
    rng = np.random.default_rng(seed)
    s = max(x.shape[1] for x in rates.values())
    v,_,m = next(iter(rates.values())).shape
    seeds = rng.multinomial(s,np.full(s,1/s),draws)
    sites = rng.multinomial(m,np.full(m,1/m),draws)
    out = {}
    for n,x in rates.items():
        if x.shape == (v,1,m):
            out[n] = (x[:,0] @ sites.T)/m
        elif x.shape == (v,s,m):
            weights = rng.multinomial(s,np.full(s,1/s),draws) if independent else seeds
            out[n] = np.einsum('bs,vsl,bl->vb',weights,x,sites,optimize=True)/(s*m)
        else:
            raise ValueError('Non-crossed data')
    return out


def retention(x,speeds):
    """Ratio of means, recomputed after each paired draw."""
    if len(speeds)<2 or speeds[-1]<=speeds[0] or np.any(x[0]<=0):
        raise ValueError('Need a positive reference and an ordered speed sweep')
    ratio = x/x[0]
    return 100*ratio[-1],100*np.trapz(ratio,x=speeds,axis=0)/(speeds[-1]-speeds[0])


def ci(key,val,replicates):
    lo,hi = np.percentile(replicates,[2.5,97.5])
    return {key:float(val),key+'_lo':float(lo),key+'_hi':float(hi)}


def sign_tail(values):
    """One-sided exact sign test of a layout win, conditioning on the trained agents."""
    n = int(np.count_nonzero(values))
    wins = int(np.count_nonzero(values>0))
    return sum(comb(n,k) for k in range(wins,n+1))/(2**n)


def robustness(proposed,control):
    """Descriptive stress checks on [seed, layout], retaining all fitted agents."""
    by_site = proposed.mean(0)-control.mean(0)
    # The most adverse pair of available training seeds. Each seed is averaged
    # across the *same* layouts before taking the min and max.
    worst = proposed.mean(1).min()-control.mean(1).max()
    # Leave out the site that is most favorable to the proposed policy.
    drop = (by_site.sum()-by_site.max())/(len(by_site)-1) if len(by_site)>1 else None
    return dict(sign_p=sign_tail(by_site),worst_seed_pair_mbps=float(worst),
                min_leave_one_layout_mbps=None if drop is None else float(drop))


def compare(data,speeds,selected,primary,draws,seed):
    """Separate predeclared mean and speed families. Other intervals are descriptive."""
    x = data['mbps']
    if (selected not in x or not primary or len(set(primary))!=len(primary)
            or selected in primary or not set(primary)<=x.keys()):
        raise ValueError('Invalid primary contrasts')
    mu = {n:arr.mean((1,2)) for n,arr in x.items()}
    samples = bootstrap(x,draws,seed)
    sensitivity = bootstrap(x,draws,seed,independent=True)
    base = selected
    by_speed, by_method, contrasts, changes = [], [], [], []
    scales = len(speeds)
    controls = len(x)-1
    for n in x:
        end,area = retention(mu[n],speeds)
        r_end,r_area = retention(samples[n],speeds)
        by_method.append(dict(name=n,**ci('mbps',mu[n].mean(),samples[n].mean(0)),
                              **ci('retention_pct',end,r_end),**ci('auc_pct',area,r_area),
                              **{k:float(value[n].mean()) for k,value in data.items() if k!='mbps'}))
        for i,v in enumerate(speeds):
            by_speed.append(dict(name=n,speed=v,**ci('mbps',mu[n][i],samples[n][i]),
                **ci('retention_pct',100*mu[n][i]/mu[n][0],100*samples[n][i]/samples[n][0]),
                **{k:float(value[n][i].mean()) for k,value in data.items() if k!='mbps'}))
        if n==base:
            continue
        diff = mu[base]-mu[n]
        paired = samples[base]-samples[n]
        independent = sensitivity[base]-sensitivity[n]
        layouts = x[base].mean(1)-x[n].mean(1)
        for i,v in enumerate([*speeds,'mean']):
            def reduce(z):
                return z.mean(0) if i==scales else z[i]
            def lower(z,family):
                return float(np.quantile(reduce(z),.05/(family*(1 if i==scales else scales))))
            dl = reduce(layouts)
            primary_lower = lower(paired,len(primary)) if n in primary else None
            contrasts.append(dict(method=base,control=n,speed=v,
                **ci('delta_mbps',reduce(diff),reduce(paired)),
                **ci('relative_pct',100*reduce(diff)/reduce(mu[n]),100*reduce(paired)/reduce(samples[n])),
                primary_lcb=primary_lower,all_controls_lcb=lower(paired,controls),
                independent_seed_lcb=lower(independent,controls),
                **robustness(reduce(x[base]),reduce(x[n])),
                wins=int((dl>0).sum()),ties=int((dl==0).sum()),layouts=len(dl),
                worst_layout_mbps=float(dl.min()),best_layout_mbps=float(dl.max())))
        b_end,b_area = retention(mu[base],speeds)
        rb_end,rb_area = retention(samples[base],speeds)
        changes.append(dict(method=base,control=n,**ci('retention_pp',b_end-end,rb_end-r_end),
                            **ci('auc_pp',b_area-area,rb_area-r_area),
                            retention_all_lcb=float(np.quantile(rb_end-r_end,.05/(2*controls))),
                            auc_all_lcb=float(np.quantile(rb_area-r_area,.05/(2*controls)))))
    return dict(methods=by_method,speeds=by_speed,contrasts=contrasts,retention=changes)


def validation(data,speeds,selected,primary):
    if speeds != [3,15,30] or len(primary)!=3 or len(set([selected,*primary]))!=4:
        raise ValueError('Unexpected validation protocol')
    mu = {n:arr.mean((1,2)) for n,arr in data['mbps'].items()}
    chosen = mu[selected]
    gaps = {n:(chosen-mu[n]).tolist() for n in primary}
    old,greedy,pred = primary
    retention_gain = 100*(chosen[-1]/chosen[0]-mu[old][-1]/mu[old][0])
    passed = all(min(gaps[n])>0 for n in [old,greedy]) and np.mean(gaps[pred])>0 and retention_gain>0
    return dict(selected=selected, controls=list(primary), delta_mbps=gaps, retention_pp=float(retention_gain),
                passed=bool(passed), means={n:x.tolist() for n,x in mu.items()})


def diagnostics(data,speeds,selected,draws,seed):
    """Marginal paired intervals for tail performance and resource consumption."""
    rows = []
    for metric,factor,unit in [('p05',1.,'Mbps'),('qos',100.,'pp'),('change',100.,'pp'),
                               ('drop',1.,'Mbps'),('copies',1.,'Mbps'),('dl_ctl',1.,'Mbps'),
                               ('ul_ctl',1.,'Mbps'),('data',1.,'Mbps'),('jt',100.,'pp')]:
        values = data[metric]
        reps = bootstrap(values,draws,seed)
        for n in values:
            if n==selected:
                continue
            point = (values[selected].mean((1,2))-values[n].mean((1,2)))*factor
            draws_diff = (reps[selected]-reps[n])*factor
            for i,v in enumerate([*speeds,'mean']):
                def reduce(x):
                    return x.mean(0) if v=='mean' else x[i]
                rows.append(dict(method=selected,control=n,speed=v,metric=metric,unit=unit,
                                 **ci('delta',reduce(point),reduce(draws_diff))))
    return rows


def accounting(data,speeds,draws,seed):
    """Resource ratios of total bits, recomputed within each bootstrap sample.

    Copies count every delivered replica. Served payload can also include
    invalidations or data still in flight. UL and DL have separate budgets.
    """
    per = {k:{n:v.mean((1,2)) for n,v in data[k].items()}
           for k in ('mbps','copies','data','dl_ctl','air')}
    boot = {k:bootstrap(data[k],draws,seed) for k in per}
    rows = []
    for n in per['mbps']:
        for i,speed in enumerate([*speeds,'mean']):
            def ratios(values):
                def value(k):
                    x = values[k][n]
                    return x[i] if i<len(speeds) else x.mean(0)
                rate = value('mbps')
                return dict(delivered_copies_per_bit=value('copies')/rate,
                            served_payload_per_bit=value('data')/rate,
                            downlink_per_bit=(value('data')+value('dl_ctl'))/rate,
                            delivery_to_air_pct=100*rate/value('air'))
            point,replicas = ratios(per),ratios(boot)
            row = dict(name=n,speed=speed)
            for key,value in point.items():
                row.update(ci(key,value,replicas[key]))
            rows.append(row)
    return rows


FACTORIAL = ('greedy','greedy-predict','greedy-single','matched-greedy','graph')


def factorial_effects(rates):
    """Two orders of adding the pilot and radio packages, with the actor last.

    The spatial package includes the leakage directions, projected power
    and removal of redundant CB requests. No decomposition within this
    package is implied. Every identity holds separately for each draw.
    """
    a,b,c,d,e = (rates[n] for n in FACTORIAL)
    pilot = ((b-a)+(d-c))/2
    radio = ((c-a)+(d-b))/2
    return dict(pilot_on_reference=b-a,pilot_on_full=d-c,radio_on_single=c-a,
                radio_on_prediction=d-b,interaction=d-c-b+a,pilot_average=pilot,
                radio_average=radio,controller=e-d,combined=e-a)


def factorial(cfg,data,draws,seed):
    """Descriptive paired differences for a matched 2 x 2 greedy experiment."""
    recipes = {r['name']:r for r in cfg['recipes']}
    reference = dict(spatial='reference',allocation='equal')
    full = dict(precoder=dict(spatial='full'),suppress_cb=True)
    for k,n in enumerate(FACTORIAL[:4]):
        spec = dict(name=n,start='greedy')
        spec.update(full if k>=2 else dict(precoder=reference))
        spec.update(dict(predictor='calibrated') if k%2 else dict(taps=0))
        if recipes[n]!=spec:
            raise ValueError(f'Unmatched radio conditions for {n}')
    proposal = {k:v for k,v in recipes['graph'].items() if k not in ('name','start','inertia')}
    if proposal!=dict(full,predictor='calibrated'):
        raise ValueError('The deployment comparison must hold the radio fixed')
    rows = []
    for metric,scale,unit in [('mbps',1.,'Mbps'),('p05',1.,'Mbps'),('qos',100.,'pp'),
                              ('dl_ctl',1.,'Mbps'),('drop',1.,'Mbps')]:
        x = {n:data[metric][n] for n in FACTORIAL}
        point = factorial_effects({n:a.mean((1,2))*scale for n,a in x.items()})
        resampled = bootstrap(x,draws,seed)
        estimates = factorial_effects({n:a*scale for n,a in resampled.items()})
        for i,speed in enumerate([*cfg['speeds'],'mean']):
            def value(z):
                return z.mean(0) if speed=='mean' else z[i]
            for name,delta in point.items():
                rows.append(dict(metric=metric,unit=unit,speed=speed,contrast=name,
                                 **ci('delta',value(delta),value(estimates[name]))))
    return rows


def matched_history(cfg,rates,draws,seed):
    """Separate a change of controller from a tripling of pilot history."""
    recipes = {r['name']:r for r in cfg['recipes']}
    subset = {}
    for n,k in [('st-adapt','st-long'),('graph','graph-long')]:
        if recipes[n].get('taps',64)!=64 or recipes[k]!=dict(recipes[n],name=k,taps=192):
            raise ValueError('A paired history control must change only the filter length')
        subset[n],subset[k] = rates[n],rates[k]
    def contrasts(x):
        g,s = x['graph'],x['st-adapt']
        h,t = x['graph-long'],x['st-long']
        return dict(controller_64=g-s,controller_192=h-t,history_st=t-s,history_graph=h-g,
                    interaction=h-t-g+s)
    point = contrasts({n:x.mean((1,2)) for n,x in subset.items()})
    samples = contrasts(bootstrap(subset,draws,seed))
    rows = []
    for i,v in enumerate([*cfg['speeds'],'mean']):
        def reduce(z):
            return z.mean(0) if v=='mean' else z[i]
        for name,x in point.items():
            rows.append(dict(contrast=name,speed=v,**ci('delta_mbps',reduce(x),reduce(samples[name]))))
    return rows


def analyse(root,output,selected,primary):
    cfg,rows = load_rows(root)
    data = panel(cfg,rows)
    s = read(PLAN)['confirmation']['bootstrap']
    results = compare(data,cfg['speeds'],selected,primary,s['draws'],s['seed'])
    results['diagnostics'] = diagnostics(data,cfg['speeds'],selected,s['draws'],s['seed'])
    results['accounting'] = accounting(data,cfg['speeds'],s['draws'],s['seed'])
    if selected=='graph' and set(FACTORIAL)<=set(data['mbps']):
        results['factorial'] = factorial(cfg,data,s['draws'],s['seed'])
    if selected=='graph' and {'graph','graph-long','st-adapt','st-long'}<=set(data['mbps']):
        results['history'] = matched_history(cfg,data['mbps'],s['draws'],s['seed'])
    results['seeds'] = [dict(name=n,seed=seed,speed=v,mbps=float(x[j,i].mean()))
                        for n,x in data['mbps'].items()
                        for i,seed in enumerate(cfg['train_seeds'] if x.shape[1]>1 else [0])
                        for j,v in enumerate(cfg['speeds'])]
    results['layouts'] = [dict(name=n,layout=l,speed=v,mbps=float(x[j,:,i].mean()))
                          for n,x in data['mbps'].items() for i,l in enumerate(cfg['layouts'])
                          for j,v in enumerate(cfg['speeds'])]
    output.mkdir(exist_ok=False,parents=True)
    for name,table in results.items():
        csv_table(output/(name+'.csv'),table)
    if cfg['stage']=='validation':
        write(output/'gate.json',validation(data,cfg['speeds'],selected,primary))
    bounds = {k:float(max(float(row[k]) for row in rows)) for k in PEAKS}
    passed = {kind:all(x['primary_lcb']>0 for x in results['contrasts']
                  if x['primary_lcb'] is not None and (x['speed']=='mean')==(kind=='mean'))
              for kind in ('mean','speeds')}
    info = dict(study=digest(root/'completed.json'),stage=cfg['stage'],traces=len(rows),
                checks=len(rows)*cfg['steps'],maxima=bounds,source=digest(Path(__file__)),
                affinity=sorted(set(x['affinity'] for x in rows)),selected=selected,primary=primary,
                bootstrap=s,primary_pass=passed if cfg['stage']=='confirmation' else None,
                reference_speed=cfg['speeds'][0],end_speed=cfg['speeds'][-1],
                interpretation='primary' if cfg['stage']=='confirmation' else 'diagnostic only',
                hashes={p.name:digest(p) for p in output.iterdir() if p.is_file()})
    write(output/'analysis.json',info)
    return info


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--selected',required=True)
    parser.add_argument('--primary',nargs=3,required=True,metavar=('ST','GREEDY','PREDICTOR'))
    a = parser.parse_args()
    print(analyse(a.root,a.output,a.selected,a.primary))
