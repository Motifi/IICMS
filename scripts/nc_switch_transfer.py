"""Reproduce AP and speed transfer of the two genuinely trained shared MAPPO actors."""
from argparse import ArgumentParser, Namespace
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import csv
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import nc_switch_mappo as models
from scripts.nc_switch_data import CONFIG, OUT, menu
from envs.env_iicms_mobile import IICMSMobileDiscreteActionEnv
import numpy as np

TRANSFER = ROOT / 'configs/nc_switch_transfer.json'
PLAN = json.loads(TRANSFER.read_text())
DEST = OUT / 'transfer'
SEEDS = range(PLAN['seeds'][0], PLAN['seeds'][1]+1)


@lru_cache(None)
def actor(name):
    return getattr(models,name)()


def replay(task):
    aps, speed, sid, method = task
    env = IICMSMobileDiscreteActionEnv()
    physics = json.loads(CONFIG.read_text())['environment']
    env.configure(Namespace(**(physics | dict(ue_speed=speed,num_aps=aps,seed=sid))))
    obs = env.reset().reshape(30,4,16)
    core = env.env
    names = core.action_names
    req, cap = core._rate_req_mbps,core.backhaul_caps/1e6
    digest = hashlib.sha256(core.aps_xy.tobytes()+req.tobytes()+cap.tobytes())
    encode = np.eye(len(names))
    data = []
    try:
        for _ in range(PLAN['horizon']):
            if method in ('NC','CB_L5'):
                joint = np.full(len(req),names.index(method))
            else:
                profiles, labels = menu(obs,req,cap,names)
                joint = (profiles[labels.index(method)] if method in labels else
                         actor(method)(obs,req,cap,profiles,labels))
            obs = env.step_compact(encode[joint])[0].reshape(len(req),4,16)
            m = core._last_physical_metrics
            rates = m['rate']/1e6
            if np.any(rates@m['served_by_ap'] > cap/core.paper_parameters.paper_xi+1e-8):
                raise ValueError('AP exceeded fronthaul capacity')
            data.append((rates.sum(),np.all(rates>=req)))
            digest.update(core._radio.state.tobytes())
            digest.update(core.users_xy.tobytes())
    finally:
        env.close()
    arr = np.asarray(data)
    return dict(aps=aps,speed=speed,scene=sid,method=method,sum_mbps=arr[:,0].mean(),
                passing_slots=int(arr[:,1].sum()),full=int(arr[:,1].all()),trace=digest.hexdigest())


def save_csv(path, rows):
    with path.open('w',newline='',encoding='utf8') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def band(samples, index):
    sampled = samples[index].mean(axis=1)
    return [float(samples.mean()), *np.quantile(sampled,[.025,.975]).tolist()]


def summarize(rows):
    expected = list(PLAN['methods'])
    indexed = {(r['aps'],r['speed'],r['scene'],r['method']):r for r in rows}
    if len(indexed) != len(rows):
        raise ValueError('Repeated measurements')
    conditions = sorted({(r['aps'],r['speed']) for r in rows})
    families = {'NC':['NC'],'CB-L5':['CB_L5'],'Strong 3, CB-L2':['strong3_CB_L2'],
                'Strong 12, CB-L2':['strong12_CB_L2'],'MAPPO-MLP':['mappo_mlp_137','mappo_mlp_251'],
                'MAPPO-Transformer':['mappo_tf_137','mappo_tf_251']}
    points, speed_deltas, control = [], [], []
    for aps,v in conditions:
        for s in SEEDS:
            if len({indexed[aps,v,s,m]['trace'] for m in expected})!=1:
                raise ValueError(f'Mismatched trace for {aps}, {v}, {s}')
        for name,variants in families.items():
            observations = [indexed[aps,v,s,m] for m in variants for s in SEEDS]
            points.append(dict(aps=aps,speed=v,method=name,model_seeds=len(variants),scenarios=len(SEEDS),
                         sum_mbps=np.mean([r['sum_mbps'] for r in observations]),
                         full_pct=100*np.mean([r['full'] for r in observations]),
                         passing_slot_pct=np.mean([r['passing_slots'] for r in observations])/2))
        if aps==30:
            def rates(family):
                return np.array([[indexed[aps,v,s,m]['sum_mbps'] for s in SEEDS] for m in families[family]])
            control.append(rates('MAPPO-MLP'))
            speed_deltas.append(rates('MAPPO-Transformer')-control[-1])
    rng = np.random.default_rng(526231)
    scene_ix = rng.integers(len(SEEDS),size=(10000,len(SEEDS)))
    train_ix = rng.integers(2,size=(10000,2))
    def resampled(values):
        return values[train_ix[:,:,None],scene_ix[:,None,:]].mean(axis=(1,2))
    def interval(estimate, draws):
        return [float(estimate),*np.quantile(draws,[.025,.975]).tolist()]
    speeds = np.array(sorted(v for a,v in conditions if a==30))
    delta = np.stack(speed_deltas)
    means = delta.mean(axis=(1,2))
    draws = np.array([resampled(col) for col in delta])
    controls = np.array([resampled(col) for col in control])
    report = dict(scope='paired exploratory transfer; only two independent training seeds',speeds=speeds.tolist(),
              absolute_delta_mbps=[interval(m,d) for m,d in zip(means,draws)],
              relative_delta_pct=[interval(100*m/c.mean(),100*d/rc) for m,c,d,rc in zip(means,control,draws,controls)])
    centered=speeds-speeds.mean()
    report['slope_mbps_per_mps']=interval(centered@means/(centered@centered),centered@draws/(centered@centered))
    report['adjacent_delta_mbps']=[interval(m,d) for m,d in zip(np.diff(means),np.diff(draws,axis=0))]
    models.save_json(DEST/'contrasts.json',report)
    save_csv(DEST/'points.csv',points)
    return points


def figures(points):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    styles = [('o','--','#46505c'),('s',':','#777777'),('D','-.','#a05a00'),
              ('v',':','#398269'),('^','--','#524b98'),('P','-','#af3147')]
    for axis,series in [('aps',PLAN['ap_counts_at_15_mps']),('speed',PLAN['speeds_at_30_aps'])]:
        fig, axes = plt.subplots(2,2,figsize=(10,6),sharex=True,layout='constrained')
        methods = list(dict.fromkeys(r['method'] for r in points))
        data = [r for r in points if (r['speed']==15 if axis=='aps' else r['aps']==30)]
        for name,(marker,style,color) in zip(methods,styles):
            by = {r[axis]:r for r in data if r['method']==name}
            nc = {r[axis]:r for r in data if r['method']=='NC'}
            for j,key in enumerate(('sum_mbps','full_pct')):
                y = np.array([by[x][key] for x in series])
                opts = dict(color=color,marker=marker,linestyle=style,mfc='white',label=name)
                axes[j,0].plot(series,y,**opts)
                if name!='NC':
                    axes[j,1].plot(series,y-[nc[x][key] for x in series],**opts)
        axes[0,0].set_ylabel('Delivered sum rate (Mbps)')
        axes[1,0].set_ylabel('Fully feasible trajectories (%)')
        axes[0,1].set_ylabel('Difference from NC (Mbps)')
        axes[1,1].set_ylabel('Difference from NC (pp)')
        for ax in axes.ravel():
            ax.grid(axis='y',alpha=.25)
            ax.set_xticks(series)
        for ax in axes[1]:
            ax.set_xlabel('Number of APs' if axis=='aps' else 'UE speed (m/s)')
        axes[0,0].legend(ncol=2,fontsize=7,frameon=False)
        fig.suptitle('NC-based MAPPO at 15 m/s' if axis=='aps' else 'Frozen NC-based MAPPO at 30 APs')
        for ext in ('pdf','png'):
            fig.savefig(DEST/f'sum_rate_{axis}.{ext}',dpi=170)
        plt.close(fig)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=6)
    opts=parser.parse_args()
    DEST.mkdir(exist_ok=True,parents=True)
    files=[TRANSFER,CONFIG,models.PROTOCOL,Path(__file__),Path(models.__file__),ROOT/'scripts/nc_switch_data.py']
    for a in models.REG['architectures']:
        for seed in models.REG['seeds']:
            folder=models.OUTPUT/f'{a}_s{seed}'
            files.extend([folder/'config.json',folder/'actor.pt',folder/'gate.json'])
    registration={p.relative_to(ROOT).as_posix():models.hash_file(p) for p in files}
    identity=DEST/'freeze.json'
    if identity.exists() and json.loads(identity.read_text())!=registration:
        raise ValueError('Archived transfer inputs differ from this study')
    models.save_json(identity,registration)
    conditions=set([(a,15) for a in PLAN['ap_counts_at_15_mps']]+[(30,v) for v in PLAN['speeds_at_30_aps']])
    tasks=[(a,v,s,m) for a,v in sorted(conditions) for s in SEEDS for m in PLAN['methods']]
    with ProcessPoolExecutor(max_workers=opts.workers) as pool:
        records=list(pool.map(replay,tasks,chunksize=4))
    save_csv(DEST/'scenarios.csv',records)
    figures(summarize(records))
    print(f'Completed {len(records)} matched 100-second trajectories')
