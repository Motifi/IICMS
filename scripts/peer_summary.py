"""Recalculate the paired scene summaries; require complete and matched trajectories."""
from __future__ import annotations
import argparse
import csv
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.peer_study import CONF, DEFAULT, source_hashes
from utils.peer_baselines import FIXED, SUPPORTED


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def summarize(root, controls):
    runs, seen, rows, comparisons = {}, {}, [], {}
    expected = source_hashes()
    methods = [('matrix', n) for n in SUPPORTED]
    if controls:
        methods += [(k,n) for k in ('local','pilot') for n in ('CB_L2','CB_L5')]
    for panel,(lo,hi) in CONF['panels'].items():
        for kind,name in methods:
            group = []
            for seed in CONF['engineering_seeds']:
                d = root/kind/panel/name/str(seed)
                meta = read(d/'config.json')
                settings = dict(CONF['common'],seed=seed,backhaul_lo=lo*1e6,backhaul_hi=hi*1e6,peer_csi=kind)
                if (meta['settings'] != settings or meta['protocol'] != CONF['protocol']
                        or meta['execution'] != 'deterministic' or read(d/'source_sha256.json') != expected):
                    raise ValueError(f'Configuration or provenance mismatch at {d}')
                r = read(d/'run.json')
                if (r['kind'],r['panel'],r['policy'],r['seed']) != (kind,panel,name,seed):
                    raise ValueError(f'Run identity mismatch at {d}')
                key = panel,seed
                if seen.setdefault(key,r['scenario']) != r['scenario']:
                    raise ValueError(f'Unpaired deployment or channel at {d}')
                with np.load(d/'trace.npz') as trace:
                    rates = trace['rate_mbps']
                    if rates.shape != (settings['objective_horizon'],settings['num_agents']):
                        raise ValueError(f'Incomplete trace at {d}')
                    np.testing.assert_allclose(rates.sum(1).mean(),r['sum_rate_mbps'],rtol=1e-10)
                    if name in FIXED and not np.all(trace['labels'][trace['actions']]==name):
                        raise ValueError(f'Invalid action at {d}')
                p = r['peaks']
                if not (p['power_w']<=.200001 and p['streams']<=4 and p['dl_ratio']<=1.000001
                        and p['ul_ratio']<=1.000001 and p['bit_error']<.001):
                    raise ValueError(f'Invalid accounting at {d}')
                group.append(r)
            def avg(fn):
                return float(np.mean([fn(x) for x in group]))
            def load(k):
                return avg(lambda x:x['loads_mbps']['fronthaul_'+k+'_bits'])
            def share(mode):
                return avg(lambda x:sum(v for k,v in x['modes'].items() if k.startswith(mode)))
            row=dict(panel=panel,protocol=kind,policy=name,rate=avg(lambda x:x['sum_rate_mbps']),
                     p05=avg(lambda x:x['p05_ue_mbps']),dl_payload=load('served'),
                     dl_control=load('dl_control'),ul_control=load('ul_control'),dl_busy=avg(lambda x:x['dl_busy']),
                     cb_active=avg(lambda x:x['cb_active']),cb_age=avg(lambda x:x['cb_age_ms']),
                     nc=share('NC'),cb=share('CB'),jt=share('JT'))
            per_seed = [r['sum_rate_mbps'] for r in group]
            runs[(panel,kind,name)]=np.array(per_seed)
            row.update({str(seed):value for seed,value in zip(CONF['engineering_seeds'],per_seed)})
            rows.append(row)
            print(panel, kind,name,round(row['rate'],3),flush=True)
        fixed = max(FIXED,key=lambda n:runs[panel,'matrix',n].mean())
        baseline = runs[panel,'matrix',fixed]
        envelope = np.stack([runs[panel,'matrix',n] for n in FIXED]).max(0)
        for name in ('gap','greedy'):
            trial = runs[panel,'matrix',name]
            delta = trial - baseline
            comparisons[f'{panel}_{name}']=dict(best_fixed=fixed,paired_diff=delta.tolist(),
                gain_mbps=float(delta.mean()),gain_pct=float(100*delta.mean()/baseline.mean()),
                wins=int((delta>0).sum()),vs_scene_oracle=(trial-envelope).tolist())
    with (root/'summary.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (root/'summary.json').write_text(json.dumps(dict(rows=rows,comparisons=comparisons),indent=2,allow_nan=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DEFAULT)
    parser.add_argument('--controls',action='store_true')
    args=parser.parse_args()
    summarize(args.output,args.controls)
