"""Paired training and component comparisons on the peer development layouts."""
import argparse
import csv
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.motion_eval import DEV, TRAIN, check, cf, write, digest
from scripts.motion_stats import bootstrap


def load(study, source, methods, seeds, speeds, hashes, scenarios, layouts=DEV, steps=500):
    folder = study / source
    path = folder / 'results.csv'
    cfg = cf.read(folder/'config.json')
    check(cfg['execution']=='deterministic' and cfg['steps']==steps and cfg['period']==10 and
          cfg['panel']=='main' and cfg['layouts']==list(layouts) and cfg['seeds']==list(seeds)
          and set(speeds)<=set(cfg['speeds']), 'Wrong diagnostic protocol')
    check(cf.read(folder/'completed.json')['sha256']==digest(path), 'Changed results')
    hashes[source] = {k:digest(folder/k) for k in ('results.csv','config.json','source_sha256.json')}
    rows = {}
    with path.open(encoding='utf8') as f:
        for r in csv.DictReader(f):
            v, seed, layout = [int(r[k]) for k in ('speed','seed','layout')]
            if r['method'] not in methods or v not in speeds:
                continue
            key = v, layout
            check(scenarios.setdefault(key,r['scenario']) == r['scenario'], 'Different random realizations')
            key = r['method'], v, seed, layout
            check(key not in rows, 'Duplicate')
            rows[key] = float(r['mbps'])
    return {label:np.array([[[rows[name,v,s,l] for l in layouts] for s in seeds] for v in speeds])
            for name, label in methods.items()}


def main(study, root):
    hashes, scenarios = {}, {}
    records = []

    def comparisons(group, rates, pairs, speeds):
        draws = bootstrap(rates, 50000, 261214)
        for left, right in pairs:
            diff = rates[left]-rates[right]
            values = draws[left]-draws[right]
            for i, v in enumerate(speeds):
                lo,hi = np.percentile(values[i], [2.5,97.5])
                records.append(dict(group=group,left=left,right=right,speed=v,seeds=len(diff[i]),
                    mean_left=rates[left][i].mean(),mean_right=rates[right][i].mean(),
                    gain_mbps=diff[i].mean(),lo=lo,hi=hi,wins=int((diff[i].mean(0)>0).sum()),
                    gain_pct=100*diff[i].mean()/rates[right][i].mean(),
                    by_seed=diff[i].mean(1).tolist()))

    def tables(group, sources, seeds, speeds, pairs):
        rates = {}
        for folder, methods in sources.items():
            rates.update(load(study, folder, methods, seeds, speeds, hashes, scenarios))
        comparisons(group,rates,pairs,speeds)

    for group, source, kinds, speeds in [('old_ppo','repro',['attention','dense','paper_gain'],[3,15,30]),
                                        ('new_ppo','dev',['st','mlp'],[0,3,10,15,20,30])]:
        pairs = [(k, k+'_init') for k in kinds]
        tables(group, {source:{k:k for pair in pairs for k in pair}}, TRAIN, speeds,pairs)
    pilot = dict(pilot={'st':'st','mlp':'mlp','st_init':'st_init'},
                 ablation={'current':'current','blind_speed':'blind_speed','gru':'gru'},
                 **{'legacy-eval':{'st':'legacy'},'eval15':{'st':'single15'}})
    tables('pilot',pilot,[827],[3,15,30],[('st',k) for k in
           ('mlp','st_init','current','blind_speed','gru','legacy','single15')])
    if (study/'time-dev/completed.json').exists():
        tables('temporal',{'dev':{'st':'st','mlp':'mlp'},'time-dev':{'current':'current','gru':'gru'}},
               TRAIN,[0,3,10,15,20,30],[('st','current'),('st','gru'),('st','mlp')])
    if (study/'paired-dev/completed.json').exists():
        tables('paired_ppo',{'dev':{'st':'st','mlp':'mlp','st_init':'st_init','mlp_init':'mlp_init'},
                             'paired-dev':{'st':'paired_st','mlp':'paired_mlp'}},TRAIN,[3,15,30],
               [('paired_st','st'),('paired_st','st_init'),('paired_mlp','mlp'),('paired_mlp','mlp_init'),
                ('paired_st','paired_mlp')])
    validation = dict(layouts=list(range(27620000,27620004)),steps=10000)
    if all((study/k/'completed.json').exists() for k in ('valid','valid-pair','valid-init','valid-time')):
        speeds = [3,15,30]
        values = {}
        sources = {'valid':{'st':'st','mlp':'mlp'},'valid-init':{'st_init':'st_init'},
                   'valid-time':{'current':'current','gru':'gru'},
                   'valid-pair':{'st':'paired_st','mlp':'paired_mlp'}}
        for folder, names in sources.items():
            values.update(load(study, folder, names, TRAIN, speeds, hashes, scenarios, **validation))
        comparisons('validation_100s',values,
                    [('st','mlp'),('st','st_init'),('st','current'),('st','gru'),
                     ('paired_st','st'),('paired_st','st_init'),('paired_st','paired_mlp'),
                     ('paired_mlp','mlp')], speeds)
    root.mkdir(parents=True,exist_ok=False)
    write(root/'config.json',dict(protocol='motion-ablate-v2', inputs=hashes, development=dict(layouts=DEV,steps=500),
          validation=validation if 'valid' in hashes else None,
          execution='deterministic', repetitions=50000, bootstrap_seed=261214))
    write(root/'source_sha256.json',{'scripts/'+name:digest(ROOT/'scripts'/name) for name in
          ['motion_ablate.py','motion_stats.py','motion_eval.py']})
    with (root/'paired.csv').open('w',encoding='utf8',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study', required=True, type=Path)
    p.add_argument('--root', required=True, type=Path)
    args = p.parse_args()
    main(args.study,args.root)
