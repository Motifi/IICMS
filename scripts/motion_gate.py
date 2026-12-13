"""Register candidate weights only if the long validation screen passes."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import motion_eval as ev
from scripts.motion_stats import panel
from scripts.peer_control import digest, write
from scripts.peer_confirm import read
from scripts.motion_train import code as training_code
import numpy as np

SPEC = ROOT/'configs/motion_stages.json'
VALID = list(range(27620000,27620004))
V = [3,15,30]


def status(data):
    # A screening criterion, not a hypothesis test.
    rate = {k:x[...,0].mean(axis=(1,2)) for k,x in data.items()}
    checks = {k:rate['st']-rate[k] for k in ('mlp','paper_gain','greedy','attention')}
    flags = {k:bool(np.all(checks[k]>0)) for k in ('mlp','paper_gain','greedy')}
    flags['retain_15'] = bool(rate['st'][1] >= .99*rate['attention'][1])
    return dict(passed=all(flags.values()), criteria=flags, speeds=V,
                deltas={k:x.tolist() for k,x in checks.items()})


def settings(models, root, jobs):
    spec = read(SPEC)
    b = spec['blind']
    return argparse.Namespace(root=root, models=models, jobs=jobs, compare_old=False,
             speeds=b['speeds'], steps=b['steps'], methods=b['methods'], seeds=spec['training']['seeds'],
             layouts=list(range(b['layouts'][0],b['layouts'][1]+1)), freeze_only=True)


def verify_fit(folder, spec, s):
    run = read(folder/'config.json')
    a = run['args']
    expected = dict(epochs=16, updates=12, length=20, workers=8, reward='team',
                    batches=4, ppo_epochs=3, entropy=.005, gamma=.95, gae_lambda=.95,
                    balance=.5, lr=.0001, warm_lr=.001, teacher='net',
                    kinds=['st','mlp'], seeds=list(ev.TRAIN), ppo_speeds=spec['training']['speeds'])
    ev.check(not run.get('paired_exploratory') and 'baseline' not in a and 'scale' not in a
             and all(a[k] == v for k,v in expected.items()) and run['critic_lr']==.001,
             'Unregistered training variant')
    rng = np.random.default_rng(s)
    layouts = rng.choice(np.arange(27610000,27620000), size=(12,8), replace=False)
    scenes = [[[l,v] for l,v in zip(group.tolist(), rng.permutation(a['ppo_speeds']).tolist())]
              for group in layouts]
    ev.check(run['scene']==scenes and run['data']['speeds']==a['ppo_speeds'] and
             run['data']['n']==4000 and read(folder/'source_sha256.json')==training_code(),
             'Training scene, code or budget drift')
    labels = Path(a['labels'])
    meta = read(labels/'config.json')
    data = Path(meta['data'])
    ev.check(meta['margin']==1. and meta['uncertainty']==0. and meta['holdout']==40
             and meta['count']==4000 and meta['source']==run['data']['source']
             and digest(labels/'labels.npz')==run['data']['labels']
             and digest(data/'bank.npz')==meta['source']
             and read(data/'config.json')['tasks']==[[27600000+i,a['ppo_speeds'][i%8],20]
                                                    for i in range(240)], 'Training bank drift')
    return digest(folder/'config.json')


def gate(args):
    spec = read(SPEC)
    val = args.validation
    meta = read(val/'config.json')
    path = val/'results.csv'
    ev.check(meta['protocol']=='motion-join-v1' and meta['steps']==10000 and digest(path)==meta['sha256'],
             'Re-audit long validation before freezing')
    methods = spec['blind']['methods']
    data = panel(path, methods, V, list(ev.TRAIN), VALID)
    result = status(data)
    plan = ev.plan(settings(args.models, args.root/'confirmation', args.jobs))
    signatures = {}
    # Check the validation candidate and every old control against the proposed freeze.
    actors = {}
    for folder, detail in meta['sources'].items():
        cfg = read(Path(folder)/'config.json')
        ev.check(digest(Path(folder)/'config.json') == detail['config'] and
                 digest(Path(folder)/'source_sha256.json') == detail['sources'], 'Validation drift')
        for key in ['model_sha256','rssi','margin','candidates','panel','period','execution','common']:
            ev.check(plan[key] == cfg[key], 'Changed physical or control settings')
        ev.check(read(Path(folder)/'source_sha256.json') == ev.sources(
                 any(x['kind'] not in ev.OLD for x in cfg['actors'].values())), 'Unmatched evaluation code')
        actors.update(cfg['actors'])
    ev.check(actors == plan['actors'], 'New candidate after validation')
    for s in ev.TRAIN:
        signatures[str(s)] = verify_fit(args.models/str(s), spec, s)
    result.update(protocol='peer-motion-gate-v1',validation=meta['sha256'],layouts=VALID,
                  training=signatures, plan=plan, criteria_text=spec['validation']['rule'])
    code = ev.sources(True) | {p.relative_to(ROOT).as_posix():digest(p) for p in
       [SPEC,Path(__file__),ROOT/'scripts/motion_stats.py',ROOT/'scripts/motion_join.py']}
    if args.action == 'screen':
        args.root.mkdir(parents=True,exist_ok=False)
        write(args.root/'config.json',result)
        write(args.root/'source_sha256.json',code)
        print(result['criteria'], result['deltas'])
        return
    ev.check(result == read(args.root/'config.json') and code == read(args.root/'source_sha256.json'),
             'Screening plan changed')
    ev.check(result['passed'], 'Screening failed. Do not open the blind panel')
    a = settings(args.models, args.root/'confirmation', args.jobs)
    if args.action == 'freeze':
        ev.run(a)
        return
    ev.check((a.root/'frozen.json').exists(), 'First create a freeze')
    a.freeze_only = False
    ev.run(a)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('screen','freeze','run'))
    p.add_argument('--root', required=True, type=Path)
    p.add_argument('--validation', required=True, type=Path)
    p.add_argument('--models', required=True, type=Path)
    p.add_argument('--jobs', type=int, default=16)
    gate(p.parse_args())
