"""Verify peer development probe manifests and reproduce paired effects and feature attributions."""
import argparse
import csv
import itertools
import json
from math import comb
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import motion_probe as mp
import numpy as np


SEEDS = mp.pc.DEV
INDEX = np.array(list(itertools.product(range(len(SEEDS)), repeat=len(SEEDS))))


def load(path):
    return json.loads(path.read_text(encoding='utf8'))


def read(path):
    with path.open(encoding='utf8', newline='') as f:
        return [{k: (v if k in {'policy','scenario','initial','rng'} else float(v))
                 for k,v in row.items()} for row in csv.DictReader(f)]


def check(target, entries):
    for name, expected in entries.items():
        if mp.pc.digest(target/name) != expected:
            raise ValueError(f'{target/name} did not match its registered digest')


def verify(folder, kind):
    cfg = load(folder/'config.json')
    if (cfg['protocol'] != f'peer-motion-{kind}-v1' or cfg['seeds'] != list(SEEDS)
            or cfg['policies'] != list(mp.POLICIES) or cfg['period'] != mp.PERIOD):
        raise ValueError(f'Unrecognized {kind} probe configuration')
    check(ROOT, load(folder/'source_sha256.json'))
    # The original aging replay predates complete.json and recorded the
    # archive traces in source_sha256.json. Validate block rates separately.
    legacy = kind == 'aging' and 'reference_hashes' not in cfg
    if not legacy:
        check(folder, load(folder/'complete.json'))
        check(Path(cfg['archive']) if kind == 'aging' else ROOT, cfg['reference_hashes'])
    if kind != 'aging':
        if (cfg['execution'] != 'deterministic' or cfg['sha256'] != mp.MODEL_HASH
                or mp.pc.digest(mp.WEIGHTS) != cfg['sha256']):
            raise ValueError('Reference actor or execution mismatch')
        if kind == 'focal' and (cfg['credit_sha256'] != mp.CREDIT_HASH
                                or mp.pc.digest(mp.CREDIT) != cfg['credit_sha256']):
            raise ValueError('Correction ensemble mismatch')
    return cfg


def paired(values):
    values = np.asarray(values)
    if values.shape != (len(SEEDS),) or not np.isfinite(values).all():
        raise ValueError('Expected one finite mean per layout')
    low, high = np.percentile(values[INDEX].mean(1), (2.5, 97.5))
    return dict(mean=values.mean(), lo=low, hi=high, positive_layouts=int((values>0).sum()))


def unique(rows, fields, expected):
    keys = [tuple(row[k] for k in fields) for row in rows]
    if len(keys) != len(set(keys)) or set(keys) != set(expected):
        raise ValueError(f'Duplicate or incomplete data for {fields}')


def split_queue(folder, seed, g, reference):
    """Average each queue field's Shapley effect over every external group ordering."""
    features = []
    for d in mp.ENDS:
        with np.load(folder/f'{seed}-{g}-{d}-{mp.POLICIES[0]}.npz') as rec:
            features.append(rec['observations'])
    queue = mp.GROUPS['queue']
    others = [v for k,v in mp.GROUPS.items() if k!='queue']
    n = len(others)
    credits = np.zeros(len(queue))
    for mask in range(1 << n):
        data = features[0].copy()
        for j, group in enumerate(others):
            if mask & (1 << j):
                data[...,group] = features[1][...,group]
        values = []
        for submask in range(1 << len(queue)):
            for j, index in enumerate(queue):
                data[...,index] = features[int(bool(submask & (1 << j)))][...,index]
            values.append((mp.predict(data)<4).mean())
        credits += np.array(mp.shapley(values, len(queue))) / ((n+1)*comb(n,mask.bit_count()))
    np.testing.assert_allclose(credits.sum(), reference, rtol=0, atol=1e-12)
    return dict(seed=seed, geometry=g, **{mp.FEATURES[k]:v for k,v in zip(queue,credits)})


def grid(folder, dest):
    rows = read(folder/'grid.csv')
    unique(rows, ('seed','geometry','doppler','policy'),
           itertools.product(SEEDS, mp.ENDS, mp.ENDS, mp.POLICIES))
    effects = []
    for metric in ('mbps','jt','discard','serving_change','rho2','protection_net'):
        cells = {}
        for g,d in itertools.product(mp.ENDS, repeat=2):
            sample = {(r['policy'], r['seed']):r[metric] for r in rows
                      if r['geometry']==g and r['doppler']==d}
            for name in mp.POLICIES:
                cells[g,d,name] = np.array([sample[name,s] for s in SEEDS])
            cells[g,d,'gap'] = cells[g,d,mp.POLICIES[0]]-cells[g,d,mp.POLICIES[1]]
        for name in (*mp.POLICIES, 'gap'):
            ll, lh, hl, hh = (cells[g,d,name] for g,d in itertools.product(mp.ENDS, repeat=2))
            a, b = mp.ENDS
            for mode, value in [('total',hh-ll), (f'D@{a}',lh-ll), (f'D@{b}',hh-hl),
                                (f'G@{a}',hl-ll), (f'G@{b}',hh-lh), ('interaction',hh-lh-hl+ll),
                                ('D_average',(lh-ll+hh-hl)/2), ('G_average',(hl-ll+hh-lh)/2)]:
                effects.append(dict(metric=metric, policy=name, mode=mode, **paired(value)))
    mp.csv_rows(dest/'decomposition.csv', effects)
    attr = read(folder/'attribution.csv')
    unique(attr, ('seed','geometry'), itertools.product(SEEDS, mp.ENDS))
    groups = [dict(g=g, metric=metric, **paired([r[metric] for r in attr if r['geometry']==g]))
              for g, metric in itertools.product(mp.ENDS, ('jt_low','jt_high',*mp.GROUPS))]
    mp.csv_rows(dest/'feature_effects.csv', groups)
    queue = [split_queue(folder, int(r['seed']), int(r['geometry']), r['queue']) for r in attr]
    mp.csv_rows(dest/'queue.csv', queue)
    summary = [dict(geometry=g, feature=mp.FEATURES[k],
                    **paired([r[mp.FEATURES[k]] for r in queue if r['geometry']==g]))
               for g,k in itertools.product(mp.ENDS, mp.GROUPS['queue'])]
    mp.csv_rows(dest/'queue_effects.csv', summary)


def focal(folder, dest, cfg):
    effects, decisions, prediction = [], [], []
    pairs = [(int(s), int(t), u) for s, cases in cfg['pairs'].items() for t,u in cases.items()]
    for name in mp.POLICIES:
        rows = read(folder/f'{name}.csv')
        unique(rows, ('speed','horizon','seed','window','ue'),
               ((v,h,*sample) for v,h,sample in itertools.product(cfg['speeds'], cfg['horizons_ms'], pairs)))
        for v,h in itertools.product(cfg['speeds'], cfg['horizons_ms']):
            matched = [r for r in rows if (r['speed'],r['horizon'])==(v,h)]
            for a, b in [('jt2','nc'), ('jt2','cb2'), ('cb2','nc'), ('jt3','jt2')]:
                for target in ('system','own','others','payload','discard'):
                    key1, key2 = a+'_'+target, b+'_'+target
                    values = [np.mean([r[key1]-r[key2] for r in matched if r['seed']==seed])
                              for seed in SEEDS]
                    effects.append(dict(policy=name, speed=v, ms=h, contrast=a+'-'+b,
                                        target=target, **paired(values)))
            for tag, filt in [('all',lambda r:True), ('selected_JT',lambda r:r['behavior']<4),
                              ('selected_nonJT',lambda r:r['behavior']>=4)]:
                sample = [r for r in matched if filt(r)]
                decisions.append(dict(policy=name, speed=v, ms=h, group=tag, n=len(sample),
                    **{a+'_vs_'+b: np.mean([r[a+'_system']-r[b+'_system'] for r in sample]) if sample else None
                       for a,b in [('original','nc'),('original','cb2'),('jt2','nc'),('jt2','cb2')]}))
            if name == 'greedy':
                corrected = [r for r in matched if r['correction'] != r['behavior']]
                gains = [np.mean([r['actual'] for r in matched if r['seed']==s]) for s in SEEDS]
                prediction.append(dict(speed=v, ms=h, n=len(matched), switches=len(corrected),
                    wins=sum(r['actual']>0 for r in corrected),
                    predicted_switch=np.mean([r['predicted'] for r in corrected]) if corrected else None,
                    actual_switch=np.mean([r['actual'] for r in corrected]) if corrected else None,
                    **paired(gains)))
    mp.csv_rows(dest/'unilateral.csv', effects)
    mp.csv_rows(dest/'selected.csv', decisions)
    mp.csv_rows(dest/'correction.csv', prediction)


def aging(folder, dest, cfg):
    raw = read(folder/'raw.csv')
    columns = ('actual','frozen','delta','jt_delta','non_jt_delta')
    unique(raw, ('seed','speed','policy'), itertools.product(SEEDS, cfg['speeds'], mp.POLICIES))
    means = read(folder/'means.csv')
    unique(means, ('speed','policy'), itertools.product(cfg['speeds'], mp.POLICIES))
    duration = cfg['steps']*cfg['common']['slot_dt']
    blocks = round(duration*1000/cfg['common']['radio_block_ms'])
    for r in raw:
        path = folder/f"{int(r['speed'])}-{r['policy']}-{int(r['seed'])}.npz"
        with np.load(path) as trace:
            bits = trace['block_bits']
        if bits.shape != (blocks, len(cfg['columns'])) or not np.isfinite(bits).all():
            raise ValueError(f'Invalid block metrics at {path}')
        y, z, j, local = bits.sum(0)/(duration*1e6)
        np.testing.assert_allclose([y,z,z-y,j,local], [r[k] for k in columns], rtol=0, atol=1e-9)
        np.testing.assert_allclose(z-y, j+local, rtol=0, atol=1e-9)
    for r in means:
        group = [s for s in raw if s['speed']==r['speed'] and s['policy']==r['policy']]
        np.testing.assert_allclose([r[k] for k in columns], [np.mean([s[k] for s in group]) for k in columns],
                                   rtol=0, atol=1e-9)
    mp.csv_rows(dest/'aging.csv', means)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='Study directory')
    parser.add_argument('--grid', type=Path, default=Path('probe-grid-final'))
    parser.add_argument('--focal', type=Path, default=Path('probe-focal'))
    parser.add_argument('--aging', type=Path, default=Path('probe-aging/replay'))
    parser.add_argument('--output', type=Path, default=Path('probe-audit'),
                        help='New results directory relative to the study')
    args = parser.parse_args()
    dest = (args.root/args.output).resolve()
    if args.root.resolve() not in dest.parents:
        parser.error('Output must be a new subdirectory of the study')
    paths = {k: args.root/getattr(args,k) for k in ('grid','focal','aging')}
    inputs = {k: verify(folder, k) for k,folder in paths.items()}
    if len({cfg['steps'] for cfg in inputs.values()}) != 1:
        raise ValueError('Diagnostic horizons do not match')
    src = Path(__file__).resolve()

    def digests():
        return mp.sources() | {src.relative_to(ROOT).as_posix(): mp.pc.digest(src)}

    def records():
        return {f'{k}/{file.name}': mp.pc.digest(file) for k,folder in paths.items()
                for file in folder.iterdir() if file.is_file() and file.suffix in ('.json','.csv','.npz')}

    code, files = digests(), records()
    dest.mkdir(parents=True, exist_ok=False)
    mp.pc.write(dest/'source_sha256.json', code)
    mp.pc.write(dest/'config.json', dict(protocol='peer-motion-probe-audit-v1', seeds=SEEDS,
        policy_order=mp.POLICIES, bootstrap='exact resampling of layout means',
        replicates=len(INDEX), percentiles=[2.5,97.5],
        subdirectories={k:str(getattr(args,k)) for k in paths}, reference_hashes=files))
    aging(paths['aging'], dest, inputs['aging'])
    focal(paths['focal'], dest, inputs['focal'])
    grid(paths['grid'], dest)
    if code != digests() or files != records():
        raise ValueError('Input or source drift during audit')
    mp.pc.write(dest/'complete.json', {p.name:mp.pc.digest(p) for p in dest.iterdir()})
    print(f'Verified sources, reference trajectories, weights, paired probes and block rates in {dest}')


if __name__ == '__main__':
    main()
