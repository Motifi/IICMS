"""Deterministic physical peer-CSI assessments on paired development trajectories."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import peer_control as control
from scripts.peer_features import tokens
import numpy as np
import torch


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def source_hashes():
    return control.sources(Path(__file__), *(ROOT/'scripts'/name for name in
                           ('peer_models.py', 'peer_features.py', 'peer_tokens.py')))


def describe_models(paths, override, steps):
    """Inspect only trusted local checkpoints. Keep both training and execution periods."""
    specs = []
    for path in paths:
        path = path.resolve(strict=True)
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        kind = checkpoint['kind']
        if kind not in ('paper', 'dense', 'attention') or path.parent.name != kind or 'actor' not in checkpoint:
            raise ValueError(f'Invalid actor checkpoint at {path}')
        training_period = checkpoint['period']
        period = training_period if override is None else override
        if (type(training_period) is not int or training_period < 1 or
                type(period) is not int or period < 1 or steps < 1 or steps % period):
            raise ValueError('Expected complete windows and positive integer periods')
        name = re.sub('[^a-zA-Z0-9_.-]', '_', f'{kind}-{path.stem}')
        specs.append(dict(path=str(path), sha256=control.digest(path), policy=name, kind=kind,
                          seed=checkpoint['seed'], panel=checkpoint['panel'], period=period,
                          training_period=training_period))
    if len({s['path'] for s in specs}) != len(specs):
        raise ValueError('Repeated checkpoint path')
    if len({s['panel'] for s in specs}) != 1 or specs[0]['panel'] not in control.CONF['panels']:
        raise ValueError('Models must share a known capacity panel')
    counts = Counter(s['policy'].casefold() for s in specs)
    for i, spec in enumerate(specs):
        if counts[spec['policy'].casefold()] > 1:
            label = re.sub('[^a-zA-Z0-9_.-]', '_', Path(spec['path']).parents[1].name)[:32]
            spec['policy'] = f"m{i+1}-{label}-{spec['policy']}"
    return specs


def reference_rows(path, panel, split, steps):
    """Validate trajectory pairing inputs and recompute reference rates from stored traces."""
    cfg = read(path/'config.json')
    seeds = control.PANELS[split]
    expected = dict(protocol=control.PROTOCOL, panel=panel, split=split, seeds=list(seeds),
                    steps=steps, execution='deterministic')
    if any(cfg.get(k) != v for k, v in expected.items()) or read(path/'source_sha256.json') != control.sources():
        raise ValueError('Different reference protocol, panel, seeds, horizon, execution or simulator')
    rows = []
    for name, raw_period in cfg['policies']:
        period = int(raw_period)
        if name not in control.BASELINES or period < 1 or steps % period:
            raise ValueError('Invalid reference policy or period')
        for seed in seeds:
            folder = path/f'{name}-{period}'/str(seed)
            row = read(folder/'run.json')
            if (read(folder/'config.json') != control.settings(panel, seed, steps, name == 'rssi-sc')
                    or (row['policy'],row['period'],row['seed'],row['steps']) != (name,period,seed,steps)):
                raise ValueError(f'Reference identity mismatch at {folder}')
            peaks = np.array([row['peaks'][k] for k in control.PEAKS])
            if not (peaks <= [.200001, 4., 1.000001, 1.000001, .001]).all():
                raise ValueError(f'Invalid reference accounting at {folder}')
            with np.load(folder/'trace.npz') as trace:
                rates = trace['window_ue_mbps']
                if (rates.shape != (steps//period, 30) or not np.isfinite(rates).all()
                        or np.any(rates < 0) or not np.isclose(rates.sum(1).mean(), row['sum_rate_mbps'],
                                                             atol=1e-9, rtol=0.)):
                    raise ValueError(f'Invalid reference rate trace at {folder}')
            rows.append(row)
    summary = control.summarize(rows, seeds)
    if not rows or json.loads(json.dumps(summary)) != read(path/'summary.json'):
        raise ValueError('Reference summary does not match the recorded rollouts')
    return rows


@torch.inference_mode()
def run(task):
    from scripts.peer_models import make_actor
    root, spec, seed, steps = task
    path = Path(spec['path'])
    if control.digest(path) != spec['sha256']:
        raise ValueError('Checkpoint changed during assessment')
    actor = make_actor(spec['kind'])
    actor.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['actor'], strict=True)
    actor.eval()
    observe = control.original_obs if spec['kind'] == 'paper' else tokens

    def predict(c):
        logits = actor(torch.from_numpy(observe(c)).unsqueeze(0))
        if logits.shape != (1, 30, len(control.NAMES)) or not torch.isfinite(logits).all():
            raise ValueError('Invalid actor logits')
        return logits[0].argmax(-1).numpy()

    return control.evaluate(root, spec['panel'], seed, spec['policy'], spec['period'], steps, predict)


def compare(runs, refs, seeds):
    # The joint summary rejects mismatched exogenous trajectories, including among actors.
    result = control.summarize(runs + refs, seeds)
    for name, item in result.items():
        selected = [r for r in runs if f"{r['policy']}-{r['period']}" == name]
        if not selected:
            continue
        item['mode_share'] = {m:float(np.mean([r['mode_share'][m] for r in selected]))
                              for m in ('NC', 'CB', 'JT')}
        item['change_fraction'] = float(np.mean([r['change_fraction'] for r in selected]))
        item['vs'] = {}
        for ref, other in result.items():
            if name == ref:
                continue
            delta = {s:item['by_seed'][s]-other['by_seed'][s] for s in seeds}
            mean = float(np.mean(list(delta.values())))
            wins = sum(v > 0 for v in delta.values())
            item['vs'][ref] = dict(mean_delta_mbps=mean, wins=wins, by_seed=delta)
            print(f"{name} {item['mean_mbps']:.3f} Mbps vs {ref} {mean:+.3f} Mbps "
                  f"({wins}/{len(seeds)} wins)", flush=True)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models', type=Path, nargs='+', required=True)
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--split', choices=control.PANELS, default='dev')
    p.add_argument('--steps', type=int, default=10000, help='Number of 10 ms simulation steps')
    p.add_argument('--period', type=int, help='Override all checkpoint periods, in 10 ms steps')
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--reference', type=Path, help='Completed peer_control.py output root')
    args = p.parse_args(argv)
    if args.jobs < 1:
        p.error('Use at least one worker')
    seeds = control.PANELS[args.split]
    specs = describe_models(args.models, args.period, args.steps)
    panel = specs[0]['panel']
    before = source_hashes()
    ref, refs = args.reference, []
    reference = None
    if ref is not None:
        refs = reference_rows(ref, panel, args.split, args.steps)
        reference = dict(path=str(ref.resolve()), config=read(ref/'config.json'),
                         summary_sha256=control.digest(ref/'summary.json'))
    args.root.mkdir(parents=True, exist_ok=False)
    control.write(args.root/'config.json', dict(protocol=control.PROTOCOL, panel=panel, split=args.split,
                  seeds=seeds, steps=args.steps, execution='deterministic', reference=reference, models=specs))
    control.write(args.root/'source_sha256.json', before)
    tasks = [(args.root, spec, seed, args.steps) for spec in specs for seed in seeds]
    with ProcessPoolExecutor(max_workers=args.jobs, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        runs = list(pool.map(run, tasks))
    if source_hashes() != before:
        raise ValueError('Source changed during evaluation')
    summary = compare(runs, refs, seeds)
    control.write(args.root/'summary.json', summary)
    for name, item in summary.items():
        print(f"{name} {item['mean_mbps']:.3f} Mbps", flush=True)


if __name__ == '__main__':
    main()
