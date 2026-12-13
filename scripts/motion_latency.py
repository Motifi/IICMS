"""Controller latency from arrived reports to deterministic 30-UE actions.

Benchmarks exclude radio simulation, report transport, critic and model loading.
The forward-only benchmark uses device-resident input. Total timing additionally
includes history maintenance, features, host/device copies, checks and argmax.
"""
import argparse
from copy import copy, deepcopy
import csv
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if __name__ == '__main__':
    for key in ('MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[key] = '1'

from scripts import motion_eval, motion_model
from scripts.motion_data import HISTORY, Memory, STEPS
from scripts.peer_control import DEV, Window, baseline, digest, sources, write
from scripts.peer_light import observe
from scripts.peer_models import make_actor
import numpy as np
import torch


METHODS = ('st', 'mlp', 'gru', 'current', *motion_eval.OLD)
USERS = 30
APS = 5


def attention_macs(layer, length):
    """Dense QKV + output projection, attention scores and mixing, and two FFN maps."""
    width = layer.self_attn.embed_dim
    return length * (4*width**2 + 2*length*width + 2*width*layer.linear1.out_features)


def complexity(kind, actor):
    """Principal matrix MACs per joint decision, including masked dense positions."""
    if kind == 'paper_gain':
        total = sum(layer.weight.numel() for layer in actor.layers if hasattr(layer, 'weight'))
    elif kind in motion_eval.OLD:
        per_user = actor.readout[0].weight.numel() + actor.head.weight.numel()
        if kind == 'dense':
            per_user += actor.encoder[1].weight.numel()
        else:
            per_user += APS*actor.encoder[0].weight.numel()
            per_user += sum(attention_macs(layer, APS) for layer in actor.encoder[1:-1])
        total = USERS*per_user
    else:
        per_user = actor.head[0].weight.numel() + actor.head[2].weight.numel()
        if kind == 'mlp':
            per_user += APS*actor.time[0].weight.numel() + actor.space[0].weight.numel()
        else:
            per_user += APS*HISTORY*actor.input.weight.numel()
            per_user += attention_macs(actor.space[0], APS)
            if kind == 'gru':
                per_user += APS*HISTORY*(actor.time.weight_ih_l0.numel() + actor.time.weight_hh_l0.numel())
            else:
                per_user += APS*attention_macs(actor.time, HISTORY)
        total = USERS*per_user
    return dict(parameters=sum(p.numel() for p in actor.parameters()), principal_macs=total)


def examples(count):
    """Keep the causal memory preceding each report. Replay only full histories."""
    sim = Window('main', DEV[0], (count+HISTORY)*STEPS)
    memory = Memory()
    records = []
    try:
        for i in range(count+HISTORY):
            if i >= HISTORY:
                c = copy(sim.c)
                c._radio_report = deepcopy(sim.c._radio_report)
                if not c._radio_report.metrics:
                    raise ValueError('Expected arrived telemetry after warmup')
                records.append((c, deepcopy(memory)))
            memory(sim.c)
            sim.advance(baseline(sim.c, 'greedy'), STEPS)
        return records, dict(settings=sim.cfg, scenario=sim.scenario(), background='greedy',
                             measured_at=[c._radio_report.measured_at for c, _ in records])
    finally:
        sim.close()


def prepare(kind, c, history):
    if kind in motion_eval.OLD:
        return torch.from_numpy(observe(c, kind)).unsqueeze(0)
    return torch.from_numpy(history(c))


def commands(logits):
    if logits.shape not in ((USERS, 9), (1, USERS, 9)) or not torch.isfinite(logits).all():
        raise ValueError('Invalid actor output')
    return logits.reshape(USERS, 9).argmax(-1).cpu().numpy()


def timing(call, device, warmup, repeats, records):
    """Measure wall-clock duration. Restore replay state and synchronize before starting."""
    sync = device == 'cuda'
    elapsed = np.empty(repeats, dtype=np.float64)
    for i in range(-warmup, repeats):
        j = i % len(records)
        c, past = records[j]
        # Memory replaces its frame list and previous observation on each update.
        history = copy(past)
        if sync:
            torch.cuda.synchronize()
        start = perf_counter_ns()
        call(j, c, history)
        if sync:
            torch.cuda.synchronize()
        if i >= 0:
            elapsed[i] = (perf_counter_ns()-start) / 1e6
    return elapsed


@torch.inference_mode()
def measure(kind, actor, device, records, warmup, repeats):
    actor = actor.to(device).eval()
    inputs = [prepare(kind, c, copy(past)).to(device) for c, past in records]
    logits = [actor(x) for x in inputs]
    labels = np.stack([commands(y) for y in logits])

    def total(_, c, history):
        return commands(actor(prepare(kind, c, history).to(device)))

    for i, (c, past) in enumerate(records):
        if not np.array_equal(total(i, c, copy(past)), labels[i]):
            raise ValueError('Non-repeatable actions')
    stages = {
        'prepare': lambda i, c, history: prepare(kind, c, history),
        'forward': lambda i, c, history: actor(inputs[i]),
        'command': lambda i, c, history: commands(logits[i]),
        'total': total,
    }
    row = dict(method=kind, device=device, **complexity(kind, actor))
    raw = {}
    for name, fn in stages.items():
        values = timing(fn, 'cpu' if name == 'prepare' else device, warmup, repeats, records)
        raw[name] = values
        row[name+'_median_ms'], row[name+'_p95_ms'] = np.percentile(values, [50, 95]).tolist()
    return row, raw, labels


def checkpoint_plan(a):
    if a.random_smoke:
        return {}
    groups = {}
    for kind in a.methods:
        root = a.temporal_models if a.temporal_models and kind in ('current', 'gru') else a.models
        groups.setdefault(root, []).append(kind)
    specs = {}
    contract = None
    for root, methods in groups.items():
        cfg = motion_eval.plan(argparse.Namespace(
            methods=methods, models=root, seeds=[a.seed], layouts=[DEV[0]], compare_old=False,
            speeds=[motion_eval.CONF['common']['ue_speed']], steps=(a.examples+HISTORY)*STEPS))
        if any(kind not in motion_eval.OLD for kind in methods):
            info = json.loads((root/str(a.seed)/'config.json').read_text(encoding='utf8'))
            for key in ('root', 'seeds', 'kinds'):
                info['args'].pop(key, None)
            if contract is not None and info != contract:
                raise ValueError('Mismatched training protocols across checkpoint roots')
            contract = info
        specs.update({spec['kind']: spec for spec in cfg['actors'].values()})
    if set(specs) != set(a.methods):
        raise ValueError('Missing checkpoint')
    return specs


def actor_for(kind, spec):
    if spec is None:
        return make_actor(kind) if kind in motion_eval.OLD else motion_model.Actor(kind)
    if kind not in motion_eval.OLD:
        return motion_model.load(spec)
    path = Path(spec['path'])
    if digest(path) != spec['sha256']:
        raise ValueError('Historical model changed')
    ck = torch.load(path, map_location='cpu', weights_only=True)
    if (ck['kind'], ck['seed'], ck['panel'], ck['period'], ck['reward']) != (
            kind, spec['seed'], 'main', STEPS, 'team'):
        raise ValueError('Unexpected historical model')
    actor = make_actor(kind)
    actor.load_state_dict(ck['actor'])
    return actor


def code_hashes():
    paths = [Path(__file__), *(ROOT/f'scripts/{name}.py' for name in
             ('motion_model', 'motion_data', 'motion_eval', 'peer_models', 'peer_features',
              'peer_light', 'peer_tokens', 'peer_confirm', 'peer_assess'))]
    return sources(*paths)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--models', type=Path)
    group.add_argument('--random-smoke', action='store_true')
    p.add_argument('--temporal-models', type=Path, help='Separate training root for current and gru')
    p.add_argument('--host-load', default='Uncontrolled', help='Concurrent workload during timing')
    p.add_argument('--seed', type=int, default=827)
    p.add_argument('--methods', nargs='+', default=list(METHODS), choices=(*motion_model.KINDS, *motion_eval.OLD))
    p.add_argument('--devices', nargs='+', choices=('cpu', 'cuda'), default=['cpu', 'cuda'])
    p.add_argument('--examples', type=int, default=16)
    p.add_argument('--warmup', type=int, default=32)
    p.add_argument('--repeats', type=int, default=256)
    a = p.parse_args(argv)
    if a.random_smoke and a.temporal_models is not None:
        p.error('--temporal-models requires --models')
    if min(a.examples, a.repeats, a.warmup) < 1 or a.repeats % a.examples:
        p.error('Choose positive counts and an integer number of replay cycles')
    if any(len(x) != len(set(x)) for x in (a.methods, a.devices)):
        p.error('Duplicate device or method')
    if 'cuda' in a.devices and not torch.cuda.is_available():
        p.error('CUDA unavailable. Use --devices cpu for the CPU-only benchmark.')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(a.seed)
    before = code_hashes()
    specs = checkpoint_plan(a)
    a.root.mkdir(parents=True, exist_ok=False)
    records, trace = examples(a.examples)
    cfg = dict(protocol='peer-motion-latency-v1', execution='deterministic', actor_only=True,
               weights='random smoke' if a.random_smoke else 'fixed final', specs=specs, trace=trace,
               users=USERS, cpu_threads=torch.get_num_threads(), torch=torch.__version__,
               numpy=np.__version__, processor=platform.processor(), platform=platform.platform(),
               cuda=torch.version.cuda, gpu=torch.cuda.get_device_name() if 'cuda' in a.devices else None,
               args={k:str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
               units='ms per 30-UE decision, separate wall-clock samples for each stage',
               stages=dict(prepare='CPU report features, history update, host tensor',
                           forward='FP32 actor on resident input',
                           command='finite check, argmax, return NumPy actions to CPU',
                           total='arrived report through CPU actions including transfers and CUDA sync'),
               exclusions='radio, transport, loading, simulation, critic, replay snapshot restoration',
               macs='dense matrix products only, including QK and AV and masked positions, excluding '
                    'bias, normalization, softmax, nonlinearities, elementwise gates and preprocessing')
    write(a.root/'config.json', cfg)
    write(a.root/'source_sha256.json', before)
    rows, samples, reference = [], {}, {}
    for kind in a.methods:
        actor = actor_for(kind, specs.get(kind))
        for device in a.devices:
            row, values, actions = measure(kind, actor, device, records, a.warmup, a.repeats)
            ref = reference.setdefault(kind, actions)
            row['action_differences_vs_first_device'] = int(np.count_nonzero(actions != ref))
            samples.update({f'{kind}_{device}_{k}':v for k, v in dict(values, actions=actions).items()})
            rows.append(row)
            print(kind, device, row['total_median_ms'], row['total_p95_ms'], flush=True)
    if before != code_hashes() or specs != checkpoint_plan(a):
        raise ValueError('Source or checkpoint changed during timing')
    np.savez_compressed(a.root/'samples.npz', **samples)
    with (a.root/'latency.csv').open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    write(a.root/'completed.json', {name:digest(a.root/name) for name in
                                  ('config.json', 'source_sha256.json', 'samples.npz', 'latency.csv')})


if __name__ == '__main__':
    main()
