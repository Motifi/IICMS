"""Windows-local paper comparison. Development and smoke panels only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json

import numpy as np

from run_mobile_study import ROOT, execute, manifest, read, write

SPEEDS = (0, 5, 15, 30)
ACTORS = ('original', 'mobility')
OUT = ROOT / 'analysis_outputs' / 'paper_mobile'
COMMON = dict(env_name='IICMSMobility', scenario_name='PaperMobile', algorithm_name='mappo',
              radio_model='paper', reward_mode='paper', num_aps=30, num_agents=30, antennas_per_ap=4,
              backhaul_lo=50e6, backhaul_hi=200e6, rate_req_lo_mbps=2, rate_req_hi_mbps=20,
              ap_min_distance=0, slot_dt=.5, objective_horizon=200, qos_penalty_weight=0,
              obs_frames=4, obs_neighbor_ues=0, lr=.0003, critic_lr=.0003, ppo_epoch=5,
              n_training_threads=1, log_interval=1, vec_env='dummy')


def run_cell(folder, stage, speed, actor, seed, steps, execution, *, panel=None, experiment_prefix=None):
    if panel is None:
        panel = (90450, 1, 'diagnostic') if stage == 'smoke' else (90500, 8, 'validation')
    seed_start, episodes, phase = panel
    cell = folder / f'v{speed}' / f'{actor}_s{seed}'
    if (cell / 'evaluation.json').exists():
        previous = read(cell / 'evaluation.json')
        if (previous['evaluation_seeds'] != list(range(seed_start, seed_start + episodes))
                or previous['evaluation_phase'] != phase or previous['config']['num_env_steps'] != steps):
            raise ValueError(f'Cached cell has a different panel or budget: {cell}')
        return previous
    name = f'{experiment_prefix or folder.name}_v{speed}_{actor}_s{seed}'
    settings = COMMON | execution | dict(experiment_name=name, paper_actor=actor, seed=seed, ue_speed=speed,
                             num_env_steps=steps, episode_length=4 if stage == 'smoke' else 200,
                             n_rollout_threads=1 if stage == 'smoke' else 2,
                             num_mini_batch=1 if stage == 'smoke' else 4)
    parent = ROOT / 'results/IICMSMobility/PaperMobile/mappo' / name
    completed = list(parent.glob('run*/train_completed.json'))
    if not completed:
        flags = ['no_training_validation']
        if stage == 'dev':
            flags.append('save_training_state')
            states = sorted(parent.glob('run*/models/training_state.pt'),
                            key=lambda path: int(path.parents[1].name[3:]))
            if states:
                settings['resume_training_state'] = states[-1]
        execute('train_main.py', settings, flags, cell / 'train.log')
        completed = list(parent.glob('run*/train_completed.json'))
    run = max(completed, key=lambda p: int(p.parent.name[3:])).parent
    execute('evaluate_iicms.py', dict(run_dir=run, seed_start=seed_start, episodes=episodes,
            horizon=200, checkpoint='actor', phase=phase, policy_label=actor,
            out=cell / 'evaluation'), [], cell / 'eval.log')
    evaluation = read(cell / 'evaluation' / f'{run.name}.json')
    if evaluation['objective_seconds'] != 100:
        raise ValueError('Wrong evaluation duration')
    write(cell / 'evaluation.json', evaluation)
    print(speed, actor, seed, evaluation['sum_rate_mbps'], flush=True)
    return evaluation


def summarize(folder, pairs, seeds, stage):
    originals, gains = [], []
    for speed in SPEEDS:
        base, delta = [], []
        for seed in seeds:
            a, b = (pairs[speed, seed, actor] for actor in ACTORS)
            if a['evaluation_protocol']['test_protocol_id'] != b['evaluation_protocol']['test_protocol_id']:
                raise ValueError('Unpaired environments')
            first, second = (np.array([s['sum_rate_mbps'] for s in e['scenarios']]) for e in (a, b))
            base.append(first)
            delta.append(second - first)
        originals.append(base)
        gains.append(delta)
    originals, gains = np.array(originals), np.array(gains)
    avg = gains.mean(axis=(1, 2))
    base = originals.mean(axis=(1, 2))
    summary = dict(stage=stage, speeds=SPEEDS, training_seeds=seeds, baseline_mbps=base.tolist(),
                   mobility_mbps=(base + avg).tolist(), gain_mbps=avg.tolist(), gain_percent=(100*avg/base).tolist())
    if stage == 'dev':
        rng = np.random.default_rng(811)
        nt, ns = gains.shape[1:]
        ti = rng.integers(nt, size=(5000, nt, 1))
        si = rng.integers(ns, size=(5000, 1, ns))
        draw = gains[:, ti, si].mean(axis=(2, 3))
        def interval(values):
            return np.percentile(values, [2.5, 97.5], axis=-1).T.tolist()
        x = np.array(SPEEDS) - np.mean(SPEEDS)
        slope = x / (x @ x)
        summary.update(gain_ci95=interval(draw), gain_percent_ci95=interval(100*draw/originals[:, ti, si].mean(axis=(2, 3))), adjacent_gain_change=np.diff(avg).tolist(),
                       adjacent_ci95=interval(np.diff(draw, axis=0)), slope_mbps_per_mps=float(slope @ avg),
                       slope_ci95=interval(slope @ draw))
    write(folder / 'summary.json', summary)
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('smoke', 'dev'))
    parser.add_argument('--steps', type=int, choices=(9600, 19200), default=9600)
    parser.add_argument('--device', choices=('cpu', 'cuda', 'auto'), default='auto')
    parser.add_argument('--paper_radio_device', choices=('numpy', 'cpu', 'cuda'), default='numpy')
    parser.add_argument('--jobs', type=int, help='concurrent experiment cells; defaults to one on GPU, three on CPU')
    args = parser.parse_args()
    from utils.execution import resolve_device
    execution = dict(device=resolve_device(args).type, paper_radio_device=args.paper_radio_device)
    uses_gpu = 'cuda' in execution.values()
    jobs = args.jobs if args.jobs is not None else (1 if uses_gpu else 3)
    if jobs < 1:
        parser.error('--jobs must be positive')
    steps = 4 if args.stage == 'smoke' else args.steps
    seeds = (137,) if args.stage == 'smoke' else (137, 251)
    sources = manifest()
    revision = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()[:12]
    folder = OUT / f'paper_{args.stage}_{steps}_{revision}_{execution["device"]}_{args.paper_radio_device}'
    write(folder / 'sources.json', sources)
    keys = [(v, s, a) for s in seeds for v in SPEEDS for a in ACTORS]
    def run(key):
        if manifest() != sources:
            raise RuntimeError('Sources changed during this panel')
        v, s, a = key
        return run_cell(folder, args.stage, v, a, s, steps, execution)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        pairs = dict(zip(keys, pool.map(run, keys)))
    if manifest() != sources:
        raise RuntimeError('Discard panel with changed sources')
    summarize(folder, pairs, seeds, args.stage)


if __name__ == '__main__':
    main()
