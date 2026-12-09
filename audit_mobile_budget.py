"""Development-only compute budget audit; all checkpoints see the same 20 validation scenarios."""
import argparse
from functools import partial
import json
from pathlib import Path
import time

import numpy as np

from run_mobile_study import P, ROOT, execute, read, write, training_manifest

BUDGETS = (9600, 19200, 38400)
SEEDS = (733, 769)
SPEEDS = (0, 30)
ACTORS = ('mlp', 'transformer')
PANEL = tuple(range(91000, 91020))
OUT = ROOT/'analysis_outputs'/'mobile-budget-audit'


def scenario(config, seed):
    from envs.env_iicms_mobile import IICMSMobileDiscreteActionEnv
    env = IICMSMobileDiscreteActionEnv()
    env.configure(argparse.Namespace(**(config | {'seed':seed})))
    return env


def validate(run, seeds=PANEL, horizon=200, width=8):
    import torch
    from envs.env_wrappers import make_vec_env
    from select_best_checkpoint import make_policy
    from utils.policy_evaluation import SharedPolicyActor
    config = read(run/'config.json')
    if config['use_recurrent_policy'] or config['use_naive_recurrent_policy']:
        raise ValueError('Expected feed-forward policy')
    torch.set_num_threads(config['n_training_threads'])
    from utils.execution import resolve_device
    device = resolve_device(argparse.Namespace(**config))
    sample = scenario(config, seeds[0])
    policy = make_policy(argparse.Namespace(**config), sample, device)
    sample.close()
    policy.actor.load_state_dict(torch.load(run/'models/actor.pt', weights_only=True, map_location=device))
    policy.actor.eval()
    scores = []
    start = time.perf_counter()
    for first in range(0,len(seeds),width):
        group = seeds[first:first+width]
        envs = make_vec_env([partial(scenario,config,s) for s in group],'subproc')
        try:
            obs = envs.reset()
            batch, users, dim = obs.shape
            actor = SharedPolicyActor(policy,device,batch*users)
            eye = np.eye(envs.action_space[0].nvec[0], dtype=np.float32)
            rates = np.empty((horizon,batch))
            for t in range(horizon):
                actions = actor.act(obs.reshape(-1,dim)).reshape(batch,users)
                obs, _, dones, summaries = envs.step_compact(eye[actions],per_env=True)
                if np.any(dones) and t+1 < horizon:
                    raise RuntimeError('Unexpected validation trajectory reset')
                rates[t] = [summary['sum_rate_mbps'] for summary in summaries]
            scores.extend(rates.mean(axis=0).tolist())
        finally:
            envs.close()
    return {'seeds':list(seeds),'horizon':horizon,'rates_mbps':scores,'mean_mbps':float(np.mean(scores)),
            'validation_seconds':time.perf_counter()-start}


def run_cell(actor,speed,seed,target,previous):
    folder = OUT/f'v{speed}'/f'{actor}_s{seed}'/str(target)
    record = folder/'result.json'
    if record.exists():
        return read(record)
    name = f'budget_v1_{actor}_v{speed}_s{seed}_n{target}'
    common = P['common']
    options = common | P['actors'][actor] | dict(experiment_name=name, seed=seed, ue_speed=speed,
        lr=1e-4, n_rollout_threads=8,vec_env='subproc',episode_length=200,num_env_steps=target,
        num_mini_batch=100, save_interval=1)
    parent = ROOT/'results'/common['env_name']/common['scenario_name']/'mappo'/name
    runs = sorted(parent.glob('run*'),key=lambda p:int(p.name[3:]))
    if not runs or not (runs[-1]/'train_completed.json').exists():
        resume = Path(previous['run'])/'models/training_state.pt' if previous else None
        if runs and (runs[-1]/'models/training_state.pt').exists():
            resume = runs[-1]/'models/training_state.pt'
        if resume is not None:
            options['resume_training_state'] = resume
        execute('train_main.py',options,['use_feature_normalization','no_training_validation','save_training_state'],folder/'train.log')
    run = max(parent.glob('run*'),key=lambda p:int(p.name[3:]))
    result = validate(run) | {'run':str(run),'steps':target,'training_seed':seed,'actor':actor,'speed':speed}
    write(record,result)
    return result


def main():
    snapshot = training_manifest()
    path = OUT/'sources.json'
    if path.exists() and read(path)!=snapshot:
        raise ValueError('Budget audit sources changed')
    write(path,snapshot)
    for seed in SEEDS:
        for speed in SPEEDS:
            for target in BUDGETS:
                for actor in ACTORS:
                    folder = OUT/f'v{speed}'/f'{actor}_s{seed}'
                    idx = BUDGETS.index(target)
                    previous = read(folder/str(BUDGETS[idx-1])/'result.json') if idx else None
                    write(OUT/'status.json',dict(phase='running',steps=target,speed=speed,actor=actor,seed=seed))
                    current = run_cell(actor,speed,seed,target,previous)
                    if previous:
                        differences = np.asarray(current['rates_mbps']) - previous['rates_mbps']
                        paired = np.random.default_rng(88192).choice(differences, (20000,len(PANEL))).mean(1)
                        write(folder/str(target)/'gain_over_previous.json', {
                            'from_steps':previous['steps'], 'to_steps':target,
                            'gain_mbps':float(differences.mean()),
                            'paired_scene_ci95_mbps':np.quantile(paired,[.025,.975]).tolist(),
                        })
    rows = []
    rng = np.random.default_rng(88192)
    indices = rng.integers(len(PANEL),size=(20000,len(PANEL)))
    for seed in SEEDS:
        for speed in SPEEDS:
            for actor in ACTORS:
                folder = OUT/f'v{speed}'/f'{actor}_s{seed}'
                ref = np.asarray(read(folder/str(BUDGETS[-1])/'result.json')['rates_mbps'])
                for target in BUDGETS[:-1]:
                    score = np.asarray(read(folder/str(target)/'result.json')['rates_mbps'])
                    rel = 100*(score[indices]-ref[indices]).mean(1)/ref[indices].mean(1)
                    rows.append(dict(seed=seed,speed=speed,actor=actor,budget=target,
                        delta_mbps=float((score-ref).mean()),relative_percent=100*float((score-ref).mean()/ref.mean()),
                        ci95_percent=np.quantile(rel,[.025,.975]).tolist()))
    # Each seed/speed/actor must independently clear the registered practical margin.
    # This is an exploratory validation decision conditional on these two training seeds.
    decisions = {}
    for target in BUDGETS[:-1]:
        cells = [row for row in rows if row['budget'] == target]
        decisions[str(target)] = {
            'reference_steps':BUDGETS[-1],
            'all_cells_lower_95_above_minus_1pct':all(row['ci95_percent'][0] >= -1.0 for row in cells),
            'failed_or_uncertain_cells':[row for row in cells if row['ci95_percent'][0] < -1.0],
        }
    write(OUT/'paired_comparisons.json',{'per_cell':rows,'budget_decision':decisions})
    write(OUT/'status.json',{'phase':'complete'})


if __name__ == '__main__':
    main()
