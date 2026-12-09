"""Benchmark the production physical rollout environment with paired scenario streams."""
import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
from time import perf_counter

# One BLAS thread per environment; apply before importing NumPy in every spawned process.
for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np
from train_main import make_train_env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=6)
    parser.add_argument('--speed', type=float, default=15)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text(encoding='utf-8'))
    if cfg['radio_model'] != 'physical' or args.steps < 1:
        raise ValueError('Requires physical configuration and positive step count')
    base = 53027
    seeds = [base + i*1000 for i in range(8)]
    actions = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        indices = rng.integers(9, size=(args.steps+1, cfg['num_agents']))
        actions.append(np.eye(9,dtype=np.float32)[indices])
    actions = np.array(actions)
    result = dict(platform=platform.platform(),cpu=platform.processor(),logical_cpus=os.cpu_count(),
                  config=str(args.config.resolve()),config_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest(),
                  speed=args.speed,seeds=seeds,warmup_steps_per_seed=1,timed_steps_per_seed=args.steps,
                  action_sha256=hashlib.sha256(actions.tobytes()).hexdigest(),measurements=[])
    args.out.parent.mkdir(exist_ok=True,parents=True)
    reference = None
    for width in (1,2,4,8):
        elapsed = 0
        digests = []
        for first in range(0,len(seeds),width):
            worker_cfg = argparse.Namespace(**(cfg | dict(seed=seeds[first], ue_speed=args.speed,episode_length=args.steps+2,
                                                          n_rollout_threads=width, vec_env='subproc')))
            env = make_train_env(worker_cfg)
            group = actions[first:first+width]
            state_hash = [hashlib.sha256() for _ in range(width)]
            try:
                env.reset()
                env.step_compact(group[:,0])
                for t in range(1,args.steps+1):
                    start = perf_counter()
                    obs, rewards, dones, _ = env.step_compact(group[:,t])
                    elapsed += perf_counter() - start
                    for i in range(width):
                        for value in (obs[i],rewards[i],dones[i]):
                            state_hash[i].update(np.ascontiguousarray(value).tobytes())
                digests.extend(h.hexdigest() for h in state_hash)
            finally:
                env.close()
        if reference is None:
            reference = digests
            serial_seconds = elapsed
        row = dict(workers=width,elapsed_seconds=elapsed,env_steps_per_second=len(seeds)*args.steps/elapsed,
                   speedup=serial_seconds/elapsed, matches_reference=digests==reference, scenario_output_sha256=digests)
        result['measurements'].append(row)
        args.out.write_text(json.dumps(result,indent=2),encoding='utf-8')
        print(json.dumps({k:v for k,v in row.items() if k!='scenario_output_sha256'}),flush=True)
        if digests != reference:
            raise ValueError('Output mismatch across worker counts')


if __name__ == '__main__':
    main()
