"""Time short paper-MAPPO updates on the same topology and training budget."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_mobile_study import execute


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cpu', 'cuda'), required=True)
    parser.add_argument('--radio', choices=('numpy', 'cpu', 'cuda'), default='numpy')
    parser.add_argument('--horizon', type=int, default=32)
    parser.add_argument('--workers', type=int, default=2, help='environments per vectorized rollout')
    parser.add_argument('--matched-actor', choices=('track_mlp','transformer'),
                        help='benchmark a shared actor on the four-frame one-step team-rate protocol')
    args = parser.parse_args()
    stride = args.horizon * args.workers
    if args.workers < 1 or args.horizon < 1 or stride < 4:
        parser.error('four minibatches require at least four worker-steps per update')
    name = f'{args.device}_{args.radio}_w{args.workers}_h{args.horizon}_{time.time_ns()}'
    if args.matched_actor:
        name = f'{args.matched_actor}_{name}'
    out = ROOT / 'analysis_outputs' / 'execution_audit' / name
    settings = dict(algorithm_name='mappo', scenario_name='ExecutionAudit', env_name='Engineering',
                    radio_model='paper', paper_actor='mobility', reward_mode='paper',
                    backhaul_lo=50_000_000, backhaul_hi=200_000_000, rate_req_lo_mbps=2,
                    rate_req_hi_mbps=20, seed=828, ue_speed=15, obs_frames=4, obs_neighbor_ues=0,
                    n_rollout_threads=args.workers, n_training_threads=1, vec_env='dummy', episode_length=args.horizon,
                    num_env_steps=stride * 3, ppo_epoch=5, num_mini_batch=4, experiment_name=name,
                    device=args.device, paper_radio_device=args.radio)
    if args.matched_actor:
        from run_paper_mobile import COMMON
        settings = COMMON | settings | dict(paper_actor=args.matched_actor,paper_share_actor=1,
            ap_min_distance=0, gamma=0, reward_mode='team_rate',paper_peer_baseline=1)
        if args.workers < 2:
            parser.error('matched peer-credit protocol requires at least two rollout workers')
    execute('train_main.py', settings, ['no_training_validation'], out / 'train.log')
    run = ROOT / 'results/Engineering/ExecutionAudit/mappo' / name / 'run1'
    with (run / 'logs/curve.csv').open(encoding='utf-8-sig') as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 3 or int(rows[-1]['environment_steps']) != settings['num_env_steps']:
        raise RuntimeError(f'Incomplete timing data in {run}')
    steady = rows[1:]  # exclude first-use kernel and allocator startup
    result = dict(run=str(run), settings=settings, rollout_s=median(float(r['rollout_seconds']) for r in steady),
                  update_s=median(float(r['update_seconds']) for r in steady))
    result['steps_per_second'] = stride / (result['rollout_s'] + result['update_s'])
    (out / 'timing.json').write_text(json.dumps(result, indent=2), encoding='utf8')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
