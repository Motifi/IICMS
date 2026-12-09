"""Run registered RSSI calibration and the frozen deterministic baseline panel."""
import argparse

from config import get_config
from evaluate_iicms import canonical_env_config
from run_mobile_study import OUT, P, ROOT, execute, manifest, read, write
from train_main import parse_args


def prepare(speed):
    directory = ROOT / 'analysis_outputs/mobile_rssi_registered' / f'v{speed}'
    args = vars(parse_args([], get_config()))
    args.update(P['common'], ue_speed=speed, pathloss_model='classic')
    cfg = dict(canonical_env_config(args), episode_length=P['episode_length'])
    path = directory / 'config.json'
    if path.exists():
        if read(path) != cfg:
            raise ValueError(f'Calibration configuration differs from registered environment in {path}')
    else:
        write(path, cfg)
    return directory


def calibrate(speed):
    directory = prepare(speed)
    reg = P['registered_baselines']
    start, end = P['tuning_seeds']
    execute('tune_rssi_thresholds.py', dict(
        run_dir=directory, validation_seed_start=start, screen_episodes=1,
        final_episodes=end-start+1, horizon=P['horizon'], cluster_size=reg['rssi_L'],
        low_grid=','.join(map(str,reg['rssi_low_grid'])),
        high_grid=','.join(map(str,reg['rssi_high_grid'])),
        finalists=len(reg['rssi_low_grid']) * len(reg['rssi_high_grid']),
        out=directory/'calibration'), [], directory/'calibration.log')


def evaluate(speed):
    lock = read(OUT / 'freeze.json')
    if lock['sources'] != manifest():
        raise ValueError('Source freeze mismatch')
    directory = prepare(speed)
    reg = P['registered_baselines']
    start, end = P['blind_seeds']
    jobs = {}
    for cluster in reg['cluster_policies']:
        prefix = 'sc' if cluster == 'static' else 'dc'
        for action in reg['fixed']:
            jobs[f'{prefix}_{action.lower()}'] = dict(cluster_policy=cluster, fixed_action=action)
        chosen = lock['rssi'][str(speed)][cluster]
        jobs[f'{prefix}_rssi'] = dict(cluster_policy=cluster, baseline_policy='rssi',
            rssi_cluster_size=reg['rssi_L'], rssi_threshold_lo=chosen['rssi_threshold_lo'],
            rssi_threshold_hi=chosen['rssi_threshold_hi'])
    jobs['dc_greedy'] = dict(cluster_policy='dynamic', baseline_policy='greedy', greedy_rounds=reg['greedy_rounds'])
    for label, settings in jobs.items():
        out = OUT / 'baselines' / f'v{speed}' / label
        output = out / f'{directory.name}.json'
        if output.exists():
            record = read(output)
            if (record['evaluation_seeds'] == list(range(start,end+1)) and record['horizon'] == P['horizon']
                    and record['policy_label'] == label and record['source_sha256'] and
                    all(lock['sources'].get(k) == v for k, v in record['source_sha256'].items()) and
                    read(out/'freeze.json') == lock):
                continue
            raise ValueError(f'Conflicting prior result at {output}')
        write(out/'freeze.json', lock)
        execute('evaluate_iicms.py', dict(run_dir=directory, episodes=end-start+1, seed_start=start,
            horizon=P['horizon'], phase='test', policy_label=label, out=out, **settings), [], out/'evaluation.log')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('prepare','calibrate','evaluate'))
    parser.add_argument('--speed', type=int, choices=P['speeds'], required=True)
    args = parser.parse_args()
    {'prepare':prepare, 'calibrate':calibrate, 'evaluate':evaluate}[args.stage](args.speed)
