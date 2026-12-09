"""Paired fixed-JT engineering sensitivity on diagnostic seeds."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from envs.env_iicms_mobile import IICMSMobileDiscreteActionEnv


def run_case(seed, speed, steps, combining, mapping, fraction):
    config = dict(radio_model='physical', num_aps=30, num_agents=30, antennas_per_ap=4,
                  cluster_sizes='2,3,4,5', cluster_action_mode='topk', mobility='rwp',
                  ue_speed=speed, slot_dt=0.5, pathloss_model='classic', csi_aging=1,
                  backhaul_lo=550e6, backhaul_hi=650e6, fronthaul_queue=1,
                  fronthaul_buffer_s=0.5, seed=seed, jt_combining=combining,
                  rate_mapping=mapping, downlink_data_fraction=fraction)
    env = IICMSMobileDiscreteActionEnv()
    env.configure(argparse.Namespace(**config))
    env.seed(seed)
    env.reset()
    action = np.eye(env.joint_num_actions)[env.joint_action_names.index('JT_L2')]
    actions = np.tile(action, (env.num_agent, 1))
    rates = []
    scenario = hashlib.sha256()
    scenario.update(env.env.aps_xy.tobytes())
    scenario.update(env.env.backhaul_caps.tobytes())
    maxima = dict(streams=0, power_w=0.0, dl_fraction=0.0, ul_fraction=0.0, copy_balance_error_bits=0.0)
    for _ in range(steps):
        env.step_compact(actions)
        scenario.update(env.env.users_xy.tobytes())
        m = env.env._last_physical_metrics
        rates.append(float(m['rate'].sum() / 1e6))
        capacity = m['fronthaul_service_capacity_bits']
        dl = (m['fronthaul_served_bits'] + m['fronthaul_dl_control_bits']) / capacity
        ul = m['fronthaul_ul_control_bits'] / m['fronthaul_ul_service_capacity_bits']
        residual = (m['fronthaul_arrival_bits'] + m['fronthaul_buffered_before_bits']
                    - m['fronthaul_delivered_copies_bits'] - m['fronthaul_current_drop_bits']
                    - m['fronthaul_queue_bits'])
        maxima['streams'] = max(maxima['streams'], int(m['max_ap_streams'].max()))
        maxima['power_w'] = max(maxima['power_w'], float(m['max_ap_power'].max()))
        maxima['dl_fraction'] = max(maxima['dl_fraction'], float(dl.max()))
        maxima['ul_fraction'] = max(maxima['ul_fraction'], float(ul.max()))
        maxima['copy_balance_error_bits'] = max(maxima['copy_balance_error_bits'], float(abs(residual).max()))
        if not (np.all(np.isfinite(m['rate'])) and maxima['streams'] <= 4 and maxima['power_w'] <= 0.200001
                and maxima['dl_fraction'] <= 1.000001 and maxima['ul_fraction'] <= 1.000001
                and maxima['copy_balance_error_bits'] < 1e-3):
            raise RuntimeError(f'Physical invariant failed with {maxima}')
    env.close()
    return dict(config=config, steps=steps, scenario_sha256=scenario.hexdigest(), peak=maxima,
                delivered_sum_rate_mbps=float(np.mean(rates)), step_sum_rate_mbps=rates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=87501)
    parser.add_argument('--speeds', nargs='+', type=float, default=[0, 5, 15, 30])
    parser.add_argument('--steps', type=int, default=200)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error('--steps must be positive')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for speed in args.speeds:
        cases = []
        for case in [('coherent', 'gap_capped', 0.75), ('power', 'gap_capped', 0.75),
                     ('coherent', 'shannon', 1.0)]:
            row = run_case(args.seed, speed, args.steps, *case)
            cases.append(row['scenario_sha256'])
            if len(set(cases)) != 1:
                raise RuntimeError('Paired topology, capacity or trajectory mismatch')
            rows.append(row)
            args.out.write_text(json.dumps(rows, indent=2), encoding='utf-8')
            print(speed, case, round(row['delivered_sum_rate_mbps'], 3), flush=True)


if __name__ == '__main__':
    main()
