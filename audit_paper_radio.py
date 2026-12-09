"""200-step engineering audit of Eqs. (5), (15) and the mobile aging extension."""
from argparse import ArgumentParser, Namespace
import hashlib
import json
from pathlib import Path

import numpy as np

from envs.env_iicms_mobile import IICMSMobileDiscreteActionEnv


def run(speed, aging, seed, steps):
    config = dict(radio_model='paper', num_agents=30, num_aps=30, antennas_per_ap=4,
                  backhaul_lo=50e6, backhaul_hi=200e6, rate_req_lo_mbps=2, rate_req_hi_mbps=20,
                  cluster_sizes='2,3,4,5', ap_min_distance=0, seed=seed, ue_speed=speed,
                  csi_aging=int(aging), slot_dt=.5, obs_frames=4, reward_mode='paper',
                  mobility='rwp', paper_xi=1, paper_states=16, paper_markov_keep=.9, paper_csi_age_ms=1.)
    env = IICMSMobileDiscreteActionEnv()
    env.configure(Namespace(**config))
    env.seed(seed)
    env.reset()
    eye = np.eye(env.joint_num_actions)
    rows = []
    path = hashlib.sha256()
    path.update(env.env.aps_xy.tobytes())
    path.update(env.env.backhaul_caps.tobytes())
    peak = 0.
    peak_util = 0.
    for step in range(steps):
        # Balanced rotating schedule exercises all nine actions without future data.
        action = (np.arange(env.num_agent) + step) % len(eye)
        _, _, _, summary = env.step_compact(eye[action])
        m = env.env._last_physical_metrics
        path.update(env.env.users_xy.tobytes())
        path.update(env.env._radio.state.tobytes())
        raw = env.env.bandwidth_hz * np.log2(1 + m['sinr'])
        np.testing.assert_allclose(raw, m['rate_pre'], rtol=1e-12)
        np.testing.assert_allclose(m['rate'] @ m['served_by_ap'], m['effective_load'], rtol=1e-12)
        np.testing.assert_allclose(m['rate'].sum() / 1e6, summary['sum_rate_mbps'], rtol=1e-12)
        peak = max(peak, float(m['max_ap_power'].max()))
        peak_util = max(peak_util, float(np.max(m['effective_load'] / env.env.backhaul_caps)))
        if peak > env.env.power_w + 1e-12 or peak_util > 1 + 1e-12:
            raise AssertionError('AP radio power or backhaul capacity exceeded')
        rows.append(summary['sum_rate_mbps'])
    env.close()
    return dict(config=config, steps=steps, peak_ap_w=peak, peak_ap_backhaul_fraction=peak_util,
                delivered_sum_rate_mbps=float(np.mean(rows)), step_sum_rate_mbps=rows,
                topology_trajectory_markov_sha256=path.hexdigest())


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=87510)
    parser.add_argument('--steps', type=int, default=200)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error('--steps must be positive')
    records = []
    for speed in (0, 5, 15, 30):
        ideal = run(speed, False, args.seed, args.steps)
        aged = run(speed, True, args.seed, args.steps)
        if ideal['topology_trajectory_markov_sha256'] != aged['topology_trajectory_markov_sha256']:
            raise AssertionError('Population, trajectories, capacities or fading state differ')
        if speed == 0:
            np.testing.assert_array_equal(ideal['step_sum_rate_mbps'], aged['step_sum_rate_mbps'])
        records.extend((ideal, aged))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(records, indent=2), encoding='utf-8')
    for r in records:
        print(r['config']['ue_speed'], r['config']['csi_aging'], round(r['delivered_sum_rate_mbps'], 3))


if __name__ == '__main__':
    main()

