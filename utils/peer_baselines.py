"""Causal reference policies for the nine-action physical peer-CSI experiment.

The greedy policy ranks upgrades against the all-NC configuration using an
approximate large-scale sum rate. It never simulates actions on true channels.
"""
from __future__ import annotations

import numpy as np


FIXED = ('NC',) + tuple(f'{mode}_L{size}' for mode in ('CB', 'JT') for size in range(2, 6))
SUPPORTED = FIXED + ('gap', 'greedy')


def choose_actions(core, name: str) -> np.ndarray:
    """Return joint-action indices in UE order, before the environment steps."""
    if name not in SUPPORTED:
        raise ValueError(f'Unknown peer baseline {name!r}')
    indices = {label: i for i, label in enumerate(core.action_names)}
    if name in FIXED:
        return np.full(core.agent_num, indices[name], dtype=np.int64)
    # Require the causal report even at reset. decision_link_gain would
    # otherwise fall back to the simulator's current unreported channel.
    if core._radio_report is None:
        raise ValueError('A causal radio report is required')
    gain = core.decision_link_gain
    order = core._candidate_ap_order()
    if name == 'gap':
        first, second = np.take_along_axis(gain, order[:, :2], axis=1).T
        return np.where(first < 10.0 ** 0.3 * second, indices['JT_L2'],
                        np.where(first < 10.0 * second, indices['CB_L2'], indices['NC'])).astype(np.int64)
    if order.shape[1] != 5 or set(indices) != set(FIXED):
        raise ValueError('Greedy requires Top-L with L=2,3,4,5 and NC')
    return _greedy(core, gain, order, indices)


def _greedy(core, gain, order, indices):
    p = core.physical_parameters
    users, aps = gain.shape
    row = np.arange(users)
    main, other = order[:, 0], order[:, 1:]
    load = np.bincount(main, minlength=aps)
    antennas = core.antennas_per_ap
    occupied = load > 0
    pilot_ms = p.pilot_symbols * p.pilot_symbol_us / 1000.0
    eff_mhz = core.bandwidth_hz / 1e6 * p.downlink_data_fraction * (1 - pilot_ms / p.radio_block_ms)
    noise = 1.380649e-23 * 290 * core.bandwidth_hz * 10 ** (p.noise_figure_db / 10) / core.power_w
    caps = core.backhaul_caps / 1e6
    # Reserve capacity for the last reported pending work. Already prefetched
    # bits at the radio do not compete for transmission a second time.
    delay_ms = core._radio_report.metrics.get('fronthaul_queue_delay_ms', 0.0)
    budget = caps * np.maximum(0.0, 1.0 - delay_ms / (1000 * core.slot_dt))

    def rate(signal, interference):
        return eff_mhz * p.spectral_efficiency(signal / np.maximum(interference, noise))

    # Expected matched-filter gain with equal power splitting. Predictions are
    # in units of AP power and intentionally omit small-scale fading.
    load0 = load[main]
    g0 = gain[row, main] / load0
    signal = antennas * g0
    interf = noise + gain @ occupied - g0
    nc_bound = np.minimum(p.traffic_mbps, budget[main] / load0)
    nc = np.minimum(nc_bound, rate(signal, interf))
    # Approximate external costs of each extra JT stream: switching on an idle
    # AP adds interference everywhere. At a busy AP it dilutes existing power.
    diluted = np.minimum(budget[main] / (load0 + 1),
                         rate(signal * load0 / (load0 + 1), interf + g0 / (load0 + 1)))
    jt_cost = np.bincount(main, np.maximum(0, nc - diluted), minlength=aps)
    idle_loss = np.maximum(0, nc[:, None] - rate(signal[:, None], interf[:, None] + gain))
    jt_cost[~occupied] = idle_loss[:, ~occupied].sum(0)
    # Estimate one array dimension spent protecting a user during CB.
    cb_loss = np.maximum(0, nc - rate((antennas - 1) * g0, interf))
    cb_cost = np.bincount(main, cb_loss, minlength=aps)

    extra_gain = gain[row[:, None], other]
    busy = occupied[other]
    in_cluster = extra_gain * busy
    cb_i = interf[:, None] - in_cluster.cumsum(1)
    cb_rate = np.minimum(nc_bound[:, None], rate(signal[:, None], cb_i))
    cb_net = cb_rate - nc[:, None] - cb_cost[other].cumsum(1)
    branch = extra_gain / (load[other] + 1)
    if p.jt_combining == 'coherent':
        jt_power = (np.sqrt(g0[:, None]) + np.sqrt(branch).cumsum(1)) ** 2
    else:
        jt_power = g0[:, None] + branch.cumsum(1)
    jt_i = interf[:, None] - (branch * busy).cumsum(1)
    jt_bound = np.minimum.accumulate(budget[other] / (load[other] + 1), axis=1)
    jt_rate = np.minimum(np.minimum(nc_bound[:, None], jt_bound), rate(antennas * jt_power, jt_i))
    external = jt_cost[other] - idle_loss[row[:, None], other] * ~busy
    jt_net = jt_rate - nc[:, None] - external.cumsum(1)

    # Reserve branch loads greedily in descending positive net Mbps. This is
    # a conservative screening proxy: each candidate reserves its own control
    # copies even on shared links. The simulator accounts for actual reuse.
    profiles = np.concatenate([cb_net, jt_net], axis=1)
    rates = np.concatenate([cb_rate, jt_rate], axis=1)
    protocol = getattr(p, 'peer_csi', 'off')
    records = min(users, p.pilot_symbols) if protocol == 'pilot' else users
    message = (16 + records * antennas * 4) * 8 / (p.radio_block_ms * 1000)
    headroom = np.maximum(0, budget - np.bincount(main, nc, minlength=aps))
    spare = np.maximum(0, p.max_ap_streams - load)
    protect = np.where(occupied, getattr(p, 'peer_max_protections', 2), 0)
    action = np.full(users, indices['NC'], dtype=np.int64)
    action_ids = [indices[name] for name in FIXED[1:]]
    for flat in np.argsort(-profiles, axis=None, kind='stable'):
        u, choice = divmod(int(flat), 8)
        if profiles[u, choice] <= 0:
            break
        if action[u] != indices['NC']:
            continue
        is_joint = choice >= 4
        count = choice % 4 + 1
        a = main[u]
        partners = other[u, :count]
        control = message if is_joint or protocol in ('matrix', 'pilot') else 0.0
        primary_charge = rates[u, choice] - nc[u] + count * control
        if headroom[a] < primary_charge:
            continue
        charge = rates[u, choice] + count * control if is_joint else control
        slots = spare if is_joint else protect
        # Idle APs cost signaling but need no protection slot.
        if any(headroom[b] < charge or ((is_joint or occupied[b]) and slots[b] <= 0)
               for b in partners):
            continue
        action[u] = action_ids[choice]
        headroom[a] -= primary_charge
        headroom[partners] -= charge
        slots[partners] -= 1
    return action
