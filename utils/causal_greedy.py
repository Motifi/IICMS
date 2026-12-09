"""Centralized causal coordinate search on a delayed large-scale rate surrogate."""
import numpy as np


def greedy_actions(core, rounds=2):
    report = core._radio_report
    if report is None or rounds < 1:
        raise ValueError("Greedy search requires an arrived physical report and positive rounds")
    params = core.physical_parameters
    gain = report.gain * core.power_w
    users, aps = gain.shape
    options = len(core.joint_actions)
    rows = np.arange(users)
    order = core._candidate_ap_order()
    serve = np.zeros((users, options, aps), dtype=bool)
    protect = np.zeros_like(serve)
    switching = np.zeros((users, options))
    previous = np.zeros((users, aps), dtype=bool)
    for u, cluster in enumerate(report.clusters):
        previous[u, list(cluster)] = True
    for action, ((mode, _), ranks) in enumerate(zip(core.joint_actions, core.joint_action_cluster_ranks)):
        cluster = order[:, list(ranks)]
        serving = cluster if mode == 0 else cluster[:, :1]
        serve[rows[:, None], action, serving] = True
        if mode == 1:
            protect[rows[:, None], action, cluster[:, 1:]] = True
        changed = ((serve[:, action] | protect[:, action]) != previous).any(axis=1) | (report.mode != mode)
        switching[:, action] = changed * (params.fronthaul_latency_ms + params.processing_ms) / (1000 * core.slot_dt)
    queue = report.metrics.get("fronthaul_queue_bits", np.zeros(aps))
    capacity = np.maximum(0, core.backhaul_caps - queue / core.slot_dt)
    noise = 1.380649e-23 * 290 * core.bandwidth_hz * 10 ** (params.noise_figure_db / 10)
    fraction = params.downlink_data_fraction * (1 - params.pilot_symbols * params.pilot_symbol_us / (params.radio_block_ms * 1000))

    def system_rate(profiles):
        tx = serve[rows, profiles]
        cb = protect[rows, profiles]
        loads = tx.sum(axis=1)
        share = 1 / np.maximum(loads, 1)
        # Equal stream powers, single-antenna interferers, mean array gain for desired beams.
        power = gain * share[:, None, :]
        desired = np.sqrt(power * tx).sum(axis=2) ** 2 if params.jt_combining == "coherent" else (power * tx).sum(axis=2)
        residual = np.where(cb, 1 / core.antennas_per_ap, 1.0)
        interference = (power * (loads[:, None, :] - tx) * residual).sum(axis=2)
        # Protecting additional UEs consumes spatial degrees of freedom at each transmitting AP.
        array_gain = np.maximum(1, core.antennas_per_ap - cb.sum(axis=1))
        beam_gain = (tx * array_gain[:, None, :]).sum(axis=2) / tx.sum(axis=2)
        air = core.bandwidth_hz * fraction * params.spectral_efficiency(desired * beam_gain / (noise + interference))
        duty = np.minimum(1, params.max_ap_streams * share)
        airtime = np.where(tx, duty[:, None, :], 1).min(axis=2)
        transport = np.where(tx, (capacity * share)[:, None, :], np.inf).min(axis=2)
        delivered = np.minimum(np.minimum(air * airtime, transport), params.traffic_mbps * 1e6)
        return (delivered * (1 - np.clip(switching[rows, profiles], 0, 1))).sum(axis=1)

    actions = np.full(users, core.action_names.index("NC"), dtype=int)
    evaluations = 0
    for _ in range(rounds):
        changed = False
        for u in rows:
            candidates = np.tile(actions, (options, 1))
            candidates[:, u] = np.arange(options)
            scores = system_rate(candidates)
            best = int(np.argmax(scores))
            evaluations += options
            if scores[best] > scores[actions[u]]:
                actions[u] = best
                changed = True
        if not changed:
            break
    return actions, evaluations
