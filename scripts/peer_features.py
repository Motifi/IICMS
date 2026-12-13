"""Reported AP features and shared decentralized actors for physical peer CSI.

Both actors assume the controller can provide each UE with summaries for its
five candidates. Counts, exposure and pilot quality are derived from the same
arrived slow-gain report. They require more information than Eq. (19).
"""
from __future__ import annotations

import numpy as np


FEATURES = (
    'rank', 'snr_db', 'gap_db', 'pilot_quality', 'other_gain_share',
    'other_ue_exposure', 'capacity', 'primary_count', 'no_primary',
    'second_count', 'candidate_count', 'stream_fraction', 'pending_delay',
    'buffer_fraction', 'delivered_copies', 'control_fraction', 'own_stream',
    'in_cluster', 'cb_nontransmitter', 'interference_share', 'nc', 'cb', 'jt',
    'own_rate', 'cb_active', 'cluster_size',
)
DIM = len(FEATURES)
LABELS = tuple(f'{m}_L{l}' for m in ('JT', 'CB') for l in range(2, 6)) + ('NC',)


def tokens(c) -> np.ndarray:
    """Return [UE, rank, feature] without reading live channels or payload queues."""
    report = c._radio_report
    if report is None:
        raise ValueError('Peer tokens require an arrived radio report')
    if tuple(c.action_names) != LABELS:
        raise ValueError('Expected JT and CB Top-L 2..5 followed by NC')
    p = c.physical_parameters
    gain = report.gain
    users, aps = gain.shape
    order = c._candidate_ap_order()
    if order.shape != (users, 5):
        raise ValueError('Five candidate APs are required')
    rows = np.arange(users)
    ue = rows[:, None]
    beta = gain[ue, order]
    noise = 1.380649e-23 * 290 * c.bandwidth_hz * 10 ** (p.noise_figure_db / 10)
    floor = noise / c.power_w
    # Same reused pilot map and pilot observation variance as PhysicalDownlink.
    groups = min(users, p.pilot_symbols)
    pilot = rows % groups
    pilot_sum = np.full((groups, aps), noise / (p.pilot_symbols * p.pilot_power_w))
    np.add.at(pilot_sum, pilot, gain)
    quality = beta / pilot_sum[pilot[:, None], order]
    primary = np.bincount(order[:, 0], minlength=aps)
    second = np.bincount(order[:, 1], minlength=aps)
    candidacy = np.bincount(order.ravel(), minlength=aps)
    # Potential interference footprint of switching this AP on, excluding
    # the focal UE. Normalize each victim by its own total received power.
    normalized = gain / (gain.sum(axis=1, keepdims=True) + floor)
    exposure = normalized.sum(axis=0)[order] - normalized[ue, order]
    other_gain = gain.sum(axis=1, keepdims=True) - beta[:, :1] + floor
    relative = beta / np.maximum(beta[:, :1], 1e-30)

    m = report.metrics
    zeros = np.zeros(aps)
    empty = np.zeros_like(gain)
    cap = c.backhaul_caps
    budget = np.maximum(cap * c.slot_dt, 1.)
    serving = m.get('serving_fraction', empty)[ue, order]
    if not m:
        # Until telemetry arrives, the initial report's cluster list may alias
        # live bookkeeping in the simulator. Its known initial schedule is NC.
        length = np.ones(users, dtype=int)
        member = order == order[:, :1]
    else:
        length = np.fromiter(map(len, report.clusters), dtype=int, count=users)
        cluster = np.zeros_like(gain, dtype=bool)
        cluster[np.repeat(rows, length), np.concatenate(report.clusters)] = True
        member = cluster[ue, order]
    # The reported cluster merges transmitting and protecting APs. A CB
    # member with no stream is a potential protector, not a confirmed null.
    cb = report.mode[:, None] == 1
    leakage = m.get('ap_interference', empty)
    leak_share = leakage[ue, order] / (leakage.sum(axis=1, keepdims=True) + noise)
    own = m.get('rate', np.zeros(users))[:, None]
    active = m.get('cb_active_fraction', np.zeros(users))[:, None]
    limit = p.max_ap_streams
    values = (
        np.arange(5) / 4,
        np.log10(np.maximum(beta / floor, 1e-8)) / 4,
        -np.log10(np.maximum(relative, 1e-8)) / 2,
        quality,
        np.where(order == order[:, :1], 0., beta / np.maximum(other_gain, floor)),
        exposure / limit,
        cap[order] / 1e8,
        primary[order] / limit,
        primary[order] == 0,
        second[order] / limit,
        candidacy[order] / 10,
        m.get('ap_streams', zeros)[order] / limit,
        m.get('fronthaul_queue_delay_ms', zeros)[order] / 10,
        m.get('fronthaul_queue_ratio', zeros)[order],
        (m.get('fronthaul_delivered_copies_bits', zeros) / budget)[order],
        (m.get('fronthaul_dl_control_bits', zeros) / budget)[order],
        serving,
        member,
        cb & member & (serving == 0),
        leak_share,
        report.mode[:, None] == 2,
        cb,
        report.mode[:, None] == 0,
        own / 1e8,
        active,
        length[:, None] / 5,
    )
    result = np.stack(np.broadcast_arrays(*values), axis=-1).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError('Invalid reported AP features')
    return result
