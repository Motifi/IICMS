"""Decision-time intervention selection and offline labels for the paper radio."""
import numpy as np

from envs.paper_downlink import feasible_rates, paper_beams
from envs.physical_downlink import downlink_links


def intervention_targets(obs, requirements, scenario_index, sample):
    """Alternate prior reported weakest and rotating users. Pair by observed AP overlap."""
    frame = np.asarray(obs)[:, -1]
    n = len(frame)
    target = int(np.argmin(frame[:, 0] * 100 - requirements)) if sample % 2 == 0 else (10 * scenario_index + sample // 2) % n
    ids = frame[:, 11:16].astype(int)
    overlap = ((ids[:, None, :, None] == ids[None, :, None, :]) &
               (ids[:, None, :, None] > 0)).any(axis=-1).sum(axis=-1)
    np.fill_diagonal(overlap, 0)
    first = target if overlap[target].max() else int(np.argmax(overlap.max(axis=1)))
    if not overlap[first].max():
        raise ValueError('No pair shares a reported candidate AP')
    second = int(np.argmax(overlap[first]))
    return target, np.array([first, second]), overlap[first, second]


def weakest_margin(base_rates, candidate_rates, requirements):
    """Recover candidate minimum slack using centered baseline slack and rate perturbations."""
    slack = np.asarray(base_rates) - requirements
    baseline_min = slack.min(axis=-1, keepdims=True)
    changes = np.asarray(candidate_rates) - base_rates
    return np.squeeze(baseline_min, axis=-1) + (slack - baseline_min + changes).min(axis=-1)


def radio_label(estimate, actual, schedule, radio):
    beams = paper_beams(estimate, schedule, radio.power, radio.noise)
    sinr = downlink_links(actual, beams, radio.noise, 'power')[2]
    air = radio.bandwidth * np.log2(1 + sinr) / 1e6
    rates, offered, _, _ = feasible_rates(air, schedule.serving, radio.capacity / 1e6, radio.params.paper_xi)
    if np.any(rates @ schedule.serving > radio.capacity / (1e6 * radio.params.paper_xi) + 1e-8):
        raise AssertionError('Post-settlement capacity violation')
    return air, rates, offered


def ap_weakest_ratio(air, serving, requirements, capacity, xi=1):
    """Exact post-projection weakest-user ratio from per-AP offered load and membership."""
    air = np.asarray(air)
    serving = np.asarray(serving, dtype=bool)
    requirements = np.asarray(requirements)
    if np.any(requirements <= 0) or np.any(~serving.any(axis=-1)):
        raise ValueError('Each UE requires positive QoS and a serving AP')
    offered = (air[..., :, None] * serving).sum(axis=-2)
    ap_factor = np.minimum(1., np.divide(np.asarray(capacity)/xi, offered,
                                         out=np.ones_like(offered,dtype=float), where=offered>0))
    ratios = air / requirements
    # Inactive APs have +infinity as the minimum of an empty set.
    per_ap_min = np.where(serving, ratios[..., :, None], np.inf).min(axis=-2)
    return (per_ap_min * ap_factor).min(axis=-1)
