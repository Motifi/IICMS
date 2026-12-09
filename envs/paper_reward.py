"""Per-decision feasibility and individual rewards for IICMS Eqs. (15), (21)-(23)."""

from typing import NamedTuple

import numpy as np


class PaperConstraints(NamedTuple):
    ap_load_mbps: np.ndarray
    ap_overloaded: np.ndarray
    ue_meets_qos: np.ndarray


def _vector(value, shape, name, minimum=0.0):
    data = np.asarray(value, dtype=float)
    if data.ndim == 0:
        data = np.full(shape, float(data))
    if data.shape != shape or not np.isfinite(data).all() or np.any(data < minimum):
        raise ValueError(f'{name} must be finite, at least {minimum}, and scalar or shaped {shape}')
    return data


def paper_constraints(rates_mbps, serving, capacities_mbps, required_mbps, xi=1.0,
                      *, attempted_rates_mbps=None):
    """Evaluate UE QoS and the per-AP payload constraint in the same Mbps units.

    Rows of serving are UEs and columns are APs. An optional attempted rate
    vector affects only AP loads and the overload test.
    """
    membership = np.asarray(serving)
    if membership.ndim != 2 or min(membership.shape) < 1 or not np.isin(membership, [0, 1]).all():
        raise ValueError('serving must be a nonempty binary UE-by-AP matrix')
    n_ues, n_aps = membership.shape
    rate = _vector(rates_mbps, (n_ues,), 'rates_mbps')
    requirement = _vector(required_mbps, (n_ues,), 'required_mbps')
    capacities = _vector(capacities_mbps, (n_aps,), 'capacities_mbps')
    overhead = _vector(xi, (n_aps,), 'xi', minimum=1.0)
    attempted = rate if attempted_rates_mbps is None else _vector(attempted_rates_mbps, (n_ues,), 'attempted_rates_mbps')
    load = membership.T @ attempted
    return PaperConstraints(load, load > capacities / overhead, rate >= requirement)


def paper_reward(rates_mbps, serving, capacities_mbps, required_mbps, xi=1.0,
                 phi1=0.5, phi2=1.0, *, attempted_rates_mbps=None):
    """Return one Eq. (21) reward per UE; phi2 is in Mbps-equivalent reward units."""
    if not all(np.isscalar(p) and np.isfinite(p) and p >= 0.0 for p in (phi1, phi2)):
        raise ValueError('reward weights must be finite nonnegative scalars')
    state = paper_constraints(rates_mbps, serving, capacities_mbps, required_mbps, xi,
                              attempted_rates_mbps=attempted_rates_mbps)
    rates = _vector(rates_mbps, state.ue_meets_qos.shape, 'rates_mbps')
    penalty_count = np.asarray(serving, dtype=float) @ state.ap_overloaded
    return state.ue_meets_qos * (rates.sum() - phi1 * rates) - phi2 * penalty_count
