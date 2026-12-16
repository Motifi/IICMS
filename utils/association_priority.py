"""Bidirectionally restricted AP selection (Liu et al., Eqs. 11–15)."""
import numpy as np

from utils.association import _gain


def restricted(gain, capacity, theta=.95, level=None, service=None):
    """Primary assignments are locked. Secondary links compete by absolute gain.

    Use equal user classes unless both vectors are supplied. Break priority ties
    by the best available link quality before starting the primary pass.
    """
    g = _gain(gain)
    users, sites = g.shape
    if (not isinstance(capacity, (int, np.integer)) or capacity < 1
            or capacity * sites < users or not 0 < theta <= 1):
        raise ValueError('Invalid threshold or insufficient capacity')
    if level is None and service is None:
        priority = np.ones(users)
    else:
        level, service = np.asarray(level), np.asarray(service)
        if any(v.shape != (users,) or not np.isin(v, (1, 2, 3)).all() for v in (level, service)):
            raise ValueError('Expected a level and service class in 1..3 per user')
        priority = 3 * level + service
    order = np.lexsort((-g.max(axis=1), -priority.astype(float)))
    ranking = np.argsort(-g, axis=1, kind='stable')
    x = np.zeros_like(g, dtype=bool)
    load = np.zeros(sites, dtype=int)
    for k in order:
        a = next(a for a in ranking[k] if load[a] < capacity)
        x[k, a] = True
        load[a] += 1
    locked = x.copy()
    for k in order:
        covered = g[k, x[k]].sum()
        target = theta * g[k].sum()
        for a in ranking[k]:
            if covered >= target:
                break
            if locked[k, a]:
                continue
            if load[a] == capacity:
                movable = np.flatnonzero(x[:, a] & ~locked[:, a])
                if not movable.size:
                    continue
                weakest = movable[g[movable, a].argmin()]
                if g[k, a] <= g[weakest, a]:
                    continue
                x[weakest, a] = False
            else:
                load[a] += 1
            x[k, a] = True
            covered += g[k, a]
    return x
