"""Causal association baselines. Rows index UEs, columns index physical APs.

Only large-scale *linear* gains are used. See ASSOCIATION.md for references,
the author-code conventions, and differences from the papers' radio models.
"""
import numpy as np


def _gain(gain):
    g = np.asarray(gain, dtype=np.float64)
    if (g.ndim != 2 or not g.size or not np.isfinite(g).all() or
            np.any(g < 0) or np.any(g.sum(axis=1) <= 0)):
        raise ValueError("Expected a nonnegative finite UE-by-AP matrix with positive row sums")
    return g


def _prefix(g, theta, ties=False):
    if not 0 < theta <= 1:
        raise ValueError("Expected a coverage threshold in (0,1]")
    order = np.argsort(-g, axis=1, kind="stable")
    ranked = np.take_along_axis(g, order, axis=1)
    stop = (ranked.cumsum(axis=1) < theta * g.sum(axis=1, keepdims=True)).sum(axis=1)
    stop = np.minimum(stop, (g > 0).sum(axis=1) - 1)
    if ties:
        return g >= ranked[np.arange(len(g)), stop, None]
    result = np.zeros_like(g, dtype=bool)
    np.put_along_axis(result, order, np.arange(g.shape[1]) <= stop[:, None], axis=1)
    return result


def strongest(gain, count):
    g = _gain(gain)
    if not isinstance(count, (int, np.integer)) or not 1 <= count <= g.shape[1]:
        raise ValueError("Invalid AP count")
    x = np.zeros_like(g, dtype=bool)
    np.put_along_axis(x, np.argsort(-g, axis=1, kind="stable")[:, :count], True, axis=1)
    return x


def capa(gain, capacity, theta=.97):
    """AlAlwani et al., Algorithm 1. Return the raw matrix, even if infeasible.

    Reassignment visits each dropped UE at most once per round. Links already
    held are ineligible. Ascending index breaks equal preferences.
    """
    g = _gain(gain)
    if not isinstance(capacity, (int, np.integer)) or capacity < 1:
        raise ValueError("Invalid AP capacity")
    share = g / g.sum(axis=1, keepdims=True)
    x = _prefix(g, theta)
    free = capacity - x.sum(axis=0)
    dropped = np.zeros(len(g), dtype=bool)
    for a in np.flatnonzero(free < 0):
        users = np.flatnonzero(x[:, a])
        lost = users[np.argsort(-share[users, a], kind="stable")[capacity:]]
        x[lost, a] = False
        dropped[lost] = True
        free[a] = 0
    while dropped.any() and free.any():
        coverage = (x * share).sum(axis=1)
        dropped &= coverage < theta
        pending = np.flatnonzero(dropped)
        changed = False
        for k in pending[np.argsort(coverage[pending], kind="stable")]:
            available = (free > 0) & ~x[k]
            if available.any():
                a = np.argmax(np.where(available, share[k], -1.))
                x[k, a] = True
                free[a] -= 1
                changed = True
        if not changed:
            break
    return x


def cover_unserved(x, gain, capacity):
    """Mobile-only fallback. Give an uncovered UE a spare or redundant link.

    Preserve AP budgets and the last association of every existing user.
    Count repairs separately from the raw CAPA result.
    """
    result = x.copy()
    for k in np.flatnonzero(~x.any(axis=1)):
        free = result.sum(axis=0) < capacity
        if not free.any():
            donors = result & (result.sum(axis=1) > 1)[:, None]
            if not donors.any():
                raise ValueError("Insufficient aggregate capacity to serve every UE")
            a = np.argmax(np.where(donors.any(axis=0), gain[k], -1.))
            share = gain[:, a] / gain.sum(axis=1)
            donor = np.argmin(np.where(donors[:, a], share, np.inf))
            result[donor, a] = False
        else:
            a = np.argmax(np.where(free, gain[k], -1.))
        result[k, a] = True
    return result


def geographical_groups(xy, count, seed):
    """Fixed deployment-level k-means++ grouping for HybridUA."""
    points = np.asarray(xy, dtype=float)
    if (points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all()
            or not 1 <= count <= len(np.unique(points, axis=0))):
        raise ValueError("Expected distinct AP locations for the requested groups")
    rng = np.random.default_rng(seed)
    centers = [points[rng.integers(len(points))]]
    distance = np.full(len(points), np.inf)
    while len(centers) < count:
        distance = np.minimum(distance, ((points - centers[-1]) ** 2).sum(axis=1))
        centers.append(points[rng.choice(len(points), p=distance / distance.sum())])
    previous = None
    for _ in range(300):
        d = ((points[:, None] - np.asarray(centers)) ** 2).sum(axis=2)
        labels = d.argmin(axis=1)
        for j in np.flatnonzero(np.bincount(labels, minlength=count) == 0):
            candidates = np.bincount(labels)[labels] > 1
            labels[np.argmax(np.where(candidates, d.min(axis=1), -1.))] = j
        if np.array_equal(labels, previous):
            return labels
        previous = labels
        centers = [points[labels == j].mean(axis=0) for j in range(count)]
    raise RuntimeError("AP grouping did not converge")


def hybrid_ua(gain, groups, z_threshold=.4, theta=.95):
    """Lai et al., HybridUA. Follow the strict absolute z test in author code."""
    g = _gain(gain)
    groups = np.asarray(groups)
    if groups.shape != (g.shape[1],) or groups.dtype.kind not in "iu":
        raise ValueError("Each AP needs a group")
    _, ids = np.unique(groups, return_inverse=True)
    totals = g @ np.eye(ids.max() + 1)[ids]
    spread = totals.std(axis=1, keepdims=True)
    delta = np.abs(totals - totals.mean(axis=1, keepdims=True))
    z = np.divide(delta, spread, out=np.zeros_like(delta), where=spread > 0)
    exceptional = z > z_threshold
    order = np.argsort(-totals, axis=1, kind="stable")
    users = np.arange(len(g))
    center = (exceptional.sum(axis=1) == 1) & exceptional[users, order[:, 0]]
    chosen = order[:, :1] == ids
    if order.shape[1] > 1:
        chosen |= ~center[:, None] & (order[:, 1:2] == ids)
    return _prefix(g * chosen, theta, ties=True)


def fairdiff(gain, candidate, last_gain, last, gain_db=1., decline_db=1.):
    """Xiao et al., Algorithm 2. Handover decision per UE for a given candidate."""
    now = _gain(gain)
    before = _gain(last_gain)
    if (now.shape != before.shape or any(x.shape != now.shape or x.dtype != bool or
            not x.any(axis=1).all() for x in (last, candidate))):
        raise ValueError("Expected aligned gains and nonempty binary serving sets")
    current = (now * last).sum(axis=1)
    previous = (before * last).sum(axis=1)
    proposed = (now * candidate).sum(axis=1)
    squares = current @ current
    fairness = current.sum() ** 2 / (len(current) * squares) if squares else 1.
    index = max(0, int(np.ceil((1 - fairness) * len(current))) - 1)
    alpha = np.sort(current)[index]
    better = proposed > current * 10 ** (gain_db / 10)
    declining = current < previous * 10 ** (-decline_db / 10)
    return np.where((better & ((current < alpha) | declining))[:, None], candidate, last)
