"""Optional AP-to-AP CSI exchange over the existing two finite CPU links."""
from __future__ import annotations

import numpy as np


def quantize_iq(values):
    """One symmetric 16-bit scale per AP and pilot epoch, carried in the 16-byte header."""
    peak = np.maximum(np.abs(values.real), np.abs(values.imag)).max(axis=(-3, -1), keepdims=True)
    scale = np.where(peak > 0, peak / 32767., 1.)
    real = np.clip(np.rint(values.real / scale), -32767, 32767)
    imag = np.clip(np.rint(values.imag / scale), -32767, 32767)
    return ((real + 1j * imag) * scale).astype(np.complex64)


def exchange(schedule, kind, pilot_time, radio):
    """Upload once per AP, then serialize a bundle of distinct senders per receiver.

    The CPU releases each bundle when all its sources have arrived. We require
    both directions for the two APs to use the same snapshot. This also deduplicates
    overlapping JT cliques and CB stars. No waiting for unrelated clusters.
    """
    jt = schedule.requires_exchange[:, None] & schedule.serving
    edges = jt.T @ jt
    np.fill_diagonal(edges, False)
    if kind != 'local':
        stars = schedule.serving.T @ schedule.protect
        edges |= stars | stars.T
    participating = edges.any(axis=1)
    if not participating.any():
        return None
    rows = radio.pilot_assignment.shape[1] if kind == 'pilot' else len(jt)
    nbits = 8 * (16 + 4 * rows * radio.antennas)
    last = pilot_time + radio.max_age - radio.latency
    uploaded = radio.uplink.send(participating * nbits, pilot_time, last, 'csi')
    routes = edges & np.isfinite(uploaded)[:, None]
    start = np.where(routes, uploaded[:, None], pilot_time).max(axis=0) + radio.latency + radio.processing
    finish = radio.downlink.send(routes.sum(axis=0) * nbits, start, last, 'csi')
    valid = routes & routes.T
    ready = np.where(valid, np.maximum(finish[:, None], finish[None, :]) + radio.latency, np.inf)
    # A JT group needs all of its members, including every successful upload.
    complete = (jt & np.isfinite(uploaded)).sum(1) == jt.sum(1)
    available = np.where(jt, finish + radio.latency, 0.).max(1)
    available[~(jt.any(1) & complete)] = np.inf
    return jt, available, ready


def protection_weights(radio, schedule, serving, mask, tx, count, local):
    """Two-site MRT proxy for useful leakage suppression, computed from exchanged CSI.

    Estimate the primary's signal and interference to its other active users.
    At the protecting site, weight leakage by the cost of steering away from
    the victim. A maximum of peer_max_protections per AP is applied to local
    SLNR directions. The same eligible set is used for the local-only control.
    """
    u, p = np.nonzero(mask)
    if not len(u):
        return mask, 0, 0, 0.
    main = schedule.serving.argmax(1)[u]
    valid = np.zeros(len(u), dtype=bool)
    age = np.zeros(len(u))
    score = np.zeros(len(u))
    local_only = radio.parameters.peer_csi == 'local'
    reports = radio.joint_csi
    norm = radio.noise / radio.power
    # Compare the interference potential at the victim with the primary
    # link strength and the cost of nulling a local stream aligned with it.
    for j in ([-1] if local_only else range(count - 1, -1, -1)):
        if local_only:
            idx = np.arange(len(u))
            h = local
        else:
            r = reports[j]
            lag = tx - r.sample_time
            if lag > radio.max_age or valid.all():
                break
            idx = np.flatnonzero(~valid & (r.edges[main, p] <= tx))
            if not len(idx):
                continue
            age[idx] = lag
            h = radio._predict(r.estimate, r.error, r.beta, lag)[0] if radio.aging else r.estimate
        valid[idx] = True
        users, aps = u[idx], p[idx]
        victim = h[users, aps]
        gain = np.sum(np.abs(victim)**2, axis=1)
        # Unit MRT leakage from all non-JT streams at the protecting site.
        sources = serving & (schedule.mode != 0)[:, None]
        flows = sources[:, aps].T
        channels = h[:, aps, :].transpose(1, 0, 2)
        coupling = np.abs(np.einsum('ika,ia->ik', channels.conj(), victim))**2
        projection = coupling / np.maximum(np.sum(np.abs(channels)**2, axis=2), 1e-30)
        leak = (flows * projection).sum(1) / flows.sum(1).clip(min=1)
        if local_only:
            # No remote main-link information at an autonomous AP.
            score[idx] = leak / (gain + norm)
        else:
            prim = main[idx]
            desired = np.sum(np.abs(h[users, prim])**2, axis=1) / serving[:, prim].sum(0).clip(min=1)
            cost = np.clip(leak / (gain + norm), 0, 1)
            score[idx] = (leak / (leak + desired + norm)) * (1 - cost)
    weights = np.zeros_like(mask, dtype=float)
    if valid.any():
        # A soft leakage price in [0,1] also changes the beam for one request.
        weights[u[valid], p[valid]] = score[valid]
        limit = radio.parameters.peer_max_protections
        if np.any((weights > 0).sum(0) > limit):
            order = np.argsort(-weights, axis=0, kind='stable')
            np.put_along_axis(weights, order[limit:], 0., axis=0)
    return weights, len(u), int(valid.sum()), float(age.sum())
