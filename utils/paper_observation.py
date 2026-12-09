"""Equation (19), using km and 100 Mbps as fixed numerical units."""
import numpy as np

MAX_AP = 5
FEATURES = 1 + 2 * MAX_AP
FRAME = FEATURES + MAX_AP


def paper_frame(candidate_ids, distances_m, ap_served_rate_bps, ue_rate_bps):
    ids = np.asarray(candidate_ids)
    distances = np.asarray(distances_m)
    ap_rates = np.asarray(ap_served_rate_bps)
    ue_rates = np.asarray(ue_rate_bps)
    if ids.shape != (len(ue_rates), MAX_AP) or distances.shape != (len(ue_rates), len(ap_rates)):
        raise ValueError('Paper observation requires five ranked candidate slots per UE')
    if not np.issubdtype(ids.dtype, np.integer) or np.any(ids < -1) or np.any(ids >= len(ap_rates)):
        raise ValueError('Invalid candidate AP identity')
    valid = ids >= 0
    safe_ids = ids.clip(min=0)
    distance = np.where(valid, np.take_along_axis(distances, safe_ids, axis=1), 0)
    rates = np.where(valid, ap_rates[safe_ids], 0)
    return np.column_stack((ue_rates / 1e8, distance / 1000, rates / 1e8, ids+1)).astype(np.float32)
