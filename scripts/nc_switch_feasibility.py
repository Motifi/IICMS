"""Offline all-action infeasibility certificates for nested Top-L and power-additive JT."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from envs.env_iicms_mobile import IICMSMobileDiscreteActionEnv
from scripts.nc_switch_data import CONFIG, OUT
from scripts.nc_switch_sensitivity import CAPS, QOS, SEEDS, SPEEDS

DEST = OUT / 'certificates'


@dataclass(frozen=True)
class Certificate:
    reason: str
    widths: np.ndarray


def certify(order, gain, req, capacity, power, noise, bandwidth):
    """Every feasible serving prefix must contain the returned per-UE mandatory prefix.

    A nonempty reason rules out ALL joint actions. An empty reason is inconclusive.
    gain[k,m] is ||h_actual[k,m]||². Rates and capacities are in Mbps.
    """
    users, top_l = order.shape
    rank = np.arange(top_l)
    widths = np.ones(users, dtype=int)
    demand = noise * np.expm1(np.log(2) * req * 1e6 / bandwidth)
    while True:
        required = rank < widths[:, None]
        counts = np.bincount(order[required], minlength=len(capacity))
        floor = np.bincount(order[required], weights=np.broadcast_to(req[:, None], order.shape)[required],
                            minlength=len(capacity))
        if np.any(floor > capacity + 1e-8):
            return Certificate('mandatory_payload', widths)
        # Each optional AP must accommodate this UE in addition to its mandatory streams.
        streams = counts[order] + ~required
        received = gain[np.arange(users)[:, None], order] * power / streams
        enough_signal = received.cumsum(axis=1) >= demand[:, None] * (1 - 1e-10)
        enough_capacity = (floor[order] + (~required) * req[:, None]) <= capacity[order] + 1e-8
        eligible = enough_signal & np.logical_and.accumulate(enough_capacity, axis=1)
        eligible &= rank >= widths[:, None] - 1
        if not eligible.any(axis=1).all():
            return Certificate('no_admissible_prefix', widths)
        new_widths = eligible.argmax(axis=1) + 1
        if np.array_equal(new_widths, widths):
            return Certificate('', widths)
        widths = new_widths


def replay(task):
    seed, speed = task
    args = json.loads(CONFIG.read_text())['environment']
    args.update(seed=seed, ue_speed=speed)
    env = IICMSMobileDiscreteActionEnv()
    env.configure(argparse.Namespace(**args))
    env.reset()
    core = env.env
    radio = core._radio
    nc = core.action_names.index('NC')
    profile = np.eye(len(core.action_names))[np.full(core.agent_num, nc)]
    if {r for r in map(tuple, core.joint_action_cluster_ranks)} != {tuple(range(w)) for w in range(1, 6)}:
        raise ValueError('Certificate requires nested serving prefixes of width 1 through 5')
    native_pair = radio.channel_pair
    def record_pair(*a):
        est, realized = native_pair(*a)
        record_pair.gain = (abs(realized) ** 2).sum(axis=-1)
        return est, realized
    radio.channel_pair = record_pair
    q0, q1 = QOS['dev']
    c0, c1 = CAPS['dev']
    uq = (core._rate_req_mbps-q0)/(q1-q0)
    uc = (core.backhaul_caps/1e6-c0)/(c1-c0)
    rows = []
    try:
        for t in range(200):
            order = core._candidate_ap_order()
            env.step_compact(profile)
            physical = core._last_physical_metrics
            native_air = physical['rate_pre'] / 1e6
            serving = physical['served_by_ap']
            if not np.array_equal(serving.argmax(axis=1), order[:, 0]):
                raise ValueError('Candidate order changed across the decision')
            for c, (lo, hi) in CAPS.items():
                cap = (lo + (hi-lo)*uc) / radio.params.paper_xi
                factor = np.minimum(1, cap / np.maximum(native_air @ serving, 1e-15))
                nc_rates = native_air * factor[order[:, 0]]
                for q, (low, high) in QOS.items():
                    req = low + (high-low)*uq
                    result = certify(order, record_pair.gain, req, cap, radio.power, radio.noise, radio.bandwidth)
                    ok = bool((nc_rates >= req).all())
                    if ok and (result.reason or np.any(result.widths > 1)):
                        raise AssertionError('A feasible NC action contradicts the certificate')
                    rows.append(dict(scene=seed, speed=speed, step=t, capacity=c, qos=q, nc_ok=int(ok),
                                     reason=result.reason, mandatory_jt_users=int((result.widths>1).sum())))
    finally:
        env.close()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=4)
    opts = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    registration = dict(speeds=list(SPEEDS), scenarios=list(SEEDS), capacities_mbps=CAPS, qos_mbps=QOS,
                        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                        scope='Offline single-snapshot lower bound on impossibility, paired to sensitivity panel.')
    path = DEST/'registration.json'
    stamp = json.dumps(registration, indent=2)
    if path.exists() and path.read_text()!=stamp:
        raise ValueError('Certificate inputs changed')
    path.write_text(stamp)
    with ProcessPoolExecutor(max_workers=opts.workers) as pool:
        rows = [r for scene in pool.map(replay, [(s, v) for s in SEEDS for v in SPEEDS]) for r in scene]
    with (DEST/'slots.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    for v in SPEEDS:
        for c in CAPS:
            for q in QOS:
                panel = [r for r in rows if (r['speed'], r['capacity'], r['qos'])==(v, c, q)]
                proofs = [r for r in panel if r['reason']]
                summary.append(dict(speed=v, capacity=c, qos=q, slots=len(panel), scenes=len(SEEDS),
                                    nc_fails=sum(1-r['nc_ok'] for r in panel), certified_slots=len(proofs),
                                    certified_scenes=len({r['scene'] for r in proofs}),
                                    primary_or_forced_payload=sum(r['reason']=='mandatory_payload' for r in proofs),
                                    no_admissible_prefix=sum(r['reason']=='no_admissible_prefix' for r in proofs)))
    with (DEST/'summary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=summary[0])
        writer.writeheader()
        writer.writerows(summary)


if __name__ == '__main__':
    main()
