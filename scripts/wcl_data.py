"""Build a paired, action-randomized training bank on the priced downlink."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.peer_control import CONF, digest, sources, write
from scripts.wcl_window import Radio, StudyWindow, affinity, rule
from scripts.wcl_predict import ReportSpeed
import numpy as np


SPEEDS = [0, 3, 5, 10, 15, 20, 25, 30]
RADIO_FILES = [ROOT/'scripts'/f'wcl_{s}.py' for s in ('window', 'predict', 'beams')]
PLAN = ROOT/'configs/wcl_stages.json'
CONTEXT = ('gain', 'capacity', 'pending', 'previous', 'rate', 'streams', 'speed', 'elapsed')


def context(c, estimator):
    """Arrived slow channel and telemetry immediately before choosing an action."""
    r = c._radio_report
    p = c.physical_parameters
    noise = 1.380649e-23 * 290 * c.bandwidth_hz * 10**(p.noise_figure_db/10)
    snr = r.gain * (c.power_w / noise)
    cap = c.backhaul_caps * 1e-6
    zeros = np.zeros(len(cap))
    m = r.metrics
    first = np.eye(len(cap))[snr.argmax(1)]
    return dict(gain=snr, capacity=cap, pending=m.get('fronthaul_queue_delay_ms', zeros),
                previous=m.get('serving_fraction', first), rate=m.get('rate', zeros) * 1e-6,
                streams=m.get('ap_streams', zeros), speed=estimator(r) or 0.,
                elapsed=r.measured_at)


def behavior(c, rng, last, t):
    """Generate diverse actions, including concurrent changes and stable periods."""
    mode = rng.integers(10)
    order = c._candidate_ap_order()
    beta = np.take_along_axis(c.decision_link_gain, order, axis=1)
    if mode in (0, 1):
        act = rule(c, 'greedy')
    elif mode == 2:
        act = rule(c, 'rssi-dc')
    elif mode == 3:
        act = np.full(30, rng.choice([4, 5, 7, 8]))
    elif mode == 4:
        act = rule(c, 'idle')
    else:
        gain = beta[:, 1] / beta[:, 0]
        occupied = np.bincount(order[:, 0], minlength=30)[order[:, 1]]
        budget = 10**rng.uniform(-1.7, -.05)
        jt = gain > budget * (1. + .9*occupied)
        act = np.where(jt, rng.choice(4, 30, p=[.81,.135,.04,.015]),
                       rng.choice([4,5,6,7,8], 30, p=[.25,.16,.09,.15,.35]))
    mask = rng.random(30) < rng.choice([.02,.1,.25,.5])
    act[mask] = rng.choice(9, mask.sum(), p=[.26,.08,.035,.025,.16,.10,.05,.09,.2])
    if last is not None and t % 4 != 0:
        keep = rng.random(30) < rng.choice([.4, .8, .95])
        act[keep] = last[keep]
    return act


def intervention(c, a, rng):
    """Randomize either a focal user or two users competing for the same site."""
    b = a.copy()
    focal = rng.integers(30)
    users = [focal]
    if rng.random() < .35:
        order = c._candidate_ap_order()
        coupled = np.flatnonzero(np.isin(order[:, :2], order[focal, :2]).any(1))
        coupled = coupled[coupled != focal]
        if len(coupled):
            users.append(rng.choice(coupled))
    for u in users:
        p = np.array([.33,.10,.035,.015,.16,.07,.045,.075,.17])
        p[a[u]] = 0.
        b[u] = rng.choice(9, p=p/p.sum())
    return b


def simulate(task):
    layout, speed, steps, spec, root, expected_mask = task
    mask = affinity()
    if expected_mask is not None and mask != expected_mask:
        raise RuntimeError(f'Worker affinity {mask} differs from {expected_mask}')
    sim = StudyWindow('main', layout, steps, speed, spec)
    rng = np.random.default_rng([layout, 31374])
    records, last, estimator = [], None, ReportSpeed()
    try:
        for t in range(steps//10):
            obs = context(sim.c, estimator)
            a = behavior(sim.c, rng, last, t)
            b = intervention(sim.c, a, rng)
            twin = sim.fork()
            try:
                rb, _ = twin.step(b)
                ra, _ = sim.step(a)
                if sim.scenario() != twin.scenario():
                    raise RuntimeError('Unpaired mobility or randomness')
                records.append(dict(**obs, action=a, alt=b, outcome=ra, other=rb))
                last = a
            finally:
                twin.close()
        data = {k:np.array([r[k] for r in records], dtype='i1' if k in ('action','alt') else 'f')
                for k in records[0]}
        path = root/f'{layout}.npz'
        np.savez_compressed(path, **data)
        return dict(layout=layout, speed=speed, sha256=digest(path), affinity=mask,
                    steps=steps, scenario=sim.scenario(), peaks=sim.peaks.tolist())
    finally:
        sim.close()


def run(a):
    if (not 31500000 <= a.start < a.start+a.layouts <= 31503000 or
            a.layouts % len(SPEEDS) or not 1 <= a.length <= 100):
        raise ValueError('Unregistered bank or incomplete speed balance')
    spec = Radio(a.taps)
    panels = [(a.start+i, SPEEDS[i % len(SPEEDS)]) for i in range(a.layouts)]
    root = a.root
    source = lambda: sources(*RADIO_FILES, Path(__file__), PLAN)
    before = source()
    root.mkdir(parents=True, exist_ok=False)
    write(root/'source_sha256.json', before)
    write(root/'config.json', dict(protocol='wcl-paired-bank-v2', radio=asdict(spec),
                                   main=CONF['panels']['main'], common=dict(CONF['common'], ue_speed='per layout'),
                                   layouts=panels, length=a.length, period=10, context=CONTEXT, seed_rule='layout,31374'))
    start = time.perf_counter()
    finished = []
    with (root/'records.jsonl').open('w', encoding='utf8') as log, ProcessPoolExecutor(max_workers=a.jobs) as pool:
        todo = [pool.submit(simulate, (layout, v, a.length*10, spec, root, a.affinity))
                for layout, v in panels]
        for i, future in enumerate(as_completed(todo), 1):
            row = future.result()
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            finished.append(row)
            if i % 32 == 0:
                print(i, '/', a.layouts, round(time.perf_counter()-start, 1), 'seconds', flush=True)
    if before != source():
        raise RuntimeError('Training bank source drift')
    write(root/'completed.json', dict(layouts=len(finished), decisions=a.layouts*a.length, seconds=time.perf_counter()-start,
                                     hashes={p:digest(root/p) for p in ('records.jsonl','config.json','source_sha256.json')}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--start', type=int, default=31500000)
    p.add_argument('--layouts', type=int, default=1024)
    p.add_argument('--length', type=int, default=24)
    p.add_argument('--taps', type=int, default=64)
    p.add_argument('--jobs', type=int, default=10)
    p.add_argument('--affinity', type=int)
    run(p.parse_args())
