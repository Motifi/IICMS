"""Causal AP histories and single-UE paired training interventions for peer CSI."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.peer_control import CONF, Window, baseline, digest, sources, write
from scripts.peer_features import tokens
from scripts.peer_interventions import alternative
import numpy as np

SPEEDS = (0, 3, 5, 10, 15, 20, 25, 30)
ACTIONS = (8, 4, 0, 1, 5)
STEPS = 10
HISTORY = 4
EXTRA = ('displacement_speed', 'predicted_power_correlation', 'reported_csi_age',
         'reliable_pilot', 'victim_max', 'other_primary_power', 'rival_gap',
         'primary_peak', 'slow_gain_change', 'available')
WIDTH = 26 + len(EXTRA)


def align(order, old_order, values):
    """Look up old tokens by AP identity within one UE. Zero marks an absent AP."""
    match = order[:, :, None] == old_order[:, None, :]
    return np.einsum('ijk,ikf->ijf', match, values)


class Memory:
    def __init__(self):
        self.frames = []
        self.last = None

    def __call__(self, c):
        r = c._radio_report
        order = c._candidate_ap_order()
        x = tokens(c)
        v = np.zeros((len(x), 1))
        gain = r.gain
        change = np.zeros_like(x[:, :, 0])
        if self.last is not None:
            t, xy, old = self.last
            dt = r.measured_at - t
            if dt < 0:
                raise ValueError('Out of order observations')
            if dt > 0:
                v = np.linalg.norm(r.xy - xy, axis=1, keepdims=True) / dt
                change = np.take_along_axis(np.log10(gain / old), order, 1)
        self.last = (r.measured_at, r.xy.copy(), gain.copy())
        p = c.physical_parameters
        age = (p.radio_block_ms - p.pilot_symbols * p.pilot_symbol_us / 1000.) * .0005
        # Isotropic angular quadrature for |J0(2 pi f_D tau)|^2, no access to fading state.
        angles = np.cos(2*np.pi*np.arange(32)/32)
        rho = np.cos(2*np.pi*v*c.carrier_ghz*1e9/299792458*age*angles).mean(1, keepdims=True)**2
        reported = r.metrics.get('csi_age_ms', np.zeros(len(x)))[:, None]
        own = np.arange(len(x))[:, None]
        other = np.arange(len(x))[:, None, None] != own[None, :, :]
        noise = 1.380649e-23 * 290 * c.bandwidth_hz * 10**(p.noise_figure_db/10) / c.power_w
        share = gain/(gain.sum(1, keepdims=True) + noise)
        victims = share[:, order] * other
        # Candidate AP's strongest other primary user and dependence on that AP.
        primary = order[:, :1] == np.arange(gain.shape[1])
        peak = (gain*primary)[:, order] * other
        g = gain[own, order]
        rival = np.max(gain[:, order]*other, axis=0)
        extra = (v/30., rho, reported/3., rho*x[:, :, 3], victims.max(0),
                 (victims * primary[:, order]).sum(0)/4.,
                 np.log10((g+noise)/(rival+noise))/4.,
                 np.log10(1+peak.max(0)/noise)/4., change, np.ones_like(g))
        frame = np.concatenate((x, np.stack(np.broadcast_arrays(*extra), axis=-1)), axis=2).astype('f')
        if not self.frames:
            self.frames = [(order.copy(), np.zeros_like(frame)) for _ in range(HISTORY-1)]
        self.frames = self.frames[-(HISTORY-1):] + [(order.copy(), frame)]
        out = np.stack([align(order, ids, vals) for ids, vals in self.frames], axis=1)
        if not np.isfinite(out).all():
            raise ValueError('Non-finite history')
        return out


def simulate(task):
    seed, speed, count = task
    CONF['common']['ue_speed'] = float(speed)
    world = Window('main', seed, STEPS*count)
    history = Memory()
    users = np.random.default_rng([seed, 127]).permutation(30)[:count]
    result = []
    try:
        for u in users:
            x = history(world.c)
            a = baseline(world.c, 'greedy')
            branches = {}
            for k in ACTIONS:
                if k != a[u]:
                    b = a.copy()
                    b[u] = k
                    y, _, path = alternative(world, b, STEPS)
                    branches[k] = (y, path)
            rate, _, _ = world.advance(a, STEPS)
            path = world.scenario()
            branches[int(a[u])] = (rate, path)
            if any(h != path for _, h in branches.values()):
                raise ValueError('Mismatched training interventions')
            outcomes = np.array([[branches[k][0].sum(), branches[k][0][u]] for k in (*ACTIONS, a[u])])
            result.append((x, a, u, outcomes, seed, speed))
    finally:
        world.close()
    return tuple(map(np.stack, zip(*result)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--jobs', type=int, default=14)
    p.add_argument('--layouts', type=int, default=192)
    p.add_argument('--count', type=int, default=20)
    p.add_argument('--speeds', type=int, nargs='+', default=list(SPEEDS))
    p.add_argument('--offset', type=int, default=0)
    a = p.parse_args()
    if not (0 <= a.offset < a.offset+a.layouts <= 1000 and 1 <= a.count <= 30
            and a.speeds and set(a.speeds) <= set(SPEEDS) and a.layouts % len(a.speeds) == 0):
        p.error('Expected balanced training block')
    tasks = [(27600000+a.offset+i, a.speeds[i % len(a.speeds)], a.count) for i in range(a.layouts)]
    a.root.mkdir(parents=True, exist_ok=False)
    code = [Path(__file__), ROOT/'scripts/peer_features.py', ROOT/'scripts/peer_interventions.py']
    before = sources(*code)
    write(a.root/'config.json', dict(protocol='motion-credit-v1', tasks=tasks, actions=ACTIONS,
          last='greedy', columns=['system', 'focal'], history=HISTORY, extra=EXTRA,
          period=STEPS, panel='main', common=dict(CONF['common'], ue_speed='per task')))
    write(a.root/'source_sha256.json', before)
    start = time.perf_counter()
    data = []
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        for row in pool.map(simulate, tasks):
            data.append(row)
            if len(data) % 16 == 0:
                print(len(data), round(time.perf_counter()-start, 2), flush=True)
    if sources(*code) != before:
        raise ValueError('Training source changed')
    dest = a.root/'bank.npz'
    np.savez(dest, **dict(zip(('x','action','user','outcome','layout','speed'), map(np.concatenate, zip(*data)))))
    write(a.root/'completed.json', dict(sha256=digest(dest), seconds=time.perf_counter()-start))


if __name__ == '__main__':
    main()
