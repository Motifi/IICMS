"""Stationary reused-pilot identities and separate development NMSE checks.

The analytical grid is independent of all trained networks. The optional
measurements are the fixed post-window diagnostics from wcl_diagnostics.
The script never loads any validation or confirmation trajectory.
"""
import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.peer_control import digest, write
from scripts.wcl_policy import read
from scripts.wcl_predict import isotropic
from scripts.wcl_stats import csv_table


def stationary(speeds, powers, noise_fraction, length=64, carrier_ghz=1.9,
               block=.0025, delay=.0010715):
    """Use the exact, unbinned stationary mixture and one covariance per AP.

    Tolerances below check two formulas for a difference in per-user
    per-antenna MSE divided by that user's channel power.
    """
    v,p = np.array(speeds,dtype=float),np.array(powers,dtype=float)
    if (v.ndim!=1 or p.shape!=v.shape or not v.size or not np.isfinite(v).all()
            or not np.isfinite(p).all() or v.min()<0 or p.min()<=0 or length<1
            or not 0<noise_fraction<1 or min(carrier_ghz,block,delay)<=0):
        raise ValueError('Expected positive powers, noisy pilots and valid speeds')
    alpha = (1.-noise_fraction)*p/p.sum()
    t = np.arange(length)
    lags = np.abs(t[:,None]-t)
    def spectrum(s):
        return (isotropic(s,carrier_ghz,block*t)[lags],
                isotropic(s,carrier_ghz,block*t+delay))
    components,targets = (np.stack(x) for x in zip(*(spectrum(s) for s in v)))
    white = noise_fraction*np.eye(length)
    c = np.einsum('i,ijk->jk',alpha,components)+white
    r = targets.T
    w = np.linalg.solve(c,r)
    solo = (1.-noise_fraction)*components+white
    b = np.linalg.solve(solo,targets[...,None])[...,0].T
    common_s,common_r = spectrum(float(np.median(v)))
    common = np.linalg.solve((1.-noise_fraction)*common_s+white,common_r)
    def risk(u):
        return 1.+alpha*((u*(c@u)).sum(0)-2.*(u*r).sum(0))
    optimum = risk(w)
    excess = alpha*((b-w)*(c@(b-w))).sum(0)
    residual = np.einsum('ijk,ki->ji',c-solo,b)
    identity = alpha*(residual*np.linalg.solve(c,residual)).sum(0)
    if (not np.allclose(excess,risk(b)-optimum,rtol=1.e-9,atol=1.e-10)
            or not np.allclose(identity,excess,rtol=1.e-9,atol=1.e-10)
            or np.any(excess< -1.e-10) or np.any(optimum< -1.e-10)):
        raise ArithmeticError('Stationary excess risk identities failed')
    # These are the singular values after prewhitening. Unit column
    # normalization removes received-power scaling from this diagnostic.
    g = np.linalg.solve(np.linalg.cholesky(c),r)
    g /= np.linalg.norm(g,axis=0,keepdims=True)
    singular = np.linalg.svd(g,compute_uv=False)
    rank = int((singular>singular.max()*1.e-10).sum())
    conditioning = float(singular[-1]/singular[0]) if length>=len(v) else 0.
    return dict(rank=rank,separation=conditioning,mixture=optimum,individual=risk(b),
                common=risk(common[:,None]),excess=excess,residual_check=identity)


def analytic_grid():
    rows = []
    for center in (12,24):
        for spread in (0.,.01,.025,.05,.10,.15,.20,.25):
            speeds = center*np.array([1.-spread,1.,1.+spread])
            for f in (.001,.03,.10,.50):
                for name,p in [('equal',[1.,1.,1.]),('near_far',[.8,.15,.05])]:
                    for n in (1,3,16,64):
                        stats = stationary(speeds,p,f,n)
                        for i,v in enumerate(speeds):
                            rows.append(dict(center=center,spread=spread,noise_fraction=f,
                                received_powers=name,taps=n,user=i,speed=float(v),
                                **{k:float(x[i]) if isinstance(x,np.ndarray) else x
                                   for k,x in stats.items()}))
    return rows


def recordings(folder):
    """Verify stored pilot prefix scores, with no fit, selection or resimulation."""
    done = read(folder/'completed.json')
    if set(done['hashes'])!={'config.json','source_sha256.json','pilot.csv','twins.csv'}:
        raise ValueError('Unexpected diagnostics')
    for key,h in done['hashes'].items():
        if digest(folder/key)!=h:
            raise ValueError('Changed diagnostic manifest')
    cfg = read(folder/'config.json')
    if (cfg['protocol']!='wcl-mechanism-development-v2' or cfg['pilot_steps']!=200 or
            cfg['omit_first_steps']!=20):
        raise ValueError('Unexpected recording protocol')
    with (folder/'pilot.csv').open(encoding='utf8',newline='') as f:
        flat = list(csv.DictReader(f))
    by_key = {(int(r['layout']),r['profile'],int(r['speed']),r['method']):r for r in flat}
    methods = ['single','common','individual-exact','adaptive']
    layouts = range(31510100,31510112)
    regimes = [('base',i) for i in (3,10,15,20,30)]+[('mixed96',i) for i in (12,24)]
    if len(flat)!=len(by_key) or len(flat)!=len(regimes)*len(methods)*len(layouts):
        raise ValueError('Repeated or missing records')
    panels = {}
    for profile,speed in regimes:
        values = []
        for i in layouts:
            a = [by_key[i,profile,speed,name] for name in methods]
            path = folder/f'pilot-{i}-{speed}-{profile}.npz'
            if (len({(r['first'],r['scenario'],r['sha256']) for r in a})!=1
                    or digest(path)!=a[0]['sha256']):
                raise ValueError('Inconsistent pilot recording')
            with np.load(path,allow_pickle=False) as raw:
                x = np.stack([raw[name] for name in methods])
            if x.shape!=(4,200,3) or not np.isfinite(x).all() or x.min()<0:
                raise ValueError('Invalid pilot errors')
            scores = x[:,20:].mean(1)
            stored = np.array([[float(r[f'top{k}']) for k in (1,2,3)] for r in a])
            if not np.allclose(scores,stored,atol=1.e-11,rtol=1.e-11):
                raise ValueError('Stored pilot scores differ from raw windows')
            values.append(scores)
        panels[profile,speed] = np.stack(values)
    return methods,panels


def paired_nmse(methods,panels,draws=50000,seed=261215):
    """Method minus adaptive. Positive values favor the adaptive processor."""
    m = len(next(iter(panels.values())))
    count = np.random.default_rng(seed).multinomial(m,np.full(m,1/m),draws)
    rows = []
    for (profile,speed),x in panels.items():
        if x.shape!=(m,len(methods),3):
            raise ValueError('Incomplete layout pairing')
        j = methods.index('adaptive')
        for k,name in enumerate(methods):
            for rank in range(3):
                value = x[:,k,rank]
                gap = value-x[:,j,rank]
                lo,hi = np.quantile((count@gap)/m,[.025,.975])
                rows.append(dict(profile=profile,speed=speed,rank=rank+1,processor=name,
                                 layouts=m,mean=float(value.mean()),adaptive=float(x[:,j,rank].mean()),
                                 gap=float(gap.mean()),gap_lo=float(lo),gap_hi=float(hi),
                                 wins=int((gap>0).sum()),ties=int((gap==0).sum())))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--measurements',type=Path)
    args = ap.parse_args()
    tables = {'stationary.csv':analytic_grid()}
    evidence = None
    if args.measurements:
        tables['pilot_deltas.csv'] = paired_nmse(*recordings(args.measurements))
        evidence = digest(args.measurements/'completed.json')
    out = args.output
    out.mkdir(parents=True,exist_ok=False)
    for filename,rows in tables.items():
        csv_table(out/filename,rows)
    write(out/'completed.json',dict(role='analytical and development diagnostics',
        source=digest(Path(__file__)),predictor=digest(ROOT/'scripts/wcl_predict.py'),
        measurements=evidence,draws=50000,seed=261215,unit='layout',
        hashes={name:digest(out/name) for name in tables}))


if __name__=='__main__':
    main()
