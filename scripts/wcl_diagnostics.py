"""Mechanism checks on development layouts only, never on confirmation.

Pilot error is measured after delivery of a whole decision window. A passive
recorder copies noisy pilot inputs for offline replay. No error or true channel
is supplied to the operating predictor or used to choose any action.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from envs.fronthaul import ControlLink
from scripts.peer_control import digest,write
from scripts.wcl_data import intervention
from scripts.wcl_eval import code
from scripts.wcl_heterogeneous import configure,GroupForecast,IndividualSpeeds
from scripts.wcl_stats import csv_table
from scripts.wcl_window import StudyWindow,Radio,REFERENCE,affinity,rule


class Recorder:
    def __init__(self,w):
        self.sim = w
        r = w.radio
        self.steps = []
        self.original = r.forecast.observe
        r.forecast.observe = self.record
        self.v = IndividualSpeeds()
        self.alternatives = {}
        self.links = {}
        for mode in ('individual-exact','adaptive'):
            self.alternatives[mode] = GroupForecast(r,w.c.carrier_ghz,64,mode=mode)
            self.links[mode] = SimpleNamespace(capacity=r.capacity,time=r.time,step_s=r.step_s,
                latency=r.latency,processing=r.processing,downlink=ControlLink(r.capacity))
        self.errors = {k:[] for k in ['single','common',*self.alternatives]}

    def record(self,t,y,beta,noise):
        result = self.original(t,y,beta,noise)
        self.steps.append((t,y.copy(),beta.copy(),noise,result[0].copy(),self.sim.c.mu.copy()))
        return result

    def replay(self,step):
        """Recover the channel before residual AP calibration at data midpoint."""
        t,y,beta,noise,common,end = step
        r = self.sim.radio
        delay = .5*r.data_s
        pilot = r.block_s*np.arange(r.blocks)+r.pilot_s
        relative = delay/(r.step_s-pilot)
        tx_gain = beta*(end[None]/np.maximum(beta,1e-30))**relative[:,None,None]
        truth = r.fading.sample((t+pilot)+delay)*np.sqrt(tx_gain[...,None]).astype('f')
        var = beta.reshape(r.blocks,3,10,len(end)).sum(1)+noise
        g = np.arange(len(end))%10
        local = y[:,g]*(beta/var[:,g])[...,None]
        rho = r.fading.correlation(np.full((len(end),1),delay))[:,0]
        # Strong one-measurement reference uses the simulated autocorrelation.
        predictions = dict(single=local*rho[None,:,None,None],common=common)
        for key,f in self.alternatives.items():
            predictions[key] = f.observe(t,y,beta,noise)[0]
        # All rankings use measured pilot-time gains, fixed across estimates.
        order = np.argsort(-beta,axis=-1)[:,:,:3]
        for key,h in predictions.items():
            nmse = np.mean(np.abs(h-truth)**2,axis=-1)/tx_gain
            self.errors[key].append(np.take_along_axis(nmse,order,axis=2).mean((0,1)))

    def measure(self,decisions):
        r = self.sim.radio
        for _ in range(decisions):
            report = self.sim.c._radio_report
            self.sim.step(np.full(30,8))
            # The operating common predictor has advanced. Replay alternatives
            # from the previous boundary using the exact same arrived report.
            v = self.v(report)
            if len(self.steps)!=10:
                raise RuntimeError('Incomplete pilot recorder')
            for key,f in self.alternatives.items():
                self.links[key].time = self.steps[0][0]
                f.announce(self.links[key],v)
            for step in self.steps:
                self.replay(step)
            self.steps.clear()
        if r.forecast.side_bits<=0:
            raise RuntimeError('No common-speed message received')
        return {k:np.array(x) for k,x in self.errors.items()}


def pilot(layout,speed,profile,root,steps):
    sim = StudyWindow('main',layout,steps,speed,Radio(64,REFERENCE))
    try:
        configure(sim,layout,speed,profile,'common')
        errors = Recorder(sim).measure(steps//10)
        path = root/f'pilot-{layout}-{speed}-{profile}.npz'
        np.savez_compressed(path,**errors)
        rows = []
        for name,x in errors.items():
            if not np.isfinite(x).all() or np.min(x)<0:
                raise ValueError('Invalid pilot error')
            # Exclude a fixed 0.2 s to fill the 0.16 s history.
            row = dict(layout=layout,speed=speed,profile=profile,method=name,
                       first=sim.first.hexdigest(),scenario=sim.scenario(),sha256=digest(path))
            row.update(dict(zip(['top1','top2','top3'],x[20:].mean(0).tolist())))
            rows.append(row)
        return rows
    finally:
        sim.close()


def twins(layout,speed,root,count):
    """Compare paired and independent future noises conditional on one past.

    Hold motion, scatterers, queues and past pilot history fixed. Independently
    redraw only future pilot noise and residual oscillator phase. For each draw
    both requests use identical random numbers. Var(A)+Var(B) estimates the
    variance of differencing independent draws without any index shuffling.
    """
    w = StudyWindow('main',layout,110,speed,Radio())
    try:
        for _ in range(10):
            w.step(rule(w.c,'greedy'))
        a = rule(w.c,'greedy')
        b = intervention(w.c,a,np.random.default_rng([layout,6721]))
        values = []
        for i in range(count):
            branches = []
            for action in (a,b):
                trial = w.fork()
                try:
                    trial.radio.rng = np.random.default_rng([layout,speed,i,872])
                    rates,_ = trial.step(action)
                    branches.append((rates,trial.scenario()))
                finally:
                    trial.close()
            if branches[0][1]!=branches[1][1]:
                raise ValueError('Exogenous randomness differs across twins')
            values.append([r for r,_ in branches])
        path = root/f'twins-{layout}-{speed}.npz'
        values = np.asarray(values)
        np.savez_compressed(path,actions=np.stack([a,b]),mbps=values)
        x,y = values.sum(2).T
        return [dict(layout=layout,speed=speed,changed=int((a!=b).sum()),count=count,
                     mean_delta=float((y-x).mean()),independent_var=float(x.var(ddof=1)+y.var(ddof=1)),
                     paired_var=float((y-x).var(ddof=1)),covariance=float(np.cov(x,y)[0,1]),sha256=digest(path))]
    finally:
        w.close()


def task(spec):
    family,layout,v,profile,root,steps,count,mask = spec
    if mask is not None and affinity()!=mask:
        raise ValueError('Wrong CPU allocation')
    if not 31510000<=layout<31511000:
        raise ValueError('Expected a development layout')
    if family=='pilot':
        return pilot(layout,v,profile,root,steps)
    if family=='twins':
        return twins(layout,v,root,count)
    raise ValueError('Unknown diagnostic')


def run(a):
    root = a.root
    if (a.count<2 or a.steps<30 or a.steps%10 or a.layouts<=0 or
            not 31510000<=a.start<a.start+a.layouts<=31511000):
        raise ValueError('Invalid development study')
    root.mkdir(parents=True,exist_ok=False)
    files = [Path(__file__),ROOT/'scripts/wcl_stats.py']
    before = code(files)
    write(root/'source_sha256.json',before)
    todo = []
    for seed in range(a.start,a.start+a.layouts):
        for kind,profile,speeds in [('pilot','base',[3,10,15,20,30]),('pilot','mixed96',[12,24]),
                                     ('twins','base',[3,15,30])]:
            todo.extend([(kind,seed,v,profile,root,a.steps,a.count,a.affinity) for v in speeds])
    write(root/'config.json',dict(protocol='wcl-mechanism-development-v2',tasks=[list(t[:4]) for t in todo],
          pilot_steps=a.steps,omit_first_steps=20,twin_replicates=a.count,root=str(root),affinity=a.affinity))
    results = dict(pilot=[],twins=[])
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=a.jobs) as pool:
        futures = {pool.submit(task,t):t[0] for t in todo}
        for i,f in enumerate(as_completed(futures),1):
            results[futures[f]].extend(f.result())
            write(root/'progress.json',dict(done=i,total=len(todo),seconds=time.perf_counter()-start))
    if before!=code(files):
        raise ValueError('Source changed')
    for k,v in results.items():
        rows = sorted(v,key=lambda x:(x['layout'],x['speed'],x.get('method','')))
        csv_table(root/f'{k}.csv',rows)
    write(root/'completed.json',dict(tasks=len(todo),hashes={x:digest(root/x) for x in
          ['config.json','source_sha256.json','pilot.csv','twins.csv']}))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--start',type=int,default=31510100)
    p.add_argument('--layouts',type=int,default=12)
    p.add_argument('--steps',type=int,default=200)
    p.add_argument('--count',type=int,default=16)
    p.add_argument('--affinity',type=int)
    p.add_argument('--jobs',type=int,default=1)
    run(p.parse_args())
