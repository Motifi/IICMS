"""Independent mixed-speed CPU benchmark. Never used for registered evaluation.

Build the optional C kernels locally. Compare the original and accelerated
pilot processors on the same development trajectories, with alternating
order balanced across speeds and layouts. Preserve every measured call.
"""
import argparse
from pathlib import Path
import sys
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.peer_control import digest,write
from scripts.wcl_eval import build,code
from scripts.wcl_heterogeneous import configure
from scripts.wcl_inertia import controller
from scripts.wcl_latency import profile,timing
from scripts.wcl_native import PilotKernels,StructuredForecast,SOURCES
from scripts.wcl_policy import radio,read
from scripts.wcl_sensitivity import request
from scripts.wcl_stats import csv_table
from scripts.wcl_window import StudyWindow,affinity


def replay(arm,i,v,steps,kernels):
    w = StudyWindow('main',i,steps,v,radio(arm['radio']))
    actor = controller(arm)
    forecast,beams,prices,actions,rates,loads,decisions = [[] for _ in range(7)]
    try:
        configure(w,i,v,'mixed96',arm['predictor'])
        if kernels is not None:
            w.radio.forecast = StructuredForecast(w.radio,w.c.carrier_ghz,w.spec.taps,w.spec.floor,
                                                   kernels=kernels)
        profile(w.radio.forecast,'observe',forecast)
        profile(w.radio.beam_policy,'compute',beams)
        profile(w.radio.beam_policy,'announce',prices)
        for _ in range(steps//10):
            start = perf_counter_ns()
            action = request(actor,w.c,arm)
            decisions.append((perf_counter_ns()-start)*1.e-6)
            r,b = w.step(action)
            actions.append(action.copy())
            rates.append(r)
            loads.append(b)
        info = dict(layout=i,speed=v,scenario=w.scenario(),first=w.first.hexdigest(),
                    extra_bits=w.side_bits,peaks=w.peaks.tolist(),satisfied=int(w.qos),
                    copies=float(w.copies),air=float(w.air),affinity=affinity(),
                    accelerated_blocks=getattr(w.radio.forecast,'accelerated_blocks',0))
    finally:
        w.close()
    if (len(forecast)!=steps or len(beams)!=4*steps or len(prices)!=steps//10 or
            (kernels is not None and info['accelerated_blocks']<=0)):
        raise ValueError('Incomplete pilot replay')
    times = dict(forecast=np.array(forecast),beams=np.array(beams),price=np.array(prices),
                 controller=np.array(decisions))
    combined = times['forecast']+times['beams'].reshape(-1,4).sum(1)
    times['four_blocks'] = combined
    times['window'] = combined.reshape(-1,10).sum(1)+times['price']+times['controller']
    return info,dict(actions=np.array(actions),ue=np.array(rates),loads=np.array(loads)),times


def compare(reference,candidate):
    r,x = reference
    s,y = candidate
    for k in ('scenario','first','affinity','layout','speed'):
        if r[k]!=s[k]:
            raise ValueError(f'Misaligned {k}')
    if any(x[k].shape!=y[k].shape for k in ('actions','ue','loads')):
        raise ValueError('Unaligned traces')
    return dict(layout=r['layout'],speed=r['speed'],accelerated_blocks=s['accelerated_blocks'],
        ue_actions=x['actions'].size,changed=int((x['actions']!=y['actions']).sum()),
        max_ue_error=float(abs(x['ue']-y['ue']).max()),
        max_load_error=float(abs(x['loads']-y['loads']).max()),
        reference_mbps=float(x['ue'].sum(1).mean()),structured_mbps=float(y['ue'].sum(1).mean()),
        difference_mbps=float((y['ue']-x['ue']).sum(1).mean()),
        satisfied_delta=s['satisfied']-r['satisfied'],side_bits_delta=s['extra_bits']-r['extra_bits'])


def run(out,steps,mask):
    if mask is not None and mask!=affinity():
        raise ValueError('Unexpected host affinity')
    extra = [Path(__file__),*(ROOT/f'scripts/wcl_{k}.py' for k in ('native','latency','stats')),*SOURCES]
    before = code(extra)
    recipe = read(ROOT/'configs/wcl_demo.json')[:1]
    if recipe[0]['name']!='graph' or recipe[0]['predictor']!='calibrated':
        raise ValueError('Expected the calibrated direct graph controller')
    cfg = build('development',recipe,[87501,87509,87519],[12,24],[827],steps,profile='mixed96')
    out.mkdir(parents=True,exist_ok=False)
    native = PilotKernels(out/'build')
    cfg.update(compiler=native.compiler,library_sha256=digest(native.path),affinity=affinity(),
               unit='ms per host call including startup',role='development CPU only')
    write(out/'config.json',cfg)
    write(out/'source_sha256.json',before)
    methods = ['reference','structured']
    aggregate = {n:{} for n in methods}
    pairs = []
    for j,i in enumerate(cfg['layouts']):
        for k,v in enumerate(cfg['speeds']):
            first = (j+k)%2
            results = {}
            for idx in (first,1-first):
                tag = methods[idx]
                info,traces,times = replay(cfg['arms'][0],i,v,steps,(None,native)[idx])
                results[tag] = info,traces
                np.savez_compressed(out/f'{tag}-{i}-{v}.npz',**traces,**times)
                write(out/f'{tag}-{i}-{v}.json',info)
                for name,x in times.items():
                    aggregate[tag].setdefault(name,[]).append(x)
            pairs.append(dict(structured_first=first,**compare(results['reference'],results['structured'])))
    if before!=code(extra):
        raise ValueError('Source changed')
    rows = []
    for tag,parts in aggregate.items():
        for k,values in parts.items():
            rows.append(dict(backend=tag,component=k,**timing(np.concatenate(values))))
    csv_table(out/'checks.csv',pairs)
    csv_table(out/'timings.csv',rows)
    ok = all(r['changed']==0 and abs(r['difference_mbps'])<1.e-4 and
             r['max_ue_error']<1.e-3 and r['max_load_error']<1.e-3 and
             r['satisfied_delta']==0 and r['side_bits_delta']==0 for r in pairs)
    write(out/'completed.json',dict(agreement=ok,
        hashes={p.name:digest(p) for p in sorted(out.iterdir()) if p.is_file()}))
    print('Agreement under development tolerances',ok)
    for r in rows:
        if r['component'] in ('forecast','four_blocks','window'):
            print(r['backend'],r['component'],'median / p95 (ms)',round(r['p50_ms'],3),round(r['p95_ms'],3))
    if not ok:
        raise RuntimeError('Check the paired numerical differences in checks.csv')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--steps',type=int,choices=[100,200,500],default=500)
    p.add_argument('--affinity',type=int)
    args = p.parse_args()
    run(args.output,args.steps,args.affinity)
