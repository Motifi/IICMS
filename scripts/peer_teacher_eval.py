"""Deploy the learned label correction directly as a centralized nonlinear comparator."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import peer_control as control
from scripts.peer_features import tokens
from scripts.peer_assess import reference_rows, compare, read
from scripts.peer_credit import load_estimator
import numpy as np
import torch


def corrected(c,predict,candidates,margin):
    """Replace the current greedy action only when the estimated gain exceeds the margin."""
    greedy = control.baseline(c,'greedy')
    gains = predict(torch.from_numpy(tokens(c)))
    if gains.shape!=(len(greedy),len(candidates)) or not torch.isfinite(gains).all():
        raise ValueError('Invalid intervention predictions')
    value, index = gains.max(1)
    return np.where(value.numpy()>margin,candidates[index].numpy(),greedy)


@torch.inference_mode()
def task(data):
    cfg,root,seed = data
    checkpoint = Path(cfg['model'])
    if control.digest(checkpoint)!=cfg['model_sha256']:
        raise ValueError('Estimator changed during evaluation')
    predict,candidates = load_estimator(checkpoint)
    if candidates.tolist()!=cfg['candidates']:
        raise ValueError('Unexpected candidate ordering')
    return control.evaluate(root,cfg['panel'],seed,'corrected-greedy',cfg['period'],cfg['steps'],
                    lambda c:corrected(c,predict,candidates,cfg['margin']))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--credit',required=True,type=Path)
    p.add_argument('--reference',required=True,type=Path)
    p.add_argument('--jobs',type=int,default=8)
    p.add_argument('--margin',type=float,default=1.)
    args = p.parse_args()
    meta = read(args.credit/'config.json')
    info = read(args.reference/'config.json')
    src = meta['source']
    seeds = control.PANELS[info['split']]
    if (meta['protocol']!='peer-credit-v1' or not set(src['seeds'])<=set(range(86000,86500)) or
            src['panel']!=info['panel'] or not np.isfinite(args.margin) or args.margin<0 or
            ['greedy',str(src['period'])] not in info['policies']):
        p.error('Need a matched training estimator and greedy comparator')
    refs = reference_rows(args.reference, info['panel'],info['split'],info['steps'])
    checkpoint = args.credit/'features.pt'
    config = {k:info[k] for k in ('protocol','seeds','split','panel','steps','execution')}
    config.update(model=str(checkpoint.resolve()), model_sha256=control.digest(checkpoint),
                  reference=str(args.reference.resolve()),margin=args.margin,period=src['period'],
                  candidates=src['candidates'])
    args.root.mkdir(parents=True,exist_ok=False)
    files = (Path(__file__),ROOT/'scripts/peer_features.py',ROOT/'scripts/peer_credit.py',
             ROOT/'scripts/peer_assess.py')
    hashes = control.sources(*files)
    control.write(args.root/'source_sha256.json',hashes)
    control.write(args.root/'config.json',config)
    with ProcessPoolExecutor(max_workers=args.jobs,initializer=torch.set_num_threads,initargs=(1,)) as pool:
        runs = list(pool.map(task,[(config,args.root,s) for s in seeds]))
    if hashes!=control.sources(*files):
        raise ValueError('Source changed during assessment')
    result = compare(runs,refs,seeds)
    control.write(args.root/'summary.json',result)


if __name__=='__main__':
    main()
