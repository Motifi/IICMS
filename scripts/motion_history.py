"""Query fixed actors on the same held-out greedy reports with and without prior frames."""
import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.motion_eval import TRAIN, DEV, check, plan, cf, write, digest, sources
from scripts.motion_model import load

import torch
import numpy as np


@torch.inference_mode()
def compare(model, data, treatment):
    full = model(data)
    altered = data.clone()
    if treatment == 'no_past':
        altered[:, :-1] = 0
    elif treatment == 'reverse':
        altered[:, :-1] = data[:, :-1].flip(1)
    elif treatment == 'no_explicit':
        altered[..., 26:30] = 0
    else:
        raise ValueError(treatment)
    other = model(altered)
    return torch.stack([(full.argmax(1)!=other.argmax(1)).float(),
                       (full.argmax(1)<4).float()-(other.argmax(1)<4).float(),
                       .5*(full.softmax(1)-other.softmax(1)).abs().sum(1)], 1).numpy()


def run(args):
    torch.set_num_threads(1)
    cfg = plan(argparse.Namespace(methods=['st','mlp'], seeds=list(TRAIN), layouts=list(DEV),
               compare_old=False, speeds=[3,15,30], steps=500, models=args.models))
    hashed = digest(args.bank/'bank.npz')
    check(hashed == cf.read(args.bank/'completed.json')['sha256'], 'Bad bank')
    with np.load(args.bank/'bank.npz') as data:
        selected = (data['layout'] >= 27600200) & (data['layout'] <= 27600239)
        # Only the last 17 of 20 decisions have potentially full history.
        selected &= np.arange(len(selected)) % 20 >= 3
        check(selected.sum()==680 and len(np.unique(data['layout'][selected]))==40, 'Wrong split')
        x = torch.from_numpy(data['x'][selected])
        speed = data['speed'][selected]
    rows = []
    for spec in cfg['actors'].values():
        model = load(spec)
        for treatment in ('no_past','reverse','no_explicit'):
            pairs = np.concatenate([compare(model,z,treatment) for z in x.flatten(0,1).split(512)])
            summary = pairs.reshape(len(speed),30,3).mean(1)
            for v in np.unique(speed):
                flip, jt, tv = summary[speed==v].mean(0)
                rows.append(dict(method=spec['kind'], seed=spec['seed'], speed=v,
                    treatment=treatment, action_changed=flip, jt_full_minus_altered=jt, total_variation=tv))
    args.root.mkdir(parents=True, exist_ok=False)
    write(args.root/'config.json',dict(protocol='motion-same-observation-v1', bank=hashed, actors=cfg['actors'],
          layouts=[27600200,27600239], steps=[3,19], execution='deterministic'))
    write(args.root/'source_sha256.json',sources(True)|{'scripts/motion_history.py':digest(Path(__file__))})
    with (args.root/'changes.csv').open('w',newline='',encoding='utf8') as f:
        out = csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('models','bank','root'):
        p.add_argument('--'+name,required=True,type=Path)
    run(p.parse_args())
