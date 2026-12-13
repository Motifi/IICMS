"""Learn conditional net changes of delivered Mbps. Only used for warm starts."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.motion_data import ACTIONS, SPEEDS
from scripts.peer_control import write, digest
import numpy as np
import torch
from torch import nn


def features(x):
    # Compress the causal histories for the offline teacher, preserving current
    # interferer exposure, state of the other primaries and their reliability.
    current = x[..., -1, :, :]
    first = current[..., :3, :]
    selected = first[..., [1,2,3,4,5,6,7,8,9,10,11,12,13,14,16,19,29,30,31,32,33]]
    moving = current[..., 0, [23,26,27,28]]
    past = x[..., :, :3, :]
    avg = past[..., [11,13,14,19,23]].sum(-3) / past[..., -1:].sum(-3).clamp_min(1)
    interaction = first[..., [2,3,5,7,8,30,31,32]] * (1-first[..., 27:28])
    return torch.cat((selected.flatten(-2), moving, avg.flatten(-2), interaction.flatten(-2)), -1)


def fit(x, target, n, seed):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(x.shape[1], 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(),
                          nn.Linear(32, target.shape[1]))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.02)
    for _ in range(24):
        for ix in torch.randperm(n).split(160):
            loss = nn.functional.smooth_l1_loss(model(x[ix]), target[ix]/10, beta=.5)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return model.eval()


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def teach(a):
    torch.set_num_threads(1)
    cfg = read(a.data/'config.json')
    source = a.data/'bank.npz'
    if (cfg['protocol'] != 'motion-credit-v1' or cfg['actions'] != list(ACTIONS) or
        digest(source) != read(a.data/'completed.json')['sha256'] or
        any(not 27600000 <= t[0] < 27601000 for t in cfg['tasks'])):
        raise ValueError('Unrecognized training data')
    with np.load(source) as f:
        x = torch.from_numpy(f['x'])
        old = torch.from_numpy(f['action'])
        u = torch.from_numpy(f['user'])
        y = torch.from_numpy(f['outcome'][..., 0]).float()
        speeds = f['speed']
        layouts = f['layout']
    n = int(np.sum(layouts < cfg['tasks'][-a.holdout][0]))
    if not 0 < n < len(layouts) or set(layouts[:n]).intersection(layouts[n:]):
        raise ValueError('Not a layout holdout')
    subset = torch.arange(len(x)), u
    z = features(x)
    inputs = z[subset]
    mu = inputs[:n].mean(0)
    std = inputs[:n].std(0).clamp_min(.02)
    z = ((z-mu)/std).clamp(-4,4)
    # Baseline-relative targets include all 29 nonfocal users.
    target = y[:, :-1] - y[:, -1:]
    models = [fit(z[subset], target, n, seed+119) for seed in range(5)]
    with torch.no_grad():
        pred = torch.stack([m(z)*10 for m in models])
        gains = pred.mean(0) - a.uncertainty*pred.std(0)
        value, best = gains.max(-1)
        chosen = torch.tensor(ACTIONS)[best]
        labels = torch.where(value > a.margin, chosen, old)
        delta = target.gather(1, best[subset][:,None])[:,0]
        switched = old[subset] != labels[subset]
        metrics = {}
        for v in np.unique(speeds):
            ix = torch.from_numpy((speeds == v) & (np.arange(len(x)) >= n))
            revised = ix & switched
            metrics[int(v)] = dict(cases=int(ix.sum()), changed=int(revised.sum()),
                actual_mbps=float((delta*switched)[ix].mean()), predicted_mbps=float((value[subset]*switched)[ix].mean()),
                shares=(torch.bincount(labels[ix].flatten(), minlength=9)/labels[ix].numel()).tolist())
    a.root.mkdir(parents=True, exist_ok=False)
    write(a.root/'config.json', dict(protocol='motion-labels-v1', source=digest(source), count=n,
           holdout=a.holdout, margin=a.margin, uncertainty=a.uncertainty, data=str(a.data.resolve())))
    write(a.root/'source_sha256.json', {str(k.relative_to(ROOT).as_posix()):digest(k) for k in
          (Path(__file__), ROOT/'scripts/motion_data.py')})
    torch.save(dict(mean=mu, std=std, estimators=[m.state_dict() for m in models]), a.root/'estimator.pt')
    np.savez(a.root/'labels.npz', labels=labels.numpy(), predictions=pred.numpy(), revised=switched.numpy())
    write(a.root/'audit.json', metrics)
    write(a.root/'completed.json', dict(sha256=digest(a.root/'labels.npz')))
    for v, m in metrics.items():
        print(v, m['cases'], m['changed'], round(m['actual_mbps'],3), round(m['predicted_mbps'],3),
              'JT%', round(100*sum(m['shares'][:4]),1))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--holdout', type=int, default=40)
    p.add_argument('--margin', type=float, default=1.)
    p.add_argument('--uncertainty', type=float, default=0.)
    teach(p.parse_args())
