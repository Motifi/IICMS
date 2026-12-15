"""Fit the shared delivered-rate response to paired factual and alternative actions."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from torch import nn

from scripts.peer_control import digest, sources, write
from scripts.wcl_data import CONTEXT, RADIO_FILES, PLAN, SPEEDS
from scripts.wcl_value import State, Utility


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def read_bank(root, train, check):
    meta = read(root/'completed.json')
    for f, h in meta['hashes'].items():
        if digest(root/f) != h:
            raise ValueError(f'Changed bank metadata {f}')
    cfg = read(root/'config.json')
    records = [json.loads(s) for s in (root/'records.jsonl').read_text().splitlines()]
    entries = {r['layout']:r for r in records}
    tasks = cfg['layouts']
    if (cfg['protocol'] != 'wcl-paired-bank-v2' or cfg['period'] != 10 or cfg['context'] != list(CONTEXT)
            or len(records) != len(entries) or set(entries) != {i for i,v in tasks}
            or len(records) != len(tasks) or len(tasks) != train + check
            or train % 8 or check % 8 or min(train, check) <= 0
            or not all(31500000 <= i < 31503000 and v == SPEEDS[j%8] for j,(i,v) in enumerate(tasks))):
        raise ValueError('Incompatible training bank or split')
    samples = []
    for layout, speed in tasks:
        path = root/f'{layout}.npz'
        row = entries[layout]
        if (row['speed'] != speed or row['steps'] != cfg['length']*10 or row['sha256'] != digest(path)
                or not (np.asarray(row['peaks']) <= [.200001, 4, 1.000001, 1.000001, .001]).all()):
            raise ValueError('Corrupted training sample')
        with np.load(path, allow_pickle=False) as f:
            sample = dict(f)
        if any(len(x) != cfg['length'] or not np.isfinite(x).all() for x in sample.values()):
            raise ValueError('Invalid training arrays')
        samples.append(sample)
    arrays = {k:np.concatenate([s[k] for s in samples]) for k in samples[0]}
    return arrays, train * cfg['length'], cfg


def featurize(arrays, taps):
    """Keep twins adjacent in memory. Hold out entire layouts, never windows."""
    X = None
    for i in range(0, len(arrays['action']), 256):
        at = slice(i, i+256)
        state = State({k:arrays[k][at] for k in CONTEXT}, taps)
        x = np.stack([state.features(arrays[k][at]) for k in ('action', 'alt')], axis=1)
        if X is None:
            X = np.empty((len(arrays['action']), *x.shape[1:]), dtype='f')
        X[at] = x
    y = np.stack([arrays[k] for k in ('outcome','other')], axis=1)
    if not np.isfinite(X).all():
        raise ValueError('Non-finite response features')
    return X,y


class Response(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(dim, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, x):
        return 96. * torch.sigmoid(self.layers(x)[..., 0])


def diagnostic(pred, target):
    diff = pred[:, 1] - pred[:, 0]
    truth = target[:, 1] - target[:, 0]
    a, b = diff.sum(1), truth.sum(1)
    chosen = a > 0
    return dict(user_rmse=(pred-target).square().mean().sqrt().item(),
                delta_rmse=(a-b).square().mean().sqrt().item(),
                delta_mae=(a-b).abs().mean().item(), delta_correlation=torch.corrcoef(torch.stack([a,b]))[0,1].item(),
                adopted=chosen.float().mean().item(), realized_improvement=(chosen*b).mean().item(),
                predicted_improvement=(chosen*a).mean().item(), best_pair=b.clamp_min(0.).mean().item())


def fit(a, seed, root, x, y, moment, split, arrays, taps):
    started = time.perf_counter()
    torch.manual_seed(seed)
    model = Response(x.shape[-1]).to(a.device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=.1*a.lr)
    history = []
    folder = root/str(seed)
    folder.mkdir()
    for i in range(a.epochs):
        running = torch.zeros((),device=a.device)
        model.train()
        for j in torch.randperm(split, device=a.device).split(a.batch):
            error = model(x[j]) - y[j]
            change = error[:, 1]-error[:, 0]
            loss = (error.square().mean() + a.pair * change.sum(1).square().mean()
                    + a.user * change.square().mean()) / 400.
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            running += loss.detach()*len(j)
        schedule.step()
        with torch.no_grad():
            model.eval()
            val = torch.cat([model(z) for z in x[split:].split(512)])
            metrics = diagnostic(val, y[split:])
            history.append(dict(epoch=i+1, loss=running.item()/split, **metrics))
        if (i+1) % 5 == 0 or i == 0 or i+1 == a.epochs:
            print(seed, i+1, {k:round(v,4) for k,v in history[-1].items()}, flush=True)
            write(folder/'history.json', history)
    weights = {}
    for i, layer in enumerate(model.layers[::2]):
        weights[f'w{i}'] = layer.weight.detach().cpu().numpy().T.copy()
        weights[f'b{i}'] = layer.bias.detach().cpu().numpy()
    path = folder/'final.npz'
    np.savez_compressed(path, mean=moment[0], std=moment[1], **weights)
    saved = Utility(path, digest(path))
    example = slice(split, split+30)
    state = State({k:arrays[k][example] for k in CONTEXT}, taps)
    decoded = saved(state, arrays['action'][example])
    ref = val[:len(decoded), 0].cpu().numpy()
    np.testing.assert_allclose(decoded, ref, atol=1e-4, rtol=1e-5)
    write(folder/'completed.json', dict(seed=seed, epochs=a.epochs, seconds=time.perf_counter()-started,
          sha256=digest(path), selection='fixed final', parameters=sum(x.numel() for x in model.parameters()),
          metrics=history[-1], cpu_max_abs=float(np.max(np.abs(decoded-ref)))))


def run(a):
    torch.set_num_threads(1)
    if a.epochs <= 0 or a.batch <= 0 or min(a.user, a.pair) < 0 or len(set(a.seeds)) != len(a.seeds):
        raise ValueError('Invalid fit settings')
    a.root.mkdir(parents=True, exist_ok=False)
    def code():
        return sources(*RADIO_FILES, PLAN, Path(__file__), ROOT/'scripts/wcl_data.py', ROOT/'scripts/wcl_value.py')
    before = code()
    write(a.root/'source_sha256.json', before)
    arrays, split, cfg = read_bank(a.bank,a.train,a.check)
    run_config = dict(protocol='wcl-response-v2', bank=digest(a.bank/'completed.json'), radio=cfg['radio'],
                      train=cfg['layouts'][:a.train], diagnostic=cfg['layouts'][a.train:], selection='fixed final',
                      args={k:str(x) if isinstance(x, Path) else x for k,x in vars(a).items()},
                      numpy=np.__version__, torch=str(torch.__version__))
    write(a.root/'config.json', run_config)
    taps = cfg['radio']['taps']
    X,Y = featurize(arrays,taps)
    print('design',X.shape, 'train pairs',split, 'diagnostic pairs',len(Y)-split,flush=True)
    x = torch.as_tensor(X,device=a.device)
    y = torch.as_tensor(Y,device=a.device)
    std,mean = torch.std_mean(x[:split],dim=(0,1,2),unbiased=False)
    std = std.clamp_min(.03)
    x = ((x-mean)/std).clamp(-6.,6.)
    moment = mean.cpu().numpy(), std.cpu().numpy()
    for seed in a.seeds:
        fit(a,seed,a.root,x,y,moment,split,arrays,taps)
    if code() != before or digest(a.bank/'completed.json') != run_config['bank']:
        raise ValueError('Inputs changed during training')
    write(a.root/'completed.json', dict(seeds=a.seeds, train_pairs=split,
          hashes={k:digest(a.root/k) for k in ['config.json','source_sha256.json',
                                               *[f'{s}/completed.json' for s in a.seeds]]}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--bank', type=Path, required=True)
    p.add_argument('--train', type=int, default=1024)
    p.add_argument('--check', type=int, default=128)
    p.add_argument('--seeds', type=int, nargs='+', default=[827,137,431])
    p.add_argument('--device', choices=['cpu','cuda'], default='cuda')
    p.add_argument('--lr', type=float, default=.002)
    p.add_argument('--epochs', type=int, default=40)
    p.add_argument('--batch', type=int, default=256)
    p.add_argument('--pair', type=float, default=.25)
    p.add_argument('--user', type=float, default=2.)
    run(p.parse_args())
