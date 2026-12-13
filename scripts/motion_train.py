"""Matched imitation + on-policy MAPPO, with fixed final and post-imitation checkpoints."""
import argparse
from contextlib import contextmanager
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.motion_data import CONF, STEPS, SPEEDS, Memory, Window
from scripts.peer_control import original_obs, write, sources, digest
from scripts.peer_train import sample, update
import numpy as np


def worker(pipe, length):
    try:
        while True:
            pair = pipe.recv()
            if pair is None:
                break
            seed, speed = pair
            CONF['common']['ue_speed'] = float(speed)
            sim = Window('main', seed, length*STEPS)
            memory = Memory()
            try:
                for _ in range(length):
                    pipe.send((original_obs(sim.c), memory(sim.c)))
                    action = pipe.recv()
                    if action is None:
                        return
                    rate, reward, _ = sim.advance(action, STEPS)
                    pipe.send((rate, reward))
            finally:
                sim.close()
    except (EOFError, BrokenPipeError):
        return
    except Exception:
        pipe.send(traceback.format_exc())
    finally:
        pipe.close()


@contextmanager
def workers(count, length):
    ctx = mp.get_context('spawn')
    pipes, children = [], []
    try:
        for _ in range(count):
            front, back = ctx.Pipe()
            proc = ctx.Process(target=worker, args=(back, length), daemon=True)
            proc.start()
            back.close()
            pipes.append(front)
            children.append(proc)
        yield pipes
    finally:
        for pipe in pipes:
            try:
                pipe.send(None)
            except (BrokenPipeError, OSError):
                pass
            pipe.close()
        for proc in children:
            proc.join(5)
            if proc.is_alive():
                proc.terminate()
                proc.join()


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def bank(a):
    import torch
    meta = read(a.labels/'config.json')
    folder = Path(meta['data'])
    if (meta['protocol'] != 'motion-labels-v1' or digest(folder/'bank.npz') != meta['source'] or
            digest(a.labels/'labels.npz') != read(a.labels/'completed.json')['sha256']):
        raise ValueError('Bad demonstration identity')
    with np.load(folder/'bank.npz') as data, np.load(a.labels/'labels.npz') as labels:
        n = meta['count']
        x = data['x'][:n]
        y = labels['labels'][:n] if a.teacher == 'net' else data['action'][:n]
        if a.teacher == 'legacy':
            from scripts.peer_credit import improved_labels
            from scripts.peer_control import OUT
            y = improved_labels(OUT/'credit-v2', dict(period=10,panel='main'), x[:, :, -1, :, :26], y, 1.)
        speed = data['speed'][:n]
    if x.shape != (n,30,4,5,36) or y.shape != (n,30):
        raise ValueError('Demonstrations not aligned')
    return (torch.as_tensor(x, device=a.device), torch.as_tensor(y, device=a.device),
            dict(labels=digest(a.labels/'labels.npz'), source=meta['source'], n=n,
                 speeds=np.unique(speed).tolist(), counts=np.bincount(y.ravel(), minlength=9).tolist()))


def warmup(actor, x, y, seed, a):
    import torch
    family = torch.tensor([0]*4+[1]*4+[2], device=a.device)
    weight = torch.bincount(family[y].flatten(), minlength=3).clamp_min(1).float().pow(-a.balance)[family]
    optimizer = torch.optim.Adam(actor.parameters(), lr=a.warm_lr)
    rng = torch.Generator().manual_seed(seed+23)
    history = []
    for epoch in range(a.epochs):
        totals = torch.zeros(2, device=a.device)
        for ix in torch.randperm(len(x), generator=rng).split(64):
            logits = actor(x[ix])
            loss = torch.nn.functional.cross_entropy(logits.flatten(0,1), y[ix].flatten(), weight=weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            totals[0] += loss.detach()*len(ix)
            totals[1] += (logits.argmax(-1)==y[ix]).float().mean()*len(ix)
        history.append((totals/len(x)).tolist())
    return history


def fit_one(a, pipes, seed, kind, scene, x, y):
    import torch
    from scripts.motion_model import Actor
    from scripts.peer_models import make_critic
    folder = a.root / str(seed) / kind
    folder.mkdir()
    start = time.perf_counter()
    torch.manual_seed(seed)
    actor = Actor(kind).to(a.device)
    curve = warmup(actor, x, y, seed, a)
    torch.manual_seed(seed+1)
    critic = make_critic().to(a.device)
    opt = torch.optim.Adam(actor.parameters(), lr=a.lr, eps=1e-5)
    vopt = torch.optim.Adam(critic.parameters(), lr=.001, eps=1e-5)

    def save(stage, i):
        torch.save(dict(actor=actor.state_dict(), critic=critic.state_dict(), kind=kind,
                   seed=seed, stage=stage, period=STEPS, panel='main', reward='team', update=i),
                   folder / (stage+'.pt'))

    write(folder/'warmup.json', dict(curve=curve, parameters=sum(p.numel() for p in actor.parameters())))
    save('init', 0)
    print(seed, kind, 'warm', curve[-1], round(time.perf_counter()-start, 1), flush=True)
    stats = []
    for i, tasks in enumerate(scene):
        batch = sample(actor, critic, kind, pipes, tasks, a)
        stats.append(update(actor, critic, opt, vopt, batch, a, kind))
        write(folder/'history.json', stats)
        print(seed, kind, i+1, round(stats[-1]['train_sum_mbps'], 2),
              round(stats[-1]['kl'], 6), round(time.perf_counter()-start, 1), flush=True)
    save('final', len(stats))
    write(folder/'completed.json', dict(windows=a.updates*a.workers*a.length,
          hashes={k:digest(folder/(k+'.pt')) for k in ('init','final')}))


def code():
    return sources(Path(__file__), *(ROOT/'scripts'/f'{k}.py' for k in
        ['motion_data','motion_credit','motion_model','peer_models','peer_light','peer_train',
         'peer_tokens','peer_features','peer_credit','peer_interventions']))


def main():
    import torch
    from scripts.motion_model import KINDS
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--labels', type=Path, required=True)
    p.add_argument('--kinds', nargs='+', choices=KINDS, default=['st','mlp'])
    p.add_argument('--seeds', type=int, nargs='+', default=[827,137,431])
    p.add_argument('--updates', type=int, default=12)
    p.add_argument('--length', type=int, default=20)
    p.add_argument('--device', choices=['cpu','cuda'], default='cuda')
    p.add_argument('--epochs', type=int, default=16)
    p.add_argument('--balance', type=float, default=.5)
    p.add_argument('--warm-lr', type=float, default=.001)
    p.add_argument('--lr', type=float, default=.0001)
    p.add_argument('--teacher', choices=['net','greedy','legacy'], default='net')
    p.add_argument('--ppo-speeds', type=int, nargs='+', default=list(SPEEDS))
    p.set_defaults(workers=8, batches=4, ppo_epochs=3, entropy=.005, gamma=.95, gae_lambda=.95, reward='team')
    a = p.parse_args()
    if min(a.length, a.epochs, a.updates) < 1 or a.updates*8 > 10000 or len(a.ppo_speeds) not in (1,8):
        p.error('Specify positive budgets and 1 or 8 speeds')
    before = code()
    x, y, info = bank(a)
    print(info, flush=True)
    a.root.mkdir(exist_ok=False, parents=True)
    with workers(a.workers, a.length) as pipes:
        for seed in a.seeds:
            dest = a.root/str(seed)
            dest.mkdir()
            rng = np.random.default_rng(seed)
            layouts = rng.choice(np.arange(27610000,27620000), size=(a.updates,a.workers), replace=False)
            scene = [list(zip(group.tolist(), rng.permutation(a.ppo_speeds*(8//len(a.ppo_speeds))).tolist()))
                     for group in layouts]
            args = {k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
            write(dest/'config.json', dict(protocol='motion-mappo-v1', args=args, scene=scene,
                  data=info, seed=seed, selection='fixed final', period=STEPS, critic_lr=.001))
            write(dest/'source_sha256.json', before)
            for kind in a.kinds:
                fit_one(a, pipes, seed, kind, scene, x, y)
                if code() != before:
                    raise ValueError('Training implementation changed')


if __name__ == '__main__':
    main()
