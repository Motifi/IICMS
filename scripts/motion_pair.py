"""Exploratory same-layout paired PPO. Two independent joint samples per scenario."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts import motion_train as tr
from scripts.peer_control import write, digest
import numpy as np


def paired(batch):
    """Each other realization is an action-independent baseline given the deployment."""
    if batch[5].shape[1] % 2:
        raise ValueError('Paired workers must be even')
    reward = batch[5]
    twin = reward.reshape(len(reward),-1,2,30).flip(2).reshape_as(reward)
    residual = reward-twin
    info = dict(team_std_mbps=reward.std().item()*600., paired_std_mbps=residual.std().item()*600.)
    # Multiply by 10, so one unit is 60 Mbps. Train the critic on paired returns.
    return [*batch[:5], residual*10, batch[6]], info


def schedule(scene):
    groups = []
    for i, group in enumerate(scene):
        # Use each speed once per two updates, randomized jointly across each pair of blocks.
        speeds = [s for _,s in scene[i-i%2]]
        choose = set(speeds[(i%2)*4:(i%2+1)*4])
        selected = [task for task in group if task[1] in choose]
        if len(selected)!=4:
            raise ValueError('Expected a balanced eight-speed run')
        groups.append([pair for pair in selected for _ in range(2)])
    return groups


def run(a):
    import torch
    from scripts.motion_model import Actor
    from scripts.peer_models import make_critic
    torch.set_num_threads(1)
    before = tr.code() | {'scripts/motion_pair.py':digest(Path(__file__))}
    a.root.mkdir(parents=True,exist_ok=False)
    with tr.workers(8,20) as pipes:
        for s in a.seeds:
            base = a.models/str(s)
            cfg = tr.read(base/'config.json')
            args = argparse.Namespace(**cfg['args'])
            if (cfg['seed']!=s or args.length!=20 or args.updates!=12 or args.workers!=8
                    or tr.read(base/'source_sha256.json') != tr.code()):
                raise ValueError('Expected fixed multi-speed run')
            scene = schedule(cfg['scene'])
            dest = a.root/str(s)
            dest.mkdir()
            cfg['args'].update(root=str(a.root),kinds=a.kinds,seeds=a.seeds,
                               baseline='other stochastic trajectory, same layout and speed',scale=60)
            cfg.update(scene=scene, paired_exploratory=True, source_init=str(base))
            write(dest/'config.json',cfg)
            write(dest/'source_sha256.json',before)
            for k in a.kinds:
                folder = dest/k
                folder.mkdir()
                path = base/k/'init.pt'
                expected = tr.read(base/k/'completed.json')['hashes']['init']
                if digest(path)!=expected:
                    raise ValueError('Changed initialization')
                init = torch.load(path,map_location='cpu',weights_only=True)
                actor = Actor(k).to(args.device)
                actor.load_state_dict(init['actor'])
                torch.manual_seed(s+1)
                critic = make_critic().to(args.device)
                critic.load_state_dict(init['critic'])
                opt = torch.optim.Adam(actor.parameters(),lr=args.lr,eps=1e-5)
                vopt = torch.optim.Adam(critic.parameters(),lr=.001,eps=1e-5)
                history = []
                for i, tasks in enumerate(scene):
                    raw = tr.sample(actor,critic,k,pipes,tasks,args)
                    batch, noise = paired(raw)
                    stats = tr.update(actor,critic,opt,vopt,batch,args,k)
                    history.append(stats|noise)
                    write(folder/'history.json',history)
                    print(s,k,i+1,round(stats['train_sum_mbps'],2),round(noise['paired_std_mbps'],2),flush=True)
                torch.save(dict(init, actor=actor.state_dict(),critic=critic.state_dict(),stage='final',
                                update=len(scene),paired=True),folder/'final.pt')
                write(folder/'completed.json',dict(windows=1920,initial=expected,
                      hashes={'final':digest(folder/'final.pt')}))
    if before != tr.code() | {'scripts/motion_pair.py':digest(Path(__file__))}:
        raise ValueError('Source drift')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--models',type=Path,required=True)
    p.add_argument('--kinds',nargs='+',choices=('st','mlp'),default=['st','mlp'])
    p.add_argument('--seeds',nargs='+',type=int,default=[827,137,431])
    run(p.parse_args())
