"""Adapt the strongest prior paired MAPPO controllers to the new radio.

The full run uses exactly the same 1,024 training layouts, speeds, two paired
trajectories and 24 held decisions as the response fit. Models start from the
prior paired weights, giving this control additional historical supervision.
"""
import argparse
from contextlib import contextmanager
import multiprocessing as mp
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.motion_data import Memory
from scripts.motion_pair import paired
from scripts.peer_control import original_obs, digest, sources, write
from scripts.peer_train import sample, update
from scripts.wcl_data import PLAN, RADIO_FILES, SPEEDS
from scripts.wcl_policy import read, radio, resolve_actor
from scripts.wcl_window import StudyWindow, affinity
import numpy as np


def schedule(layouts,seed):
    """Each speed occurs once every two batches, with two action paths per site."""
    n = len(layouts)
    if (n%8 or not n or len({i for i,v in layouts})!=n or
            any(not 31500000<=i<31503000 or v!=SPEEDS[j%8] for j,(i,v) in enumerate(layouts))):
        raise ValueError('Expected a balanced training-only bank')
    rng = np.random.default_rng(seed)
    cols = [rng.permutation([i for i,v in layouts if v==speed]) for speed in SPEEDS]
    groups = []
    for idx in range(n//8):
        order = rng.permutation(len(SPEEDS))
        for start in (0,4):
            groups.append([(int(cols[q][idx]),SPEEDS[q]) for q in order[start:start+4] for _ in range(2)])
    return groups


def worker(pipe,length,spec,mask):
    try:
        if mask is not None and affinity()!=mask:
            raise ValueError('Wrong training affinity')
        while True:
            job = pipe.recv()
            if job is None:
                return
            i,v = job
            sim = StudyWindow('main',i,10*length,v,spec)
            memory = Memory()
            try:
                for _ in range(length):
                    pipe.send((original_obs(sim.c),memory(sim.c)))
                    a = pipe.recv()
                    if a is None:
                        return
                    r,_ = sim.step(a)
                    # peer_train.sample computes team reward from rates.
                    pipe.send((r,np.zeros_like(r)))
                pipe.send((sim.scenario(),sim.peaks,affinity()))
            finally:
                sim.close()
    except (EOFError,BrokenPipeError):
        return
    except Exception:
        pipe.send(traceback.format_exc())
    finally:
        pipe.close()


@contextmanager
def workers(length,spec,mask):
    ctx = mp.get_context('spawn')
    pipes,children = [],[]
    try:
        for _ in range(8):
            front,back = ctx.Pipe()
            p = ctx.Process(target=worker,args=(back,length,spec,mask),daemon=True)
            p.start()
            back.close()
            pipes.append(front)
            children.append(p)
        yield pipes
    finally:
        for pipe in pipes:
            try:
                pipe.send(None)
            except (BrokenPipeError,OSError):
                pass
            pipe.close()
        for p in children:
            p.join(5)
            if p.is_alive():
                p.terminate()
                p.join()


def checks(pipes):
    info = [pipe.recv() for pipe in pipes]
    for row in info:
        if isinstance(row,str):
            raise RuntimeError(row)
    if any(info[j][0]!=info[j+1][0] for j in range(0,8,2)):
        raise ValueError('Unmatched training trajectories')
    return dict(scenarios=[info[j][0] for j in range(0,8,2)],affinity=[x[2] for x in info],
                peaks=np.max([x[1] for x in info],0).tolist())


def training_sources():
    names = ('motion_model','motion_data','motion_pair','peer_models','peer_train','peer_features',
             'peer_interventions','peer_light','peer_tokens','wcl_data','wcl_policy','wcl_value')
    return sources(*RADIO_FILES,PLAN,Path(__file__),*(ROOT/f'scripts/{k}.py' for k in names))


def train(a):
    import torch
    from scripts.motion_model import Actor
    from scripts.peer_models import make_critic
    torch.set_num_threads(1)
    before = training_sources()
    identity = read(a.response/'completed.json')
    for f,sha in identity['hashes'].items():
        if digest(a.response/f)!=sha:
            raise ValueError('Changed data allocation')
    fit = read(a.response/'config.json')
    if (fit['protocol']!='wcl-response-v2' or not 1<=a.layouts<=len(fit['train'])
            or identity['train_pairs']%len(fit['train']) or len(set(a.seeds))!=len(a.seeds)):
        raise ValueError('Invalid reference fit')
    a.length = identity['train_pairs']//len(fit['train'])
    a.root.mkdir(parents=True,exist_ok=False)
    write(a.root/'source_sha256.json',before)
    settings = {k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    jobs = {str(seed):schedule(fit['train'][:a.layouts],seed) for seed in a.seeds}
    starters = {f'{s}/{k}':resolve_actor('pair-'+k,s) for k in a.kinds for s in a.seeds}
    count = a.length*2*a.layouts
    write(a.root/'config.json',dict(protocol='wcl-mappo-adaptation-v2',response=digest(a.response/'completed.json'),
          radio=fit['radio'],args=settings,initial=starters,scene=jobs,selection='fixed final',
          decisions_per_model=count,scale=60,critic_lr=.001,torch=str(torch.__version__),numpy=np.__version__))
    with workers(a.length,radio(fit['radio']),a.affinity) as pipes:
        for k in a.kinds:
            for s in a.seeds:
                root = a.root/str(s)/k
                root.mkdir(exist_ok=False,parents=True)
                start = time.monotonic()
                meta = starters[f'{s}/{k}']
                path = ROOT/meta['path']
                if digest(path)!=meta['sha256']:
                    raise ValueError('Model drift')
                initial = torch.load(path,map_location='cpu',weights_only=True)
                if (initial['seed'],initial['kind'],initial['stage'],initial['period'],initial['reward']) != (
                        s,k,'final',10,'team'):
                    raise ValueError('Incorrect source model')
                torch.manual_seed(s)
                actor = Actor(k).to(a.device)
                actor.load_state_dict(initial['actor'])
                critic = make_critic().to(a.device)
                critic.load_state_dict(initial['critic'])
                torch.manual_seed(s+20)
                opt = torch.optim.Adam(actor.parameters(),lr=a.lr,eps=1e-5)
                vo = torch.optim.Adam(critic.parameters(),lr=.001,eps=1e-5)
                history = []
                for j,batch in enumerate(jobs[str(s)]):
                    raw = sample(actor,critic,k,pipes,batch,a)
                    info = checks(pipes)
                    centered,noise = paired(raw)
                    result = update(actor,critic,opt,vo,centered,a,k)
                    history.append(dict(update=j+1,elapsed=time.monotonic()-start,**result,**noise,**info))
                    if j%4==0 or j+1==len(jobs[str(s)]):
                        write(root/'history.json',history)
                        print(s,k,j+1,round(result['train_sum_mbps'],2),round(history[-1]['elapsed'],1),flush=True)
                torch.save(dict(initial,actor=actor.state_dict(),critic=critic.state_dict(),adapted=True,
                                update=len(history)),root/'final.pt')
                write(root/'completed.json',dict(windows=count,initial=meta['sha256'],seed=s,kind=k,
                      seconds=time.monotonic()-start,sha256=digest(root/'final.pt'),history=digest(root/'history.json')))
                if training_sources()!=before:
                    raise ValueError('Training implementation changed')
    write(a.root/'completed.json',dict(hashes={f:digest(a.root/f) for f in
          ['source_sha256.json','config.json',*[f'{key}/completed.json' for key in starters]]}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--response',type=Path,required=True)
    p.add_argument('--layouts',type=int,default=1024)
    p.add_argument('--seeds',type=int,nargs='+',default=[827,137,431])
    p.add_argument('--kinds',choices=['st','mlp'],nargs='+',default=['st','mlp'])
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--affinity',type=int)
    p.add_argument('--lr',type=float,default=.00005)
    p.set_defaults(reward='team',gamma=.95,gae_lambda=.95,ppo_epochs=3,batches=4,entropy=.005)
    train(p.parse_args())
