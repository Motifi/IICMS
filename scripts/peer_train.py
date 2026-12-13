"""On-policy MAPPO for held physical decisions. No evaluation scenes are sampled."""
from pathlib import Path
import argparse
import json
import multiprocessing as mp
import sys
import traceback
from contextlib import contextmanager

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.peer_control import OUT, Window, original_obs, sources, write, digest
from scripts.peer_light import INDEPENDENT, KINDS, SHARED, actor_inputs, observe
import numpy as np

def trajectory_worker(pipe, panel, period, count, kind):
    try:
        while True:
            seed = pipe.recv()
            if seed is None:
                return
            sim = Window(panel, seed, count*period)
            try:
                for step in range(count):
                    raw = original_obs(sim.c)
                    pipe.send((raw, None if kind == 'paper' else observe(sim.c, kind, raw)))
                    action = pipe.recv()
                    if action is None:
                        return
                    rate, reward, _ = sim.advance(action, period)
                    pipe.send((rate, reward))
            finally:
                sim.close()
    except EOFError:
        pass
    except Exception:
        pipe.send(traceback.format_exc())
    finally:
        pipe.close()


@contextmanager
def workers(args, kind):
    ctx = mp.get_context('spawn')
    members = []
    try:
        for _ in range(args.workers):
            front, back = ctx.Pipe()
            proc = ctx.Process(target=trajectory_worker,
                args=(back,args.panel,args.period,args.length,kind), daemon=True)
            proc.start()
            back.close()
            members.append((front,proc))
        yield [p for p,_ in members]
    finally:
        for pipe,_ in members:
            try:
                pipe.send(None)
            except (EOFError, OSError):
                pass
            pipe.close()
        for _,proc in members:
            proc.join(5)
            if proc.is_alive():
                proc.terminate()
                proc.join()


def collect(pipes):
    records = []
    for p in pipes:
        r = p.recv()
        if isinstance(r,str):
            raise RuntimeError(r)
        records.append(r)
    return zip(*records)


def sample(actor, critic, kind, pipes, seeds, args):
    import torch
    for pipe,seed in zip(pipes,seeds):
        pipe.send(seed)
    batch = []
    for _ in range(args.length):
        obs, extra = collect(pipes)
        state = torch.as_tensor(np.stack(obs),device=args.device)
        x = state if kind=='paper' else torch.as_tensor(np.stack(extra),device=args.device)
        with torch.no_grad():
            logits = actor(x)
            dist = torch.distributions.Categorical(logits=logits)
            actions = dist.sample()
            value = critic(state)
            logp = dist.log_prob(actions)
        for pipe,a in zip(pipes,actions.cpu().numpy()):
            pipe.send(a)
        rates, rewards = collect(pipes)
        system = torch.as_tensor(np.stack(rates).sum(1), device=args.device,dtype=torch.float32)
        if args.reward=='team':
            reward = system[:,None].expand(-1,30)
        else:
            reward = torch.as_tensor(np.stack(rewards),device=args.device,dtype=torch.float32)
        batch.append((state,x,actions,value,logp,reward/600.,system))
    return [torch.stack(v) for v in zip(*batch)]


def gae(reward,value,gamma,lam):
    """Every worker terminates at the end of this batch."""
    import torch
    delta = reward - value
    delta[:-1] += gamma * value[1:]
    advantage = torch.empty_like(delta)
    tail = 0.
    for t in reversed(range(len(delta))):
        tail = delta[t] + gamma*lam*tail
        advantage[t] = tail
    return advantage, advantage+value


def update(actor, critic, optim, voptim, batch, args, kind):
    import torch
    state,x,actions,value,logp,reward,system = batch
    adv, returns = gae(reward,value,args.gamma,args.gae_lambda)
    state,x,actions,old,adv,returns = [t.flatten(0,1) for t in (state,x,actions,logp,adv,returns)]
    # Individual value scales and advantages retain each user's objective.
    adv = (adv-adv.mean(0))/adv.std(0,unbiased=False).clamp_min(1e-5)
    history = []
    for _ in range(args.ppo_epochs):
        for ix in torch.randperm(len(x),device=x.device).chunk(args.batches):
            dist = torch.distributions.Categorical(logits=actor(x[ix]))
            diff = dist.log_prob(actions[ix])-old[ix]
            ratio = diff.exp()
            pg = torch.minimum(ratio*adv[ix],ratio.clamp(.8,1.2)*adv[ix])
            entropy = dist.entropy().mean()
            loss = -pg.mean() - args.entropy*entropy
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(),.5,error_if_nonfinite=True)
            optim.step()
            v = critic(state[ix])
            vloss = (v-returns[ix]).square().mean()
            voptim.zero_grad(set_to_none=True)
            vloss.backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(),.5,error_if_nonfinite=True)
            voptim.step()
            history.append(torch.stack([loss.detach(),vloss.detach(),entropy.detach(),
                                        (ratio-1-diff).mean().detach()]))
    result = dict(zip(('policy_loss','value_loss','entropy','kl'),torch.stack(history).mean(0).tolist()))
    result.update(train_sum_mbps=system.mean().item(),train_reward_mbps=reward.mean().item()*600,
                  action_share=(torch.bincount(actions.flatten(),minlength=9)/actions.numel()).tolist())
    return result


def warmup(actor, kind, args):
    import torch
    if not args.epochs:
        return []
    folder = args.teacher
    meta = json.loads((folder/'config.json').read_text())
    completed = json.loads((folder/'completed.json').read_text())
    filename = folder/'teacher.npz'
    if (meta['panel']!=args.panel or meta['period']!=args.period or meta['teacher']!='greedy' or
            not set(meta['seeds'])<=set(range(75000,76000)) or digest(filename)!=completed['sha256']):
        raise ValueError('Teacher protocol mismatch')
    with np.load(filename) as data:
        raw = data['paper'] if kind in INDEPENDENT else None
        features = data['features'] if kind != 'paper' or args.credit is not None else None
        x = torch.as_tensor(actor_inputs(kind, raw, features), device=args.device)
        y = torch.as_tensor(data['actions'],device=args.device)
        if args.credit is not None:
            from scripts.peer_credit import improved_labels
            labels = improved_labels(args.credit, meta, features, data['actions'], args.margin)
            write(args.root/kind/'credit.json',dict(margin=args.margin,
                    revised=float(np.mean(labels!=data['actions'])),
                    counts=np.bincount(labels.ravel(),minlength=9).tolist()))
            y = torch.as_tensor(labels,device=args.device)
    family = torch.tensor([0]*4+[1]*4+[2],device=args.device)
    count = torch.bincount(family[y].flatten(),minlength=3).clamp_min(1)
    weights = count.float().pow(-args.balance)[family]
    weights /= weights[y].mean()
    optimizer = torch.optim.Adam(actor.parameters(),lr=args.warm_lr)
    rng = torch.Generator().manual_seed(args.seed+23)
    hist = []
    for _ in range(args.epochs):
        totals = torch.zeros(2,device=args.device)
        for ix in torch.randperm(len(x),generator=rng).split(64):
            # Sample exchangeable UE orderings for each independent policy.
            if kind in INDEPENDENT:
                idx = torch.randint(30,(len(ix),30),generator=rng)
                rows = ix[:,None]
                data,labels = x[rows,idx],y[rows,idx]
            else:
                data,labels = x[ix],y[ix]
            logits = actor(data)
            loss = torch.nn.functional.cross_entropy(logits.flatten(0,1),labels.flatten(),weight=weights)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            totals[0] += loss.detach()*len(ix)
            totals[1] += (logits.argmax(-1)==labels).float().mean()*len(ix)
        hist.append((totals/len(x)).tolist())
    return hist


def train(args,kind,seeds):
    import torch
    from scripts.peer_models import make_actor, make_critic
    dest = args.root/kind
    dest.mkdir()
    torch.manual_seed(args.seed)
    actor = make_actor(kind).to(args.device)
    warm = warmup(actor,kind,args)
    torch.manual_seed(args.seed+1)
    critic = make_critic().to(args.device)
    optim = torch.optim.Adam(actor.parameters(),lr=args.lr,eps=1e-5)
    voptim = torch.optim.Adam(critic.parameters(),lr=args.critic_lr,eps=1e-5)
    def save(stage,update_number):
        torch.save(dict(kind=kind, actor=actor.state_dict(), critic=critic.state_dict(),
                        period=args.period, seed=args.seed, panel=args.panel, update=update_number,
                        reward=args.reward),dest/f'{stage}.pt')
    write(dest/'warmup.json',dict(parameters=sum(p.numel() for p in actor.parameters()),curve=warm))
    save('init',0)
    print(kind,'warm',warm[-1:] or 'none',flush=True)
    history = []
    with workers(args,kind) as pipes:
        for i in range(args.updates):
            batch = sample(actor,critic,kind,pipes,seeds[i],args)
            stats = update(actor,critic,optim,voptim,batch,args,kind)
            history.append(stats)
            write(dest/'history.json',history)
            print(kind,i+1,round(stats['train_sum_mbps'],2),round(stats['entropy'],3),
                  round(stats['kl'],5),flush=True)
    save('final',args.updates)
    write(dest/'completed.json',dict(updates=args.updates,windows=args.updates*args.workers*args.length,
                                   hashes={k:digest(dest/f'{k}.pt') for k in ['init','final']}))


def main():
    import torch
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--teacher',type=Path,default=OUT/'teacher')
    p.add_argument('--kinds',nargs='+',choices=KINDS,default=['paper', *SHARED])
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    p.add_argument('--panel',choices=('main','stress'),default='main')
    p.add_argument('--reward',choices=('paper','team'),default='paper')
    p.add_argument('--seed',type=int,default=827)
    p.add_argument('--period',type=int,default=10)
    p.add_argument('--length',type=int,default=20)
    p.add_argument('--workers',type=int,default=12)
    p.add_argument('--updates',type=int,default=12)
    p.add_argument('--batches',type=int,default=4)
    p.add_argument('--ppo-epochs',type=int,default=4)
    p.add_argument('--epochs',type=int,default=0)
    p.add_argument('--balance',type=float,default=.5)
    p.add_argument('--credit',type=Path,help='Train-only intervention estimator directory')
    p.add_argument('--margin',type=float,default=1.)
    p.add_argument('--warm-lr',type=float,default=.001)
    p.add_argument('--lr',type=float,default=.0003)
    p.add_argument('--critic-lr',type=float,default=.0003)
    p.add_argument('--gamma',type=float,default=.95)
    p.add_argument('--gae-lambda',type=float,default=.95)
    p.add_argument('--entropy',type=float,default=.005)
    args = p.parse_args()
    if args.credit is not None and not args.epochs:
        p.error('Counterfactual teacher labels require a warmup')
    if (min(args.updates,args.period,args.workers,args.length,args.ppo_epochs,args.batches)<1 or
            args.workers*args.updates>10000 or args.epochs<0 or args.length*args.workers<args.batches):
        p.error('Invalid training size')
    torch.set_num_threads(1)
    args.root.mkdir(parents=True,exist_ok=False)
    seeds = np.random.default_rng(args.seed).choice(np.arange(76000,86000),size=(args.updates,args.workers),
                                                    replace=False).tolist()
    code = (Path(__file__), *[ROOT/f'scripts/peer_{f}.py' for f in ('features','models','tokens','teach','light')])
    if args.credit is not None:
        code += (ROOT/'scripts/peer_credit.py',ROOT/'scripts/peer_interventions.py')
    hashes = sources(*code)
    write(args.root/'source_sha256.json',hashes)
    params = {k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    write(args.root/'config.json', dict(protocol='peer-ctde-v1', training_seeds=seeds, args=params,
          selection='fixed final',teacher_sha256=digest(args.teacher/'teacher.npz') if args.epochs else None,
          credit_sha256=digest(args.credit/'features.pt') if args.credit is not None else None))
    for kind in args.kinds:
        train(args,kind,seeds)
    if hashes!=sources(*code):
        raise ValueError('Training source drift')


if __name__=='__main__':
    main()
