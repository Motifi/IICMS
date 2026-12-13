"""Small paired MAPPO development fit. No checkpoint search or sealed test panel."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.peer_study import CONF, build, choose_actions, checked_step, source_hashes
import numpy as np
import torch
from config import get_config
from train_main import parse_args
from algorithms.algorithm.r_actor_critic import R_Actor, R_Critic


VARIANTS = {'mlp':0,'temporal':1,'ranked':2}
PILOT_ROOT = ROOT/'analysis_outputs'/'physical-peer-pilot-v1'


def teacher_data(directory, seeds, horizon):
    """Distinct training-only deployments. No test states or future CSI."""
    features,labels=[],[]
    peaks=np.zeros(5)
    for seed in seeds:
        env,_=build('main',seed,'matrix',horizon)
        eye=np.eye(len(env.env.action_names))
        for _ in range(horizon):
            a=choose_actions(env.env,'greedy')
            features.append(env.env._obs_history.reshape(env.num_agent,-1).copy())
            labels.append(a)
            checked_step(env,a,eye,peaks)
        env.close()
    x,y=np.concatenate(features),np.concatenate(labels)
    np.savez_compressed(directory/'demonstrations.npz',obs=x,actions=y)
    return x,y,peaks


def command(flags,variant):
    lo,hi = CONF['panels']['main']
    settings = dict(CONF['common'],backhaul_lo=lo*1e6,backhaul_hi=hi*1e6,
        objective_horizon=flags.rollout, env_name='IICMSMobility',scenario_name='PeerCSI',
        seed=flags.seed,device=flags.device,n_training_threads=1,n_rollout_threads=flags.workers,
        vec_env='subproc' if flags.workers>1 else 'dummy',episode_length=flags.rollout,
        num_env_steps=flags.steps, actor_backbone='mlp' if variant=='mlp' else 'transformer',
        tf_temporal_readout=VARIANTS[variant],tf_d_model=32,tf_n_layers=2,tf_n_head=4,
        tf_grad_checkpoint=0,hidden_size=64,critic_hidden_size=64,critic_backbone='mlp',
        joint_action_head='flat', gamma=.95,gae_lambda=.95,lr=1e-4,critic_lr=3e-4,
        ppo_epoch=3,num_mini_batch=4,entropy_coef=.005,log_interval=1,save_interval=10000,
        model_dir=str(flags.root/variant/'init'),experiment_name=str(flags.root/variant))
    return [item for k,v in settings.items() for item in ('--'+k,str(v))]+['--no_training_validation']


def mode_weights(y, names):
    """Inverse square-root frequency per family, learned only from training labels."""
    family=torch.tensor([0 if n=='NC' else 1 if n.startswith('CB') else 2 for n in names],device=y.device)
    counts=torch.bincount(family[y],minlength=3).clamp(min=1)
    weights=counts.float().rsqrt()[family]
    return weights / weights[y].mean()


def fit_init(x,y,args,flags):
    args.actor_token_dim=12
    args.critic_token_dim=432
    env,_=build('main',flags.seed,'matrix',flags.rollout)
    torch.manual_seed(flags.seed)
    actor=R_Actor(args,env.observation_space[0],env.action_space[0],torch.device(flags.device))
    weights=mode_weights(y,env.env.action_names) if flags.balance_modes else None
    torch.manual_seed(flags.seed+1)
    critic=R_Critic(args,env.share_observation_space[0])
    env.close()
    optim=torch.optim.Adam(actor.parameters(),lr=8e-4)
    generator=torch.Generator().manual_seed(flags.seed)
    curve=[]
    for _ in range(flags.epochs):
        total=torch.zeros(2,device=flags.device)
        for batch in torch.randperm(len(x),generator=generator).split(512):
            features=actor.base(x[batch])
            logits=actor.act.action_out.linear(features)
            loss=torch.nn.functional.cross_entropy(logits,y[batch],weight=weights)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(),1.)
            optim.step()
            total[0]+=loss.detach()*len(batch)
            total[1]+=(logits.argmax(1)==y[batch]).sum()
        curve.append((total/len(x)).tolist())
    dest=Path(args.model_dir)
    dest.mkdir(parents=True,exist_ok=False)
    torch.save(actor.state_dict(),dest/'actor.pt')
    torch.save(critic.state_dict(),dest/'critic.pt')
    return dict(actor_params=actor.num_params(),critic_params=critic.num_params(),
                critic_sha256=hashlib.sha256((dest/'critic.pt').read_bytes()).hexdigest(),
                warmup_loss_accuracy=curve)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=PILOT_ROOT)
    p.add_argument('--seed',type=int,default=827)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--rollout',type=int,default=64)
    p.add_argument('--steps',type=int,default=4096)
    p.add_argument('--epochs',type=int,default=12)
    p.add_argument('--balance-modes',action='store_true',
                   help='Weight only the imitation warm-up by inverse square root mode frequency')
    p.add_argument('--layouts',type=int,default=160)
    p.add_argument('--variants',nargs='+',choices=list(VARIANTS),default=list(VARIANTS))
    f=p.parse_args()
    if f.steps<1 or f.steps%(f.workers*f.rollout):
        raise ValueError('Require an integer number of complete rollouts')
    f.root=f.root.resolve()
    f.root.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    seeds=list(range(73000,73000+f.layouts))
    training_seeds={f.seed+1000*i for i in range(f.workers)}
    if (set(seeds)&training_seeds or
            (training_seeds|set(seeds))&set(CONF['engineering_seeds'])):
        raise ValueError('Training, warm-up and development scenes must be disjoint')
    commands={name:command(f,name) for name in f.variants}
    config=dict(protocol='physical-peer-pilot-balanced-v1' if f.balance_modes else 'physical-peer-pilot-v1',
                balance_modes=f.balance_modes,teacher='greedy',seeds=seeds,
                warm_steps_per_scene=6,epochs=f.epochs,commands=commands,
                selection='fixed final',train_steps=f.steps)
    (f.root/'config.json').write_text(json.dumps(config,indent=2))
    sources=source_hashes()
    for path in [Path(__file__), ROOT/'algorithms/utils/transformer.py',ROOT/'config.py',ROOT/'train_main.py']:
        sources[path.relative_to(ROOT).as_posix()]=hashlib.sha256(path.read_bytes()).hexdigest()
    (f.root/'source_sha256.json').write_text(json.dumps(sources,indent=2))
    x,y,peaks=teacher_data(f.root,seeds,6)
    print('demonstrations',x.shape,np.bincount(y,minlength=9),'peaks',peaks,flush=True)
    x=torch.as_tensor(x,dtype=torch.float32,device=f.device)
    y=torch.as_tensor(y,dtype=torch.long,device=f.device)
    initial={}
    for name,args in commands.items():
        initial[name]=fit_init(x,y,parse_args(args,get_config()),f)
        print(name,initial[name],flush=True)
        (f.root/'warmup.json').write_text(json.dumps(initial,indent=2))
    if len({v['critic_sha256'] for v in initial.values()})!=1:
        raise RuntimeError('Mismatched critic initialization')
    del x,y
    if f.device=='cuda':
        torch.cuda.empty_cache()
    for name,args in commands.items():
        print('PPO',name,flush=True)
        with (f.root/name/'train.log').open('w',encoding='utf-8') as log:
            subprocess.run([sys.executable,'-B','-u',str(ROOT/'train_main.py'),*args],
                           cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
        finished=json.loads((f.root/name/'run1/train_completed.json').read_text())
        if finished['environment_steps']!=f.steps:
            raise RuntimeError(f'Incomplete PPO training for {name}')
        print('complete',name,finished,flush=True)


if __name__=='__main__':
    main()
