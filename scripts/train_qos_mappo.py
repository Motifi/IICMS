"""Anchor-free shared nine-action MAPPO on the locked hard-QoS paper radio."""
from argparse import ArgumentParser
from pathlib import Path
import csv
import hashlib
import json
import random
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.runtime_env import normalize_thread_environment
normalize_thread_environment()
import numpy as np
import torch
from config import get_config
from train_main import parse_args
from envs.env_iicms_mobile import IICMSMobileDiscreteActionEnv
from envs.env_wrappers import DummyVecEnv
from runner.shared.env_runner import EnvRunner, _OBJECTIVE_METRIC_SPECS

CONFIG=ROOT/'configs/paper_mobile_hard_qos.json'


def settlement(metrics,req,cap,xi,tol):
    rate=metrics['rate']/1e6
    excess=rate@metrics['served_by_ap']-cap/xi
    deficit=(req-rate).clip(min=0)
    ok=bool((deficit==0).all() and (excess<=tol).all())
    sr=rate.sum()
    # Feasible slots score [0,1), infeasible slots score at most -1.
    severity=max(float((deficit/req).max()),float((excess/(cap/xi)).clip(min=0).max()))
    reward=sr/(1000.+sr) if ok else -1.-severity/(1.+severity)
    return dict(feasible=int(ok),failed_ues=int((deficit>0).sum()),overloaded_aps=int((excess>tol).sum()),
                max_deficit_mbps=float(deficit.max()),max_excess_mbps=float(excess.clip(min=0).max()),
                sum_mbps=float(sr),air_mbps=float(np.sum(metrics['rate_pre'])/1e6),reward=float(reward))


class QoSEnv(IICMSMobileDiscreteActionEnv):
    def __init__(self,args,writer,tol):
        super().__init__()
        self.configure(args)
        self.env.resample_layout=True
        self.env.episode_limit=200
        self.seed(args.seed)
        self.audit=[]
        self.writer=writer
        self.tol=tol

    def step_compact(self,actions):
        decoded=self.env._decode_iicms_actions(actions)[2]
        obs,rewards,dones,metrics=super().step_compact(actions)
        core=self.env
        row=settlement(core._last_physical_metrics,core._rate_req_mbps,core.backhaul_caps/1e6,
                       core.paper_parameters.paper_xi,self.tol)
        self.last_decoded=decoded
        self.audit.append(row)
        self.writer.writerow(dict(step=len(self.audit),**row))
        return obs,np.full_like(rewards,row['reward']),dones,metrics|dict(hard_qos_proxy=row['reward'])


class CheckedRunner(EnvRunner):
    @torch.no_grad()
    def collect(self,step):
        outputs=super().collect(step)
        _,actions,old,_,_,onehot=outputs
        np.testing.assert_array_equal(onehot.argmax(-1),actions[...,0])
        logp,_=self.trainer.policy.actor.evaluate_actions(self.buffer.obs[step,0],self.buffer.rnn_states[step,0],
                                actions[0],self.buffer.masks[step,0])
        difference=float(np.abs(logp.cpu().numpy()-old[0]).max())
        if difference>1e-5:
            raise ValueError('Rollout sampling and evaluation log probabilities differ')
        self.max_log_error=max(getattr(self,'max_log_error',0.),difference)
        return outputs

    def insert(self,data):
        actions,logp=data[5:7]
        np.testing.assert_array_equal(self.envs.envs[0].last_decoded,actions[0,:,0])
        pos=self.buffer.step
        super().insert(data)
        np.testing.assert_array_equal(self.buffer.actions[pos],actions)
        np.testing.assert_array_equal(self.buffer.action_log_probs[pos],logp)
        self.action_counts+=np.bincount(actions.astype(int).ravel(),minlength=9)


def settings(backbone,seed,steps):
    config=json.loads(CONFIG.read_text())
    args=parse_args(['--paper_actor',backbone,'--radio_model','paper','--no_training_validation'],get_config())
    for k,v in config['environment'].items():
        setattr(args,k,v)
    vals=dict(env_name='IICMSMobility',scenario_name='PaperMobileHardQoS',algorithm_name='mappo',
              experiment_name='anchor_free',reward_mode='team_rate',ue_speed=15,seed=seed,
              num_env_steps=steps,episode_length=200,n_rollout_threads=1,n_training_threads=1,
              share_policy=True,use_centralized_V=True,critic_dedup=True,vec_env='dummy',
              num_mini_batch=4,ppo_epoch=5,lr=.0003,critic_lr=.0003,gamma=.99,
              use_eval=False,log_interval=1,save_interval=1,pathloss_model='classic',device='cpu')
    for k,v in vals.items():
        setattr(args,k,v)
    return args,config['objective']['capacity_roundoff_mbps']


def digest(model):
    h=hashlib.sha256()
    for v in model.state_dict().values():
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--backbone',choices=['transformer','track_mlp'],default='transformer')
    parser.add_argument('--seed',type=int,default=551337)
    parser.add_argument('--steps',type=int,default=200)
    parser.add_argument('--out',type=Path,required=True)
    opts=parser.parse_args()
    if opts.steps<=0 or opts.steps%200:
        parser.error('--steps must be a positive multiple of the 200-step horizon')
    args,tol=settings(opts.backbone,opts.seed,opts.steps)
    opts.out.mkdir(parents=True,exist_ok=False)
    random.seed(opts.seed)
    np.random.seed(opts.seed)
    torch.set_num_threads(1)
    torch.manual_seed(opts.seed)
    fields='step feasible failed_ues overloaded_aps max_deficit_mbps max_excess_mbps sum_mbps air_mbps reward'.split()
    with (opts.out/'slots.csv').open('w',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=fields)
        writer.writeheader()
        env=QoSEnv(args,writer,tol)
        envs=DummyVecEnv([lambda:env])
        # The radio computes its native reward internally; the adapter returns its own
        # team-wide scalar to PPO, so label subsequent runner logs accordingly.
        args.native_radio_reward_mode=args.reward_mode
        args.reward_mode='hard_qos_slot_proxy'
        _OBJECTIVE_METRIC_SPECS[args.reward_mode]=('QoS proxy','hard_qos_proxy','')
        args.joint_num_actions=len(env.joint_action_names)
        args.joint_valid_action_indices=env.joint_action_indices
        args.joint_num_sizes=env.joint_num_sizes
        (opts.out/'config.json').write_text(json.dumps(vars(args),indent=2))
        runner=CheckedRunner(dict(all_args=args,envs=envs,eval_envs=None,num_agents=30,
                                  device=torch.device('cpu'),run_dir=opts.out))
        print(f'[hard QoS] shared paper {opts.backbone}, flat nine-action categorical; hard_qos_slot_proxy',flush=True)
        runner.action_counts=np.zeros(9,dtype=int)
        initial=digest(runner.policy.actor)
        try:
            runner.run()
            final=digest(runner.policy.actor)
            rates=np.asarray([r['sum_mbps'] for r in env.audit])
            feasible=np.asarray([r['feasible'] for r in env.audit]).reshape(-1,200)
            assert rates.size==opts.steps and runner.action_counts.sum()==opts.steps*30
            if initial==final:
                raise ValueError('PPO did not change the actor')
            summary=dict(steps=opts.steps,actor=opts.backbone,seed=opts.seed,updates=len(feasible),
                      feasible_steps=int(feasible.sum()),full_feasible_trajectories=int(feasible.all(1).sum()),
                      descriptive_delivered_mbps=rates.mean(),actual_ap_violations=sum(r['overloaded_aps'] for r in env.audit),
                      initial_actor_sha256=initial,updated_actor_sha256=final,max_action_logp_error=runner.max_log_error,
                      executed_action_counts=dict(zip(env.joint_action_names,runner.action_counts.tolist())),
                      actor_parameters=sum(p.numel() for p in runner.policy.actor.parameters()),
                      critic_parameters=sum(p.numel() for p in runner.policy.critic.parameters()),
                      reward='per-slot feasible: SR/(1000+SR); infeasible: -1-severity/(1+severity)',
                      capacity_tolerance_mbps=tol,radio_config_sha256=hashlib.sha256(CONFIG.read_bytes()).hexdigest())
            (opts.out/'summary.json').write_text(json.dumps(summary,indent=2))
            print(json.dumps(summary),flush=True)
        finally:
            runner.writter.close()
            envs.close()


if __name__=='__main__':
    main()
