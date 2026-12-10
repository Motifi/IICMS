"""NC-based, masked multi-agent PPO for the paired mobile QoS study."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.runtime_env import normalize_thread_environment
normalize_thread_environment()

import numpy as np
import torch
from gym import spaces
from algorithms.algorithm.r_mappo import RMAPPO
from algorithms.algorithm.rMAPPOPolicy import RMAPPOPolicy
from envs.env_iicms_mobile import IICMSMobileDiscreteActionEnv
from envs.physical_downlink import Schedule
from scripts.nc_switch_data import CONFIG, OUT, menu
from scripts.qos_candidate_radio import radio_label
from scripts.train_qos_mappo import settings
from utils.shared_buffer import SharedReplayBuffer

PROTOCOL = ROOT / 'configs/nc_switch_study.json'
STUDY = json.loads(PROTOCOL.read_text())
REG = STUDY['mappo']
HORIZON = STUDY['trajectory_steps']
OUTPUT = OUT / 'mappo'


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf8')
    tmp.replace(path)


def scene(seed):
    env = IICMSMobileDiscreteActionEnv()
    locked = json.loads(CONFIG.read_text())['environment']
    env.configure(argparse.Namespace(**(locked | dict(ue_speed=STUDY['speed_mps'], seed=seed))))
    return env, env.reset().reshape(30, 4, 16)


def actor_inputs(obs, req, cap):
    frames = np.asarray(obs, dtype=np.float32).reshape(len(req), 4, 16).copy()
    frames[..., 0] = np.log1p(frames[..., 0] * 100 / np.asarray(req)[:, None])
    ids = frames[..., 11:16].astype(int)
    frames[..., 6:11] = np.where(ids > 0, frames[..., 6:11] * 100 / np.asarray(cap)[(ids-1).clip(0)], 0.)
    return frames.reshape(len(req), -1)


def eligibility(profiles, labels, count, nc, n_actions):
    allowed = np.zeros((profiles.shape[1], n_actions), dtype=np.float32)
    allowed[:, nc] = 1
    if count:
        changed = profiles[labels.index(f'strong{count}_CB_L2')] != nc
        if changed.sum() != count:
            raise ValueError('Nomination does not match declared action budget')
        allowed[changed] = 1
    return allowed


def build(backbone, seed, env, device):
    args, _ = settings(backbone, seed, REG['budget'])
    args.joint_action_head = 'flat'
    args.gamma = REG['gamma']
    args.ppo_epoch = REG['ppo_epochs']
    args.num_mini_batch = REG['minibatches']
    action_space = spaces.Discrete(len(env.env.action_names))
    policy = RMAPPOPolicy(args, env.observation_space[0], env.share_observation_space[0], action_space, device)
    return args, action_space, policy


def rollout(env, obs, policy, args, owner, buffer, trainer, rng):
    core = env.env
    names, req, cap = core.action_names, core._rate_req_mbps, core.backhaul_caps / 1e6
    nc = names.index('NC')
    n, count_actions = len(req), len(names)
    encoded = np.eye(count_actions, dtype=np.float32)
    anchor = np.full(n, nc)
    expanded = lambda val: np.full((1,n,1), val, dtype=np.float32)
    sample = core._radio.channel_pair
    def capture(*values):
        capture.channels = sample(*values)
        return capture.channels
    core._radio.channel_pair = capture
    hidden = buffer.rnn_states[0,0].copy()
    masks = expanded(1)[0]
    sr, failures, harms, rescues, edits = [], 0, 0, 0, 0
    trainer.prep_rollout()
    for t in range(HORIZON):
        features = actor_inputs(obs, req, cap)
        profiles, labels = menu(obs, req, cap, names)
        k = int(rng.choice(REG['training_nominee_counts']))
        allowed = eligibility(profiles, labels, k, nc, count_actions)
        buffer.obs[t,0] = features
        buffer.share_obs[t,0,0] = features.ravel()
        buffer.available_actions[t,0] = allowed
        buffer.masks[t,0] = masks
        with torch.no_grad():
            v, a, logp, _, _ = policy.get_actions(features.reshape(1,-1), features, hidden,
                                                  hidden[:1], masks, allowed)
            if t == 0:
                checked, _ = policy.actor.evaluate_actions(features, hidden, a, masks, allowed)
                torch.testing.assert_close(checked,logp)
        joint = a.cpu().numpy().reshape(n)
        if not allowed[np.arange(n),joint].all():
            raise ValueError('Actor emitted ineligible action')
        # Schedule is fixed before advancing the environment; true channels are used only for training credit.
        base_schedule = Schedule.from_clusters(np.full(n,core.joint_actions[nc][0]),core._clusters_for_actions(anchor),core.ap_num)
        next_obs = env.step_compact(encoded[joint])[0].reshape(n,4,16)
        actual = core._last_physical_metrics
        rates = actual['rate'] / 1e6
        if np.max(rates @ actual['served_by_ap'] - cap/core.paper_parameters.paper_xi) > 1e-8:
            raise ValueError('Post-settlement capacity exceeded')
        reference = radio_label(*capture.channels,base_schedule,core._radio)[1]
        if np.all(joint == nc):
            np.testing.assert_allclose(reference,rates,atol=1e-9,rtol=1e-12)
        ok, ref_ok = bool(np.all(rates >= req)), bool(np.all(reference >= req))
        reward = ((rates.sum()-reference.sum())/REG['reward_gain_scale_mbps']
                  + REG['relative_qos_penalty'] * (int(ok)-int(ref_ok)))
        buffer.insert(actor_inputs(next_obs,req,cap).reshape(1,1,-1), actor_inputs(next_obs,req,cap)[None],
                      hidden[None], hidden[None], joint.reshape(1,n,1), logp.cpu().numpy()[None],
                      expanded(v.item()), expanded(reward), expanded(t+1 < HORIZON))
        sr.append(rates.sum())
        failures += int(not ok)
        harms += int(ref_ok and not ok)
        rescues += int(ok and not ref_ok)
        edits += int(np.sum(joint != nc))
        obs = next_obs
    buffer.compute_returns(expanded(0),trainer.value_normalizer)
    return dict(scene=owner,delivered_mbps=float(np.mean(sr)),passing_steps=HORIZON-failures,
                harm=harms,rescue=rescues,ue_edits=edits)


def train(backbone, seed, out, episodes, device):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True,exist_ok=False)
    initializer, _ = scene(STUDY['training_scenarios'][0])
    args, action_space, policy = build(backbone,seed,initializer,device)
    trainer = RMAPPO(args,policy,device)
    buffer = SharedReplayBuffer(args,30,initializer.observation_space[0],initializer.share_observation_space[0],action_space)
    initializer.close()
    rows = []
    bank = range(STUDY['training_scenarios'][0],STUDY['training_scenarios'][1]+1)
    # Every independently trained policy sees the same ordered training topologies.
    if not 1 <= episodes <= len(bank):
        raise ValueError('Episode count exceeds the registered training panel')
    save_json(out/'config.json',dict(protocol=STUDY,actor=backbone,seed=seed,device=str(device),
              episodes=episodes,actor_parameters=sum(p.numel() for p in policy.actor.parameters()),
              critic_parameters=sum(p.numel() for p in policy.critic.parameters()),
              radio_sha256=hash_file(CONFIG),protocol_sha256=hash_file(PROTOCOL)))
    for index in range(episodes):
        env,obs = scene(bank[index])
        start = perf_counter()
        try:
            line = rollout(env,obs,policy,args,bank[index],buffer,trainer,rng)
        finally:
            env.close()
        line['rollout_seconds'] = perf_counter()-start
        start = perf_counter()
        trainer.prep_training()
        stats = trainer.train(buffer)
        buffer.after_update()
        line.update(steps=(index+1)*HORIZON,update_seconds=perf_counter()-start,**stats)
        rows.append(line)
        with (out/'curve.csv').open('a',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=line)
            if index == 0:
                writer.writeheader()
            writer.writerow(line)
        print(backbone,seed,index+1,line['passing_steps'],round(line['delivered_mbps'],1),flush=True)
    for name,model in [('actor',policy.actor),('critic',policy.critic)]:
        torch.save(model.state_dict(),out/f'{name}.pt')


class Deployed:
    def __init__(self, directory, k=None):
        torch.set_num_threads(1)
        registration = json.loads((directory/'config.json').read_text())
        first, _ = scene(STUDY['training_scenarios'][0])
        self.names = list(first.env.action_names)
        args, _, policy = build(registration['actor'],registration['seed'],first,torch.device('cpu'))
        first.close()
        self.hidden = np.zeros((30,args.recurrent_N,args.hidden_size),dtype=np.float32)
        self.masks = np.ones((30,1),dtype=np.float32)
        self.actor = policy.actor.eval()
        self.actor.load_state_dict(torch.load(directory/'actor.pt',map_location='cpu',weights_only=True))
        if k is None:
            gate = json.loads((directory/'gate.json').read_text())
            if gate['actor_sha256'] != hash_file(directory/'actor.pt') or gate['protocol_sha256'] != hash_file(PROTOCOL):
                raise ValueError('Frozen checkpoint or protocol mismatch')
            k = gate['nominees']
        self.k = k

    @torch.inference_mode()
    def __call__(self, obs, req, cap, profiles, labels):
        nc = self.names.index('NC')
        if not self.k:
            return np.full(len(req),nc,dtype=int)
        allowed = eligibility(profiles, list(labels), self.k, nc, len(self.names))
        result,_,_ = self.actor(actor_inputs(obs,req,cap),self.hidden,self.masks,allowed,deterministic=True)
        return result.numpy().ravel()


def validate_run(policy, sid):
    env, obs = scene(sid)
    core = env.env
    req,cap = core._rate_req_mbps,core.backhaul_caps/1e6
    values = []
    encoding = np.eye(len(core.action_names))
    try:
        for _ in range(HORIZON):
            profiles, labels = menu(obs,req,cap,core.action_names)
            action = policy(obs,req,cap,profiles,labels)
            obs = env.step_compact(encoding[action])[0].reshape(30,4,16)
            metrics = core._last_physical_metrics
            r = metrics['rate']/1e6
            if np.any(r@metrics['served_by_ap'] > cap/core.paper_parameters.paper_xi + 1e-8):
                raise ValueError('AP capacity exceeded')
            values.append((r.sum(),np.min(r-req)))
    finally:
        env.close()
    v = np.array(values)
    return float(v[:,0].mean()), bool((v[:,1] >= 0).all())


def calibrate(directory):
    policy = Deployed(directory,k=0)
    low,high = STUDY['validation_scenarios']
    table = []
    details = {}
    for k in REG['validation_nominee_counts']:
        policy.k = k
        outcomes = np.array([validate_run(policy,sid) for sid in range(low,high+1)])
        details[str(k)] = outcomes.tolist()
        rates,passed = outcomes[:,0],outcomes[:,1].astype(bool)
        if k==0:
            base_rates, base_pass = rates,passed
        common = passed & base_pass
        table.append(dict(nominees=k,passing=int(passed.sum()),lost=int((base_pass & ~passed).sum()),
                          common_gain_mbps=float((rates-base_rates)[common].mean()) if common.any() else None))
    viable = [r for r in table if r['lost']==0]
    best = max(viable,key=lambda r:(r['passing'],r['common_gain_mbps'] if r['common_gain_mbps'] is not None else -np.inf,-r['nominees']))
    save_json(directory/'gate.json',dict(**best,table=table,per_scene=details,
             actor_sha256=hash_file(directory/'actor.pt'),protocol_sha256=hash_file(PROTOCOL)))


def mappo_tf_137(): return Deployed(OUTPUT/'transformer_s137')
def mappo_tf_251(): return Deployed(OUTPUT/'transformer_s251')
def mappo_mlp_137(): return Deployed(OUTPUT/'track_mlp_s137')
def mappo_mlp_251(): return Deployed(OUTPUT/'track_mlp_s251')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['train','calibrate'])
    parser.add_argument('--backbone',choices=REG['architectures'],required=True)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--episodes',type=int,default=REG['budget']//HORIZON)
    parser.add_argument('--out',type=Path)
    opts = parser.parse_args()
    output = opts.out or OUTPUT/f'{opts.backbone}_s{opts.seed}'
    if opts.command == 'train':
        train(opts.backbone,opts.seed,output,opts.episodes,torch.device(opts.device))
    else:
        calibrate(output)
