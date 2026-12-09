"""Vectorized feed-forward PPO for independently parameterized paper UE policies."""
import numpy as np
import torch
from torch import nn

from utils.util import huber_loss, mse_loss
from utils.paper_observation import FRAME, FEATURES, MAX_AP


class IncompatibleAdamState(ValueError):
    pass


class IndependentAdam:
    """Batch parameter and Adam-state storage during an update, then restore UE-local state."""
    def __init__(self, modules, optimizers):
        self.modules = modules
        self.optimizers = optimizers
        named = [dict(model.named_parameters()) for model in modules]
        self.sources = {name: [d[name] for d in named] for name in named[0]}
        self.params = {name: nn.Parameter(torch.stack(params).detach()) for name, params in self.sources.items()}
        opts = optimizers[0]
        settings = {k:v for k,v in opts.param_groups[0].items() if k != 'params'}
        if settings.get('amsgrad') or any(len(o.param_groups) != 1 or
                {k:v for k,v in o.param_groups[0].items() if k != 'params'} != settings
                for o in optimizers):
            raise IncompatibleAdamState('Paper batching requires matching single-group Adam hyperparameters')
        self.adam = torch.optim.Adam(self.params.values(), **{k:settings[k] for k in opts.defaults})
        for name, p in self.params.items():
            originals = self.sources[name]
            states = [o.state.get(q,{}) for o,q in zip(optimizers, originals)]
            first = states[0]
            if any(bool(state) != bool(first) for state in states):
                raise IncompatibleAdamState('UE Adam states have inconsistent update counts')
            if first:
                steps = torch.stack([state['step'] for state in states])
                if not torch.equal(steps, steps[0].expand_as(steps)):
                    raise IncompatibleAdamState('UE Adam states have inconsistent update counts')
                self.adam.state[p] = {
                    'step': first['step'].clone(),
                    'exp_avg': torch.stack([s['exp_avg'] for s in states]),
                    'exp_avg_sq': torch.stack([s['exp_avg_sq'] for s in states]),
                }

    def forward(self, inputs):
        def evaluate(params, x):
            return torch.func.functional_call(self.modules[0], params, (x,))
        return torch.vmap(evaluate)(self.params, inputs)

    @torch.no_grad()
    def step(self, max_norm):
        grads = [p.grad for p in self.params.values() if p.grad is not None]
        norms = torch.stack([g.flatten(1).norm(dim=1) for g in grads]).norm(dim=0)
        if max_norm is not None:
            scales = (max_norm / (norms + 1e-6)).clamp(max=1)
            for g in grads:
                g.mul_(scales.view(-1,*([1]*(g.ndim-1))))
        self.adam.step()
        self.adam.zero_grad(set_to_none=True)
        return norms

    @torch.no_grad()
    def restore(self):
        for name, packed in self.params.items():
            originals = self.sources[name]
            torch._foreach_copy_(originals, list(packed.unbind()))
            state = self.adam.state.get(packed)
            if state:
                for i,(opt,p) in enumerate(zip(self.optimizers, originals)):
                    # Non-overlapping UE views own their part of the state after the batch ends.
                    opt.state[p] = {'step':state['step'].clone(), 'exp_avg':state['exp_avg'][i],
                                    'exp_avg_sq':state['exp_avg_sq'][i]}
                    p.grad = None


class ForecastReadout(nn.Sequential):
    def forward(self, observations):
        latent = self[0](observations)
        return torch.cat((self[1](latent), self[0].motion_forecast(latent)), -1)


def motion_targets(obs, successor, continuation):
    """Only use the next report for targets. Match IDs and exclude reset transitions."""
    shape = (*obs.shape[:-1], -1, FRAME)
    current = obs.reshape(shape)[..., -1, :]
    following = successor.reshape(shape)[..., -1, :]
    ids = current[..., FEATURES:]
    matches = (ids.unsqueeze(-1) == following[..., None, FEATURES:]) & (ids.unsqueeze(-1) > 0)
    valid = matches.any(-1) & continuation.bool()
    distance = current[..., 1:1+MAX_AP]
    next_distance = (matches * following[..., None, 1:1+MAX_AP]).sum(-1)
    return ((next_distance-distance) * 100).masked_fill(~valid, 0), valid


def train_paper_batch(trainers, buffers, shared_central=False, share_actor=False, peer_baseline=False,
                      motion_aux=0.0, paired_credit=None):
    """Return the usual list of per-UE metrics. Each UE retains its own permutations and moments."""
    first = trainers[0]
    device = first.device
    policies = [tr.policy for tr in trainers]
    acting_policies = policies[:1] if share_actor else policies
    readout = ForecastReadout if motion_aux else nn.Sequential
    actors = IndependentAdam([readout(p.actor.base,p.actor.act.action_out.linear) for p in acting_policies],
                             [p.actor_optimizer for p in acting_policies])
    critics = IndependentAdam([nn.Sequential(p.critic.base.instant,p.critic.v_out) for p in policies],
                              [p.critic_optimizer for p in policies])
    def tensor(arrays):
        return torch.as_tensor(np.stack(arrays),device=device)
    def field(name, last=False):
        a = [getattr(b,name) for b in buffers]
        return tensor([(v[:-1] if last else v).reshape(-1,*v.shape[2:]) for v in a])

    obs = field('obs',True)
    if motion_aux:
        if not share_actor:
            raise ValueError("Motion forecast requires a shared actor")
        def successor_field(name):
            data = [getattr(b, name)[1:] for b in buffers]
            return tensor([v.reshape(-1, *v.shape[2:]) for v in data])
        displacement, observed = motion_targets(obs, successor_field('obs'), successor_field('masks'))
    # The separated runner appends the same joint observation to every UE's buffer.
    # Its critic reads only current equation (19) features. Preserve that projection exactly.
    def current_central(b):
        base = policies[0].critic.base
        return b.share_obs[:-1].reshape(-1,base.agents,base.frames,FRAME)[:,:, -1,:FEATURES].reshape(
            -1,base.agents * FEATURES)
    central = (torch.as_tensor(current_central(buffers[0]),device=device) if shared_central else
               tensor([current_central(b) for b in buffers]))
    pred = field('value_preds',True)
    ret = field('returns',True)
    actions = field('actions').long()
    old_log = field('action_log_probs')
    active = field('active_masks',True)
    agents, steps = ret.shape[:2]
    norm = [tr.value_normalizer for tr in trainers]
    if first._use_valuenorm:
        mean = torch.stack([n.running_mean for n in norm])[:,None,:]
        sq = torch.stack([n.running_mean_sq for n in norm])[:,None,:]
        mass = torch.stack([n.debiasing_term for n in norm]).view(-1,1,1)

        def moments():
            count = mass.clamp_min(norm[0].epsilon)
            mu = mean / count
            return mu,(sq / count - mu.square()).clamp_min(.01).sqrt()

        mu,std = moments()
        raw_pred = pred * std + mu
    else:
        raw_pred = pred
    adv = ret - raw_pred
    if peer_baseline:
        from algorithms.algorithm.paper_credit import crossfit_baseline, peer_counts
        width = policies[0].actor.act.action_out.linear.out_features
        features = peer_counts(obs, actions, width)
        adv = adv - crossfit_baseline(features, adv, active, buffers[0].n_rollout_threads)
    keep = active.bool()
    if paired_credit is not None:
        sampled = torch.as_tensor(paired_credit,device=device).reshape_as(adv)
        keep = keep & sampled.isfinite()
        adv = sampled.nan_to_num()
    count = keep.sum(1,keepdim=True).clamp_min(1)
    avg = adv.masked_fill(~keep,0).sum(1,keepdim=True) / count
    var = (adv-avg).square().masked_fill(~keep,0).sum(1,keepdim=True) / count
    adv = (adv-avg)/(var.sqrt()+1e-5)
    epochs, batches = first.ppo_epoch, first.num_mini_batch
    size = steps // batches
    if not size:
        raise ValueError('PPO requires at least one sample per UE per minibatch')
    # Preserve the original agent-major order of CPU RNG draws even though execution is lockstep.
    order = torch.stack([torch.stack([torch.randperm(steps,device='cpu')[:size*batches]
                                     for _ in range(epochs)]) for _ in buffers]).to(device)
    agent = torch.arange(agents,device=device)[:,None]
    max_norm = first.max_grad_norm if first._use_max_grad_norm else None
    totals = torch.zeros((agents,6),device=device,dtype=torch.float64)
    for epoch in range(epochs):
        for start in range(0,size*batches,size):
            row = (agent, order[:,epoch,start:start+size])
            local_obs = obs[row]
            if share_actor:
                logits = actors.forward(local_obs.flatten(0, 1).unsqueeze(0)).reshape(agents, size, -1)
            else:
                logits = actors.forward(local_obs)
            if motion_aux:
                logits, forecast = logits.split([logits.shape[-1]-MAX_AP, MAX_AP], dim=-1)
                error = torch.nn.functional.smooth_l1_loss(forecast, displacement[row], reduction="none")
                forecast_loss = (error * observed[row]).sum() / observed[row].sum().clamp_min(1)
            logits = logits - logits.logsumexp(-1,keepdim=True)
            logp = logits.gather(-1,actions[row])
            entropy = -(logits.softmax(-1) * logits).sum(-1,keepdim=True)
            ratio = (logp - old_log[row]).exp()
            advantage = adv[row]
            policy = -torch.minimum(ratio*advantage, ratio.clamp(1-first.clip_param,1+first.clip_param)*advantage)
            weight = active[row]
            if first._use_policy_active_masks or paired_credit is not None:
                actor_weight = keep[row] if paired_credit is not None else weight
                denom = actor_weight.sum((1,2)).clamp_min(1)
                policy = (policy*actor_weight).sum((1,2))/denom
                entropy = (entropy*actor_weight).sum((1,2))/denom
            else:
                policy = policy.mean((1,2))
                entropy = entropy.mean((1,2))
            objective = policy - first.entropy_coef * entropy
            objective = objective.mean() if share_actor else objective.sum()
            if motion_aux:
                objective = objective + motion_aux * forecast_loss
            objective.backward()
            actor_norm = actors.step(max_norm).expand(agents)
            value = critics.forward(central[row[1]] if shared_central else central[row])
            target = ret[row]
            if first._use_valuenorm:
                beta = norm[0].beta ** size if norm[0].per_element_update else norm[0].beta
                mean.mul_(beta).add_(target.mean(1,keepdim=True)*(1-beta))
                sq.mul_(beta).add_(target.square().mean(1,keepdim=True)*(1-beta))
                mass.mul_(beta).add_(1-beta)
                mu,std = moments()
                target = (target-mu)/std
            def loss(residual):
                return huber_loss(residual,first.huber_delta) if first._use_huber_loss else mse_loss(residual)
            value_loss = loss(target-value)
            if first._use_clipped_value_loss:
                previous = pred[row]
                clipped = previous + (value-previous).clamp(-first.clip_param,first.clip_param)
                value_loss = torch.maximum(value_loss,loss(target-clipped))
            value_loss = ((value_loss*weight).sum((1,2))/weight.sum((1,2)) if first._use_value_active_masks
                          else value_loss.mean((1,2)))
            (value_loss.sum()*first.value_loss_coef).backward()
            critic_norm = critics.step(max_norm)
            with torch.no_grad():
                totals += torch.stack((value_loss,policy,entropy,actor_norm,critic_norm,ratio.mean((1,2))),dim=1)
    keys = ('value_loss','policy_loss','dist_entropy','actor_grad_norm','critic_grad_norm','ratio')
    report = [dict(zip(keys,row)) for row in (totals/(epochs*batches)).tolist()]
    try:
        actors.restore()
        if share_actor:
            # A single Adam update trains the common actor. Publish an identical
            # snapshot to the existing per-UE collectors and checkpoint writers.
            for policy in policies[1:]:
                policy.actor.load_state_dict(policies[0].actor.state_dict())
                policy.actor_optimizer.load_state_dict(policies[0].actor_optimizer.state_dict())
        critics.restore()
        if first._use_valuenorm:
            torch._foreach_copy_([n.running_mean for n in norm],list(mean[:,0].unbind()))
            torch._foreach_copy_([n.running_mean_sq for n in norm],list(sq[:,0].unbind()))
            torch._foreach_copy_([n.debiasing_term for n in norm],list(mass.flatten().unbind()))
    except torch.cuda.OutOfMemoryError as error:
        raise RuntimeError('PPO state writeback failed; resume the preceding checkpoint') from error
    return report
