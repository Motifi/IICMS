"""Simulator-only control variate for decentralized team-rate PPO."""
import copy
import numpy as np


class PairedRollout:
    """Measure the team reward of preselected NC replacements on a matched simulator."""
    def __init__(self, envs, group, steps, seed, update):
        self.reference = copy.deepcopy(envs)
        self.group = group
        self.rng = np.random.default_rng(np.random.SeedSequence([seed, update, 32571]))
        self.workers = len(envs.envs)
        core = envs.envs[0].env
        if core.radio_model != "paper" or core.cluster_policy != "dynamic":
            raise ValueError("Paired rollout requires the instantaneous paper payload model")
        self.nc = core.action_names.index("NC")
        self.credit = np.full((core.agent_num, steps, self.workers, 1), np.nan, dtype=np.float32)

    def reference_step(self, actions):
        other = np.array(actions, copy=True)
        worker = np.arange(self.workers)[:, None]
        focal = self.rng.random(other.shape[:2]).argsort(axis=1)[:, :self.group]
        other[worker,focal] = 0
        other[worker,focal,self.nc] = 1
        _, rewards, done, _ = self.reference.step_compact(other)
        return focal, rewards[:,0,0], done

    def record(self, step, sample, rewards, done):
        focal, comparator, reference_done = sample
        if not np.array_equal(reference_done,done):
            raise RuntimeError("Matched rollout episodes ended at different steps")
        workers = np.arange(self.workers)[:, None]
        self.credit[focal,step,workers,0] = (rewards[:,0,0] - comparator)[:,None]
