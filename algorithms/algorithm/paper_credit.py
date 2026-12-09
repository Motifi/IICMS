"""Cross-fitted action-dependent control variate for instantaneous team rewards."""
import torch
from torch.nn import functional as F
from utils.paper_observation import FRAME, FEATURES


def peer_counts(obs, actions, action_count):
    # Agent-major, then time/environment; no focal UE action is an input to its baseline.
    count, steps = actions.shape[:2]
    chosen = F.one_hot(actions[..., 0], action_count).to(obs.dtype).transpose(0, 1)
    primary = obs.reshape(count, steps, -1, FRAME)[:, :, -1, FEATURES].T
    neighbor = (primary[:, :, None] == primary[:, None, :]) & (primary[:, :, None] > 0)
    neighbor = neighbor & ~torch.eye(count, dtype=torch.bool, device=obs.device)
    local = neighbor.to(obs.dtype) @ chosen
    other = chosen.sum(1, keepdim=True) - chosen
    return torch.cat((other, local), dim=-1).transpose(0, 1)


@torch.no_grad()
def crossfit_baseline(features, residual, active, workers):
    """Fit on other independent rollout environments and predict the held-out fold."""
    agents, steps, width = features.shape
    if workers < 2 or steps % workers:
        raise ValueError("Credit estimation requires at least two complete parallel trajectories")
    env_idx = torch.arange(steps, device=features.device) % workers
    prediction = torch.zeros_like(residual)
    identity = torch.eye(width, dtype=torch.float64, device=features.device)
    for fold in (0, 1):
        test = env_idx % 2 == fold
        train = (~test)[None, :].expand(agents, -1) & active[..., 0].bool()
        x = features[train].double()
        if x.shape[0] < 2:
            continue
        y = residual[train].double()
        mean = x.mean(0)
        x = x - mean
        y = y - y.mean()
        # Ridge measured per training sample. Only peer action effects are transferred.
        gram = x.T @ x + (.05 * len(x)) * identity
        weights = torch.linalg.solve(gram, x.T @ y)
        prediction[:, test] = ((features[:, test].double() - mean) @ weights).to(residual.dtype)
    return prediction
