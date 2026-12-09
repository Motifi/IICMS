"""Batched complex128 paper downlink on a Torch CPU or CUDA device."""
import numpy as np
import torch


@torch.inference_mode()
def paper_radio_slots(estimate, actual, mode, serving, protect, capacities,
                     power_w, noise_w, bandwidth_hz, xi, device):
    """Evaluate independent slots. Channels have shape [slot, UE, AP, antenna].

    The schedule and channel draws originate in the NumPy simulator so policy,
    scenario, and RNG streams are independent of the numerical backend.
    """
    batch, users, aps, antennas = estimate.shape
    # Pad only the selected APs, not the whole network, in each SLNR system.
    sizes = serving.sum(axis=2)
    width = int(sizes.max())
    if (sizes == 0).any():
        raise ValueError('Every paper UE requires at least one serving AP')
    cluster = np.zeros((batch, users, width), dtype=np.int64)
    b, u, a = np.nonzero(serving)
    positions = serving.cumsum(axis=2)[b, u, a] - 1
    cluster[b, u, positions] = a
    valid_slots = np.arange(width) < sizes[..., None]
    cluster = torch.as_tensor(cluster, device=device)
    valid = torch.as_tensor(valid_slots, device=device)
    serve = torch.as_tensor(serving, device=device)
    cooperating = torch.as_tensor(serving | protect, device=device)
    h = torch.as_tensor(estimate, dtype=torch.complex128, device=device)
    tx = torch.as_tensor(actual, dtype=torch.complex128, device=device)
    batch_id = torch.arange(batch, device=device)[:, None, None]
    ue_id = torch.arange(users, device=device)

    # Stacked channels at this UE's APs for every potential leakage receiver.
    selected = h.transpose(1, 2)[batch_id, cluster] * valid[..., None, None]
    stacked = selected.transpose(2, 3).reshape(batch, users, users, width * antennas)
    desired = stacked[:, ue_id, ue_id]
    if np.any(mode != 2):
        neighbors = (cooperating.transpose(1, 2)[batch_id, cluster] & valid[..., None]).any(dim=2)
        neighbors[:, ue_id, ue_id] = False
        leaking = stacked * neighbors[..., None]
        gram = leaking.transpose(-2, -1) @ leaking.conj()
        gram.diagonal(dim1=-2, dim2=-1).add_(noise_w)
        slnr = torch.linalg.solve(gram, desired.unsqueeze(-1)).squeeze(-1)
        desired = torch.where(torch.as_tensor(mode != 2, device=device)[..., None], slnr, desired)
    norm = torch.linalg.vector_norm(desired, dim=-1, keepdim=True)
    normalized = desired / torch.where(norm > 0, norm, 1)
    # Padding maps to an unused AP index; it must never overwrite a real AP.
    out_index = torch.where(valid, cluster, aps)[..., None].expand(-1, -1, -1, antennas)
    beams = h.new_zeros((batch, users, aps + 1, antennas))
    beams.scatter_(2, out_index, normalized.reshape(batch, users, width, antennas))
    beams = beams[:, :, :aps]
    shares = power_w / serve.sum(dim=1).clamp_min(1).to(torch.float64)
    block_power = beams.abs().square().sum(dim=-1)
    scales = torch.where(block_power > 0, shares[:, None] / block_power, torch.inf).amin(dim=2)
    beams = beams * torch.where(torch.isfinite(scales), scales, 0).sqrt()[..., None, None]

    fields = tx.permute(0, 2, 1, 3).conj() @ beams.permute(0, 2, 3, 1)
    powers = fields.abs().square()
    ue_power = powers.sum(dim=1)
    signal = ue_power.diagonal(dim1=1, dim2=2)
    interference = (ue_power.sum(dim=2) - signal).clamp_min(0)
    leakage = (powers.sum(dim=3) - powers.diagonal(dim1=2, dim2=3)).clamp_min(0).transpose(1, 2)
    sinr = signal / (interference + noise_w)
    air = bandwidth_hz * torch.log2(1 + sinr)
    served = serve.to(torch.float64)
    offered = (air[:, None] @ served).squeeze(1)
    budget = torch.as_tensor(capacities, dtype=torch.float64, device=device) / xi
    ap_scale = torch.where(offered > 0, budget / offered, 1).clamp_max(1)
    ue_scale = torch.where(serve, ap_scale[:, None], 1).amin(dim=2)
    rates = air * ue_scale
    carried = (rates[:, None] @ served).squeeze(1)
    power = beams.abs().square().sum(dim=(1, 3))
    outputs = (signal, interference, sinr, leakage, air, rates, offered, ap_scale, ue_scale, carried, power)
    # A single readback is sufficient even when the environment needs all diagnostics.
    flat = torch.cat([t.reshape(batch, -1) for t in outputs], dim=1).cpu().numpy()
    splits = np.cumsum([t[0].numel() for t in outputs[:-1]])
    return tuple(a.reshape(t.shape) for a, t in zip(np.split(flat, splits, axis=1), outputs))
