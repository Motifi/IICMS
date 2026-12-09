"""Paper Eqs. (1)-(16): one shared slot, complex precoders and per-AP backhaul."""
from dataclasses import dataclass, fields

import numpy as np

from envs.physical_downlink import downlink_links, unit_vector


@dataclass(frozen=True)
class PaperParameters:
    paper_states: int = 16
    paper_markov_keep: float = 0.9
    paper_csi_age_ms: float = 1.0
    paper_xi: float = 1.0
    paper_radio_device: str = 'numpy'

    @classmethod
    def from_args(cls, args):
        return cls(**{f.name: getattr(args, f.name, f.default) for f in fields(cls)})

    def __post_init__(self):
        if self.paper_radio_device not in ('numpy', 'cpu', 'cuda'):
            raise ValueError('paper_radio_device must be numpy, cpu, or cuda')
        if self.paper_radio_device == 'cuda':
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA was requested for the paper radio but is unavailable')
        if not isinstance(self.paper_states, (int, np.integer)) or self.paper_states < 1:
            raise ValueError('paper_states must be a positive integer')
        if not 0 <= self.paper_markov_keep <= 1:
            raise ValueError('paper_markov_keep must be a probability')
        if not np.isfinite(self.paper_csi_age_ms) or self.paper_csi_age_ms < 0:
            raise ValueError('Invalid CSI age')
        if not np.isfinite(self.paper_xi) or self.paper_xi < 1:
            raise ValueError('The backhaul margin xi must be at least one')


def paper_beams(channel, schedule, power_w, noise_w):
    """Column-vector convention with received field h^H w; preserve each SLNR direction."""
    n_ues, _, antennas = channel.shape
    cooperating = schedule.serving | schedule.protect
    beams = np.zeros_like(channel)
    for ue in range(n_ues):
        aps = np.flatnonzero(schedule.serving[ue])
        desired = channel[ue, aps].reshape(-1)
        if schedule.mode[ue] == 2:
            direction = desired
        else:
            # Eq. (10), extended to the union of cooperating UEs of the JT APs.
            neighbors = cooperating[:, aps].any(axis=1)
            neighbors[ue] = False
            stacked = channel[neighbors][:, aps].reshape(int(neighbors.sum()), len(aps) * antennas)
            gram = stacked.T @ stacked.conj()
            gram.flat[::gram.shape[0] + 1] += noise_w
            direction = np.linalg.solve(gram, desired)
        beams[ue, aps] = unit_vector(direction).reshape(len(aps), antennas)
    # Each AP offers equal shares to its streams. Use one scalar per UE so a
    # stacked JT eigenvector keeps its relative AP amplitudes and phases.
    shares = power_w / np.maximum(schedule.serving.sum(axis=0), 1)
    block_power = (abs(beams) ** 2).sum(axis=2)
    scales = np.divide(shares, block_power, out=np.full_like(block_power, np.inf), where=block_power > 0)
    scales = scales.min(axis=1)
    return beams * np.sqrt(np.where(np.isfinite(scales), scales, 0.0))[:, None, None]


def feasible_rates(air_rates, serving, capacities, xi):
    attempted = air_rates @ serving
    budget = capacities / xi
    ap_factor = np.minimum(1.0, np.divide(budget, attempted, out=np.ones_like(attempted), where=attempted > 0))
    ue_factor = np.where(serving, ap_factor, 1.0).min(axis=1)
    return air_rates * ue_factor, attempted, ap_factor, ue_factor


class PaperDownlink:
    def __init__(self, params, capacities, antennas, speed, rho, bandwidth_hz, power_w,
                 noise_w, step_s, aging, schedule, rng):
        self.params = params
        self.capacity = np.asarray(capacities, dtype=float)
        if np.any(~np.isfinite(self.capacity)) or np.any(self.capacity < 0):
            raise ValueError('Invalid AP capacities')
        self.bandwidth = bandwidth_hz
        self.power = power_w
        self.noise = noise_w
        self.step_s = step_s
        self.time = 0.0
        self.aging = aging
        self.rho = np.clip(np.asarray(rho), -1, 1)
        self.age_s = np.where(np.asarray(speed) > 0, params.paper_csi_age_ms * 1e-3, 0.0)
        if np.any(self.age_s > step_s):
            raise ValueError('Paper CSI age must fit within one slow slot')
        self.schedule = schedule
        self.rng = rng
        shape = (*schedule.serving.shape, params.paper_states, antennas)
        self.codebook = self._gaussian(shape)
        self.state = rng.integers(params.paper_states, size=shape[:2])
        self.rows, self.cols = np.indices(shape[:2])

    def _gaussian(self, shape):
        return (self.rng.normal(size=shape) + 1j * self.rng.normal(size=shape)) / np.sqrt(2.0)

    def channel_pair(self, beta_start, beta_end):
        # Eq. (2): hold with probability p, otherwise resample uniformly on all Z states.
        refresh = self.rng.random(self.state.shape) >= self.params.paper_markov_keep
        proposals = self.rng.integers(self.params.paper_states, size=self.state.shape)
        self.state = np.where(refresh, proposals, self.state)
        g = self.codebook[self.rows, self.cols, self.state]
        innovation = self._gaussian(g.shape)
        rho = self.rho[:, None, None]
        tx_g = rho * g + np.sqrt(np.maximum(1.0 - rho ** 2, 0.0)) * innovation
        beta_tx = beta_start * (beta_end / beta_start) ** (self.age_s[:, None] / self.step_s)
        actual = np.sqrt(beta_tx[..., None]) * tx_g
        estimate = np.sqrt(beta_start[..., None]) * g if self.aging else actual
        return estimate, actual

    @property
    def batch_signature(self):
        return (self.params.paper_radio_device, self.state.shape, self.codebook.shape[-1],
                self.power, self.noise, self.bandwidth, self.params.paper_xi)

    @staticmethod
    def advance_many(radios, schedules, beta_starts, beta_ends):
        """One torch solve for all compatible environments, with independent RNGs."""
        from envs.paper_torch import paper_radio_slots
        first = radios[0]
        pairs = [radio.channel_pair(start, end) for radio, start, end in zip(radios, beta_starts, beta_ends)]
        estimate, actual = map(np.stack, zip(*pairs))
        outputs = paper_radio_slots(estimate, actual, np.stack([s.mode for s in schedules]),
                                    np.stack([s.serving for s in schedules]), np.stack([s.protect for s in schedules]),
                                    np.stack([r.capacity for r in radios]), first.power, first.noise, first.bandwidth,
                                    first.params.paper_xi, first.params.paper_radio_device)
        return [radio._settle(schedule, *values) for radio, schedule, values in zip(radios, schedules, zip(*outputs))]

    def advance(self, schedule, beta_start, beta_end):
        if self.params.paper_radio_device != 'numpy':
            return self.advance_many([self], [schedule], [beta_start], [beta_end])[0]
        estimate, actual = self.channel_pair(beta_start, beta_end)
        beams = paper_beams(estimate, schedule, self.power, self.noise)
        signal, interference, sinr, leakage = downlink_links(actual, beams, self.noise, 'power')
        air = self.bandwidth * np.log2(1 + sinr)
        rates, offered, ap_scale, ue_scale = feasible_rates(air, schedule.serving, self.capacity, self.params.paper_xi)
        carried = rates @ schedule.serving
        power = (abs(beams) ** 2).sum(axis=(0, 2))
        return self._settle(schedule, signal, interference, sinr, leakage, air, rates, offered, ap_scale, ue_scale, carried, power)

    def _settle(self, schedule, signal, interference, sinr, leakage, air, rates, offered, ap_scale, ue_scale, carried, power):
        age = self.age_s * 1000 if self.aging else np.zeros(len(rates))
        self.time += self.step_s
        self.schedule = schedule
        # Compatibility counters for the shared evaluator. Only payload occupies
        # modeled backhaul; there is no queue, control serialization or UL traffic.
        zeros = np.zeros_like(self.capacity)
        capacity_bits = self.capacity / self.params.paper_xi * self.step_s
        modes = np.eye(3)[schedule.mode]
        return {
            'rate': rates, 'rate_bh': rates, 'rate_pre': air, 'signal': signal,
            'interference': interference, 'sinr': sinr, 'ap_interference': leakage,
            'ap_scale': ap_scale, 'backhaul_scale': ue_scale, 'offered_load': offered,
            'effective_load': carried, 'served_by_ap': schedule.serving.copy(),
            'overloaded': offered > self.capacity / self.params.paper_xi,
            'max_ap_power': power, 'ap_power': power, 'ap_streams': schedule.serving.sum(axis=0),
            'applied_mode': schedule.mode.copy(), 'applied_mode_shares': modes,
            'transmitting_mode_shares': modes, 'cb_active_fraction': (schedule.mode == 1).astype(float),
            'rho2': self.rho ** 2 if self.aging else np.ones(len(rates)), 'csi_age_ms': age,
            'csi_age_samples_ms': age, 'report_time': self.time,
            'fronthaul_buffered_before_bits': zeros, 'fronthaul_queue_bits': zeros,
            'fronthaul_queue_ratio': zeros, 'fronthaul_drop_ratio': zeros, 'fronthaul_queue_delay_ms': zeros,
            'fronthaul_current_drop_bits': zeros, 'fronthaul_arrival_bits': carried * self.step_s,
            'fronthaul_served_bits': carried * self.step_s, 'fronthaul_delivered_copies_bits': carried * self.step_s,
            'fronthaul_service_capacity_bits': capacity_bits, 'fronthaul_dl_control_bits': zeros,
            'fronthaul_ul_control_bits': zeros, 'fronthaul_csi_dl_bits': zeros, 'fronthaul_csi_ul_bits': zeros,
            'fronthaul_coordination_bits': zeros, 'fronthaul_telemetry_bits': zeros,
        }

