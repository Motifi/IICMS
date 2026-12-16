"""Two-timescale downlink with local CB, cluster CSI sharing and finite fronthaul."""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np

from envs.fronthaul import ControlLink, PayloadQueues
from envs.peer_csi import exchange, protection_weights, quantize_iq
from utils.channel_api import DopplerFading


@dataclass(frozen=True)
class PhysicalParameters:
    radio_block_ms: float = 5.0
    pilot_symbols: int = 10
    pilot_symbol_us: float = 35.7
    pilot_power_w: float = 0.1
    noise_figure_db: float = 7.0
    shadow_sigma_db: float = 8.0
    shadow_decorrelation_m: float = 50.0
    fronthaul_latency_ms: float = 0.25
    processing_ms: float = 0.15
    coordination_bytes: int = 64
    telemetry_bytes: int = 128
    traffic_mbps: float = 200.0
    csi_max_age_ms: float = 30.0
    csi_precoder: str = 'predict'
    jt_combining: str = 'coherent'
    ap_phase_std_deg: float = 5.0
    max_ap_streams: int = 4
    downlink_data_fraction: float = 0.75
    rate_mapping: str = 'gap_capped'
    sinr_gap_db: float = 3.0
    max_se_bps_hz: float = 8.0
    peer_csi: str = 'off'
    peer_prefetch_ms: float = 0.
    peer_equal_power: int = 0
    peer_max_protections: int = 2
    initial_singleton_jt: bool = False
    # Zero keeps the original single-instant radio. A positive value uses
    # causal JT bursts with this many Gauss-Legendre integration points.
    jt_burst_samples: int = 0
    fronthaul_buffer_mbit: float | None = None

    @classmethod
    def from_args(cls, args) -> PhysicalParameters:
        return cls(**{field.name: getattr(args, field.name, field.default) for field in fields(cls)})

    def __post_init__(self):
        if self.fronthaul_buffer_mbit is not None and not (
                np.isfinite(self.fronthaul_buffer_mbit) and self.fronthaul_buffer_mbit > 0):
            raise ValueError('Expected a positive fixed buffer per AP')
        if (not isinstance(self.jt_burst_samples, (int, np.integer))
                or isinstance(self.jt_burst_samples, bool) or self.jt_burst_samples not in (0, 1, 2, 4)):
            raise ValueError('Expected 0, 1, 2 or 4 JT samples')
        if self.jt_burst_samples and (self.csi_precoder != 'stale' or
                self.peer_csi != 'matrix' or self.jt_combining != 'coherent'
                or not self.initial_singleton_jt):
            raise ValueError('Burst model requires coherent JT with stale matrix CSI')
        positive = (
            self.radio_block_ms, self.pilot_symbols, self.pilot_symbol_us, self.pilot_power_w,
            self.shadow_decorrelation_m, self.csi_max_age_ms, self.max_se_bps_hz,
        )
        nonnegative = (
            self.shadow_sigma_db, self.fronthaul_latency_ms, self.processing_ms,
            self.coordination_bytes, self.telemetry_bytes, self.traffic_mbps, self.ap_phase_std_deg,
            self.sinr_gap_db, self.peer_prefetch_ms,
        )
        if not all(np.isfinite(value) and value > 0 for value in positive):
            raise ValueError('Radio, pilot, shadow correlation and CSI lifetime parameters must be positive')
        if not all(np.isfinite(value) and value >= 0 for value in nonnegative) or not np.isfinite(self.noise_figure_db):
            raise ValueError('Physical radio and transport parameters must be finite and nonnegative where applicable')
        if self.csi_precoder not in ('stale', 'predict') or self.jt_combining not in ('coherent', 'power'):
            raise ValueError('Unknown CSI precoder or JT combination rule')
        if not isinstance(self.max_ap_streams, (int, np.integer)) or self.max_ap_streams < 1:
            raise ValueError('max_ap_streams must be a positive integer')
        if not 0.0 < self.downlink_data_fraction <= 1.0:
            raise ValueError('downlink_data_fraction must be in (0, 1]')
        if self.rate_mapping not in ('gap_capped', 'shannon'):
            raise ValueError('Unknown link rate mapping')
        if self.peer_csi not in ('off', 'local', 'matrix', 'pilot') or self.peer_equal_power not in (0, 1):
            raise ValueError('Unknown peer CSI or power mode')
        if not isinstance(self.peer_max_protections, (int, np.integer)) or self.peer_max_protections < 1:
            raise ValueError('peer_max_protections must be a positive integer')

    def spectral_efficiency(self, sinr):
        """Information bits per data resource, before the common DL time fraction."""
        if self.rate_mapping == 'shannon':
            return np.log2(1.0 + sinr)
        return np.minimum(self.max_se_bps_hz, np.log2(1.0 + sinr / (10 ** (self.sinr_gap_db / 10))))


@dataclass
class Schedule:
    mode: np.ndarray
    serving: np.ndarray
    protect: np.ndarray

    @property
    def requires_exchange(self):
        """Only JT sets containing multiple sites need a shared snapshot."""
        return (self.mode == 0) & (self.serving.sum(axis=1) > 1)

    @classmethod
    def from_clusters(cls, mode, clusters, ap_count):
        serving = np.zeros((len(mode), ap_count), dtype=bool)
        protect = np.zeros_like(serving)
        for ue, (kind, cluster) in enumerate(zip(mode, clusters)):
            serving[ue, cluster if kind == 0 else cluster[:1]] = True
            if kind == 1:
                protect[ue, cluster[1:]] = True
        return cls(np.asarray(mode).copy(), serving, protect)

    def with_updates(self, requested: Schedule, ready: np.ndarray) -> Schedule:
        return Schedule(
            np.where(ready, requested.mode, self.mode),
            np.where(ready[:, None], requested.serving, self.serving),
            np.where(ready[:, None], requested.protect, self.protect),
        )


def unit_vector(array: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(array, axis=-1, keepdims=True)
    return np.divide(array, norm, out=np.zeros_like(array), where=norm > 0.0)


def admit_streams(serving, eligible, limit, first):
    """Reserve one stream at every serving AP or skip the whole UE for this block."""
    demand = serving & eligible[:, None]
    if np.all(demand.sum(axis=0) <= limit):
        return eligible.copy()
    available = np.full(serving.shape[1], limit)
    admitted = np.zeros_like(eligible)
    candidates = np.flatnonzero(eligible)
    split = np.searchsorted(candidates, first)
    for ue in np.concatenate((candidates[split:], candidates[:split])):
        aps = serving[ue]
        if np.all(available[aps] > 0):
            available -= aps
            admitted[ue] = True
    return admitted


def downlink_beams(
    local_csi: np.ndarray, local_error: np.ndarray, serving: np.ndarray,
    protection: np.ndarray, joint: dict[int, tuple[np.ndarray, np.ndarray]],
    power_w: float, noise_w: float,
) -> np.ndarray:
    """Local MRT/SLNR and joint SLNR, normalized to a shared per-AP budget."""
    antennas = local_csi.shape[-1]
    regularization = noise_w / power_w
    identity = np.eye(antennas, dtype=local_csi.dtype)
    if protection.any():
        leakage = np.einsum('ka,kan,kal->anl', protection, local_csi, local_csi.conj())
        diagonal = regularization + (protection * local_error).sum(axis=0)
        directions = np.linalg.solve(
            leakage + diagonal[:, None, None] * identity,
            local_csi.transpose(1, 2, 0),
        ).transpose(2, 0, 1)
    else:
        directions = local_csi
    beams = unit_vector(directions) * serving[..., None]
    transmitting = serving.any(axis=1)
    for ue, (estimate, error) in joint.items():
        aps = np.flatnonzero(serving[ue])
        stacked = estimate[:, aps].reshape(estimate.shape[0], -1)
        interfered = transmitting.copy()
        interfered[ue] = False
        leakage = stacked[interfered].T @ stacked[interfered].conj()
        leakage.flat[::leakage.shape[0] + 1] += regularization + np.repeat(error[interfered][:, aps].sum(axis=0), antennas)
        joint_direction = np.linalg.solve(leakage, stacked[ue])
        beams[ue, aps] = unit_vector(joint_direction).reshape(-1, antennas)
    demand = np.sum(np.abs(beams) ** 2, axis=(0, 2))
    scale = np.sqrt(np.divide(power_w, demand, out=np.zeros_like(demand), where=demand > 0.0))
    return beams * scale[None, :, None]


def downlink_links(channel: np.ndarray, beams: np.ndarray, noise_w: float, combining: str):
    links = channel.transpose(1, 0, 2).conj() @ beams.transpose(1, 2, 0)
    ap_powers = np.abs(links) ** 2
    powers = np.abs(links.sum(axis=0)) ** 2 if combining == 'coherent' else ap_powers.sum(axis=0)
    desired = np.diag(powers).copy()
    interference = np.maximum(powers.sum(axis=1) - desired, 0.0)
    ap_interference = np.maximum(ap_powers.sum(axis=2).T - np.einsum('akk->ka', ap_powers), 0.0)
    return desired, interference, desired / (interference + noise_w), ap_interference


@dataclass
class StreamLayout:
    """Sparse AP/UE indices reused for identical block schedules."""
    aps: np.ndarray
    ues: np.ndarray
    slots: np.ndarray
    cluster_slots: np.ndarray
    ap_users: np.ndarray
    cluster_width: int

    @classmethod
    def from_serving(cls, serving):
        counts = serving.sum(axis=0)
        width = int(counts.max(initial=0))
        aps, ues = np.nonzero(serving.T)
        offsets = np.cumsum(counts) - counts
        slots = np.arange(len(aps)) - offsets[aps]
        ap_users = np.zeros((serving.shape[1], width), dtype=int)
        ap_users[aps, slots] = ues
        cluster_slots = serving.cumsum(axis=1)[ues, aps] - 1
        return cls(aps, ues, slots, cluster_slots, ap_users, int(serving.sum(axis=1).max(initial=0)))


def sparse_links(channel, beams, noise_w, combining, layout):
    ue_count, ap_count = channel.shape[:2]
    aps, ues = layout.aps, layout.ues
    ap_columns = beams[layout.ap_users, np.arange(ap_count)[:, None]]
    links = channel.transpose(1, 0, 2).conj() @ ap_columns.transpose(0, 2, 1)
    fields = links[aps, :, layout.slots]
    field_powers = np.abs(fields) ** 2
    ap_powers = np.zeros((ap_count, ue_count, ue_count), dtype=field_powers.dtype)
    ap_powers[aps, :, ues] = field_powers
    if combining == 'coherent':
        by_stream = np.zeros((layout.cluster_width, ue_count, ue_count), dtype=fields.dtype)
        by_stream[layout.cluster_slots, :, ues] = fields
        powers = np.abs(by_stream.sum(axis=0)) ** 2
    else:
        powers = ap_powers.sum(axis=0)
    desired = np.diag(powers).copy()
    interference = np.maximum(powers.sum(axis=1) - desired, 0.0)
    ap_interference = np.maximum(ap_powers.sum(axis=2).T - np.einsum('akk->ka', ap_powers), 0.0)
    return desired, interference, desired / (interference + noise_w), ap_interference


@dataclass
class JointCSI:
    sample_time: float
    ready: np.ndarray
    serving: np.ndarray
    estimate: np.ndarray
    error: np.ndarray
    beta: np.ndarray
    edges: np.ndarray | None = None


class PhysicalDownlink:
    """A slow coordination step composed of pilot and downlink data blocks."""

    def __init__(self, parameters, capacities, antennas, speed, carrier, bandwidth, power,
                 step_s, retain_payload, buffer_s, aging, initial_schedule, rng):
        self.parameters = parameters
        self.capacity = np.asarray(capacities, dtype=float).copy()
        if not np.all(np.isfinite(self.capacity) & (self.capacity >= 0.0)) or not np.all(np.isfinite(speed) & (speed >= 0.0)):
            raise ValueError('Backhaul capacities and UE speeds must be finite and nonnegative')
        if not all(np.isfinite(value) and value > 0.0 for value in (antennas, carrier, bandwidth, power, step_s)):
            raise ValueError('Radio dimensions, power, carrier, bandwidth and step durations must be positive')
        if not np.isfinite(buffer_s) or buffer_s < 0.0 or (retain_payload and buffer_s == 0.0):
            raise ValueError('Retaining payload requires a positive buffer duration')
        self.bandwidth = bandwidth
        self.antennas = antennas
        self.power = power
        self.step_s = step_s
        self.aging = aging
        self.noise = 1.380649e-23 * 290.0 * bandwidth * 10.0 ** (parameters.noise_figure_db / 10)
        self.blocks = max(1, int(np.ceil(step_s * 1000 / parameters.radio_block_ms - 1e-10)))
        self.block_s = step_s / self.blocks
        self.pilot_s = parameters.pilot_symbols * parameters.pilot_symbol_us * 1e-6
        self.data_s = self.block_s - self.pilot_s
        if self.data_s <= 0.0:
            raise ValueError('Pilot duration must fit inside a physical radio block')
        self.burst_s = self.data_s * parameters.downlink_data_fraction
        if parameters.jt_burst_samples:
            if not aging:
                raise ValueError('JT bursts require causal pilot estimates')
            self.ready_s = self.data_s - self.burst_s
            nodes, weights = np.polynomial.legendre.leggauss(parameters.jt_burst_samples)
            self.offsets = (nodes + 1.) * self.burst_s / 2.
            self.weights = weights / 2.
        else:
            self.ready_s = self.data_s / 2.
            self.offsets = np.zeros(1)
            self.weights = np.ones(1)
        self.latency = parameters.fronthaul_latency_ms * 1e-3
        self.processing = parameters.processing_ms * 1e-3
        self.max_age = parameters.csi_max_age_ms * 1e-3
        self.time = 0.0
        self.first_ue = 0
        self._correlations = {}
        self.payload_until = 0.0
        self.uplink = ControlLink(self.capacity)
        self.downlink = ControlLink(self.capacity)
        self.schedule = initial_schedule
        self.payload = PayloadQueues(len(speed), self.capacity, buffer_s, retain_payload)
        if parameters.fronthaul_buffer_mbit is not None:
            self.payload.capacity.fill(parameters.fronthaul_buffer_mbit * 1e6)
        self.payload.reconfigure(initial_schedule.serving)
        self.rng = rng
        self.fading = DopplerFading(rng, (len(speed), len(capacities), antennas), speed, carrier)
        self.joint_csi: list[JointCSI] = []
        self.pilot_assignment = np.eye(min(len(speed), parameters.pilot_symbols))[np.arange(len(speed)) % parameters.pilot_symbols]

    def _pilots(self, channel: np.ndarray, beta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        group_count = self.pilot_assignment.shape[1]
        noise_variance = self.noise / (self.parameters.pilot_symbols * self.parameters.pilot_power_w)
        noise_shape = (channel.shape[0], group_count, *channel.shape[2:])
        noise = (self.rng.standard_normal(noise_shape) + 1j * self.rng.standard_normal(noise_shape)) * np.sqrt(noise_variance / 2)
        # Pilot k belongs to group k % group_count. Sum only occupied indices in
        # UE order, keeping the precision of the original float64 assignment.
        pilot_signal = np.zeros(noise_shape, dtype=np.complex128)
        pilot_variance = np.zeros(noise_shape[:-1], dtype=np.float64)
        for first in range(0, channel.shape[1], group_count):
            count = min(group_count, channel.shape[1] - first)
            pilot_signal[:, :count] += channel[:, first:first + count]
            pilot_variance[:, :count] += beta[:, first:first + count]
        pilot_signal += noise
        pilot_variance += noise_variance
        groups = np.argmax(self.pilot_assignment, axis=1)
        weight = beta / pilot_variance[:, groups]
        estimate = (weight[..., None] * pilot_signal[:, groups]).astype(np.complex64)
        if self.parameters.peer_csi == 'pilot':
            # Receivers know the slow gains and the pilot map in this ablation.
            self.peer_estimates = (weight[..., None] * quantize_iq(pilot_signal)[:, groups]).astype(np.complex64)
        elif self.parameters.peer_csi != 'off':
            self.peer_estimates = quantize_iq(estimate)
        return estimate, beta * (1.0 - weight)

    def _predict(self, estimate, error, beta_pilot, age):
        if self.parameters.csi_precoder == 'stale':
            return estimate, error
        if age not in self._correlations:
            rho = self.fading.correlation(np.full((estimate.shape[0], 1), age))
            self._correlations[age] = (rho.astype(np.complex64)[..., None], np.abs(rho) ** 2)
        rho, variance = self._correlations[age]
        mean = estimate * rho
        return mean, variance * error + (1.0 - variance) * beta_pilot

    def _coordination_ready(self, requested: Schedule, end: float) -> np.ndarray:
        old = self.schedule
        changed = (old.serving != requested.serving) | (old.protect != requested.protect)
        changed |= (old.mode != requested.mode)[:, None] & (old.serving | requested.serving | old.protect | requested.protect)
        bits = changed.sum(axis=0) * (8 * self.parameters.coordination_bytes)
        finish = self.downlink.send(bits, self.time, end - self.latency - self.processing, 'coordination')
        return np.where(changed, finish + self.latency + self.processing, self.time).max(axis=1)

    def _send_joint_csi(self, schedule: Schedule, pilot_time, estimate, error, beta) -> None:
        joint = schedule.requires_exchange[:, None] & schedule.serving
        active_aps = joint.any(axis=0)
        if not active_aps.any():
            return
        bits_per_ap = estimate.shape[0] * estimate.shape[-1] * np.dtype(np.complex64).itemsize * 8
        deadline = pilot_time + self.max_age
        uploaded = self.uplink.send(active_aps * bits_per_ap, pilot_time, deadline - self.latency, 'csi')
        cpu_ready = np.where(joint, uploaded[None, :], pilot_time).max(axis=1) + self.latency + self.processing
        eligible = joint & np.isfinite(cpu_ready)[:, None]
        sharing = eligible.T @ eligible
        np.fill_diagonal(sharing, False)
        remote_aps = sharing.sum(axis=0)
        earliest = np.where(eligible, cpu_ready[:, None], pilot_time).max(axis=0)
        downloaded = self.downlink.send(remote_aps * bits_per_ap, earliest, deadline - self.latency, 'csi')
        ready = np.where(joint, downloaded[None, :] + self.latency, pilot_time).max(axis=1)
        ready = np.where(eligible.any(axis=1) & (ready <= deadline), ready, np.inf)
        if np.isfinite(ready).any():
            self.joint_csi.append(JointCSI(pilot_time, ready, joint, estimate, error, beta))

    def _joint_estimates(self, schedule, active, tx, report_count, pilot_time, local_prediction) -> tuple[dict, np.ndarray]:
        selected = {}
        ages = np.zeros(len(active))
        remote = schedule.requires_exchange
        pending = active & remote
        # A one-site JT set solves the same SLNR problem with its local pilot.
        # Its CSI must not depend on which other UEs happen to exchange reports.
        for ue in np.flatnonzero(active & (schedule.mode == 0) & ~remote):
            selected[ue] = local_prediction
            ages[ue] = tx - pilot_time
        for report_index in range(report_count - 1, -1, -1):
            report = self.joint_csi[report_index]
            if not pending.any() or tx - report.sample_time > self.max_age:
                break
            if report.sample_time > tx:
                continue
            same_cluster = np.all(schedule.serving == report.serving, axis=1)
            usable = pending & same_cluster & (report.ready <= tx)
            if usable.any():
                age = tx - report.sample_time
                if report.edges is not None:
                    estimate = self._predict(report.estimate, report.error, report.beta, age) if self.aging else (report.estimate, report.error)
                elif not self.aging or report.sample_time == pilot_time:
                    estimate = local_prediction
                else:
                    estimate = self._predict(report.estimate, report.error, report.beta, age)
                for ue in np.flatnonzero(usable):
                    ages[ue] = age
                    selected[ue] = estimate
                pending[usable] = False
        active[pending] = False
        return selected, ages

    def advance(self, requested: Schedule, beta_before: np.ndarray, beta_after: np.ndarray) -> dict:
        start = self.time
        end = start + self.step_s
        block_starts = start + self.block_s * np.arange(self.blocks)
        pilot_times = block_starts + self.pilot_s
        # Burst processing must finish before the first downlink symbol. The
        # legacy model charges all data at a single midpoint instead.
        burst = self.parameters.jt_burst_samples
        if burst and np.any(requested.mode != 0):
            raise ValueError('The JT burst protocol only accepts JT sets')
        tx_times = pilot_times + self.ready_s
        cutoffs = np.maximum.accumulate(np.r_[self.payload_until, np.maximum(tx_times - self.latency, 0.0)])
        activation = self._coordination_ready(requested, end)
        original = self.schedule
        schedules = []
        previous_ready = None
        for cutoff in cutoffs[:-1]:
            ready = activation <= cutoff + 1e-12
            if previous_ready is None or not np.array_equal(ready, previous_ready):
                current = original.with_updates(requested, ready)
                previous_ready = ready
            schedules.append(current)
        instants = np.r_[pilot_times, (tx_times[:, None] + self.offsets).ravel()]
        fractions = (instants - start) / self.step_s
        beta = beta_before * np.power(beta_after / np.maximum(beta_before, 1e-30), fractions[:, None, None])
        channels = self.fading.sample(instants) * np.sqrt(beta[..., None]).astype(np.float32)
        tx_channel = channels[self.blocks:].reshape(self.blocks, len(self.offsets), *channels.shape[1:])
        residual_phase = self.rng.normal(0.0, np.deg2rad(self.parameters.ap_phase_std_deg), (self.blocks, self.capacity.size))
        tx_channel *= np.exp(1j * residual_phase).astype(np.complex64)[:, None, None, :, None]
        tx_beta = beta[self.blocks:]
        estimate, error = self._pilots(channels[:self.blocks], beta[:self.blocks])
        # Future pilot reports are serialized up front for fronthaul accounting.
        # Only the prefix through this pilot is eligible at the CSI deadline.
        report_limits = []
        peer = self.parameters.peer_csi
        for index, schedule in enumerate(schedules):
            if peer == 'off':
                self._send_joint_csi(schedule, pilot_times[index], estimate[index], error[index], beta[index])
            else:
                shared = exchange(schedule, peer, pilot_times[index], self)
                if shared is not None:
                    jt, ready, edges = shared
                    self.joint_csi.append(JointCSI(pilot_times[index], ready, jt, self.peer_estimates[index],
                                                   error[index], beta[index], edges))
            report_limits.append(len(self.joint_csi))

        control_bits = self.downlink.usage(cutoffs)
        service_bits = np.diff(cutoffs)[:, None] * self.capacity
        payload_bits = np.maximum(service_bits - control_bits, 0.0)
        ue_count, ap_count = requested.serving.shape
        delivered = np.zeros(ue_count)
        air_bits = np.zeros(ue_count)
        signal = np.zeros(ue_count)
        interference = np.zeros(ue_count)
        sinr = np.zeros(ue_count)
        leakage = np.zeros((ue_count, ap_count))
        offered = np.zeros(ap_count)
        sent = np.zeros(ap_count)
        delivered_copies = np.zeros(ap_count)
        ap_streams = np.zeros(ap_count)
        peak_streams = np.zeros(ap_count, dtype=int)
        served_blocks = np.zeros((ue_count, ap_count), dtype=int)
        ap_power = np.zeros(ap_count)
        max_ap_power = np.zeros(ap_count)
        active_cb = np.zeros(ue_count)
        used_modes = np.zeros((ue_count, 3))
        transmitting_modes = np.zeros((ue_count, 3))
        measured_ages = []
        stale_count = no_payload = no_csi = no_stream = 0
        age_sum = np.zeros(ue_count)
        age_count = np.zeros(ue_count)
        previous_discard = self.payload.discarded.copy()
        previous_buffer = self.payload.buffered_by_ap
        traffic = np.full(ue_count, self.parameters.traffic_mbps * 1e6 * self.block_s)
        target = self.parameters.traffic_mbps * 1e3 * self.parameters.peer_prefetch_ms
        cb_requests = cb_ready = 0
        cb_age = 0.
        # Full eligibility and the configured cluster determine an admission order.
        # Reuse only decisions with the exact same order, report readiness and queues' ready mask.
        admissions = {}
        layouts = {}
        self._correlations.clear()
        for index, schedule in enumerate(schedules):
            offered += self.payload.reconfigure(schedule.serving)
            offered_ue = traffic
            if target > 0:
                resident = (self.payload.pending + self.payload.at_radio).max(axis=1)
                offered_ue = np.minimum(traffic, np.maximum(target - resident, 0.))
            block_offered, block_sent = self.payload.send(offered_ue, payload_bits[index])
            offered += block_offered
            sent += block_sent
            active = self.payload.ready_bits() > 1e-9
            if burst:
                no_payload += int((~active).sum())
                waiting = int(active.sum())
            local_age = tx_times[index] - pilot_times[index]
            if self.aging:
                local, local_error = self._predict(estimate[index], error[index], beta[index], local_age)
            else:
                local, local_error = tx_channel[index, 0], np.zeros_like(tx_beta[index])
            joint, age = self._joint_estimates(schedule, active, tx_times[index],
                                               report_limits[index], pilot_times[index], (local, local_error))
            if burst:
                eligible = int(active.sum())
                no_csi += waiting - eligible
            key = (id(schedule), active.tobytes(), self.first_ue)
            if key not in admissions:
                admissions[key] = admit_streams(schedule.serving, active, self.parameters.max_ap_streams, self.first_ue)
            active = admissions[key]
            self.first_ue = (self.first_ue + 1) % ue_count
            joint = {ue: report for ue, report in joint.items() if active[ue]}
            age[schedule.mode != 0] = local_age
            if not self.aging:
                age.fill(0.0)
            if burst:
                no_stream += eligible - int(active.sum())
                stale_count += int(np.count_nonzero(active & (age > self.ready_s + 1e-10)))
                # Time centroid of this held beam, one sample per active UE-block.
                age[active] += self.burst_s / 2.
            measured_ages.extend(age[active].tolist())
            age_sum += np.where(active, age, 0.0)
            age_count += active
            serving = schedule.serving & active[:, None]
            local_transmissions = serving & (schedule.mode != 0)[:, None]
            protection = schedule.protect & active[:, None] & local_transmissions.any(axis=0)
            if peer != 'off' and protection.any():
                protection, requests, ready_count, ages = protection_weights(
                    self, schedule, serving, protection, tx_times[index], report_limits[index], local)
                cb_requests += requests
                cb_ready += ready_count
                cb_age += ages
            beams = downlink_beams(local, local_error, serving, protection, joint, self.power, self.noise)
            if self.parameters.peer_equal_power:
                beams = unit_vector(beams) * np.sqrt(self.power / serving.sum(0).clip(min=1))[None, :, None]
            layout_key = (id(schedule), active.tobytes())
            if layout_key not in layouts:
                layouts[layout_key] = StreamLayout.from_serving(serving)
            # A single beam is held throughout the burst. Average spectral
            # efficiencies after the SINR nonlinearity, before queue clipping.
            block_air = 0.
            for weight, channel in zip(self.weights, tx_channel[index]):
                sig, interf, ratio, leaked = sparse_links(
                    channel, beams, self.noise, self.parameters.jt_combining, layouts[layout_key])
                block_air += (self.bandwidth * self.data_s * self.parameters.downlink_data_fraction
                              * self.parameters.spectral_efficiency(ratio)) * weight
                signal += weight * sig
                interference += weight * interf
                sinr += weight * ratio
                leakage += weight * leaked
            block_delivered = self.payload.deliver(block_air)
            delivered += block_delivered
            delivered_copies += block_delivered @ serving
            air_bits += block_air
            streams = serving.sum(axis=0)
            ap_streams += streams
            peak_streams = np.maximum(peak_streams, streams)
            served_blocks += serving
            block_power = (np.abs(beams) ** 2).sum(axis=(0, 2))
            ap_power += block_power
            max_ap_power = np.maximum(max_ap_power, block_power)
            active_cb += protection.any(axis=1)
            used_modes[np.arange(ue_count), schedule.mode] += 1.0
            transmitting_modes[np.arange(ue_count), schedule.mode] += active

        self.schedule = schedules[-1]
        self.payload_until = cutoffs[-1]
        self.time = end
        telemetry = np.full(ap_count, 8 * self.parameters.telemetry_bytes)
        telemetry[self.capacity <= 0.0] = 0.0
        report_time = self.uplink.send(telemetry, end, end + self.step_s - self.latency, 'telemetry').max() + self.latency
        ul_bits = self.uplink.usage(cutoffs).sum(axis=0)
        step_window = cutoffs[[0, -1]]
        coordination = self.downlink.usage(step_window, 'coordination')[0]
        telemetry_sent = self.uplink.usage(step_window, 'telemetry')[0]
        self.downlink.prune(self.payload_until)
        self.uplink.prune(self.payload_until)
        self.joint_csi = [report for report in self.joint_csi if report.sample_time + self.max_age > tx_times[-1]]
        discarded = self.payload.discarded - previous_discard
        service = service_bits.sum(axis=0)
        waiting = self.payload.buffered_by_ap
        age_per_ue = np.divide(age_sum, age_count, out=np.zeros_like(age_sum), where=age_count > 0)
        rho2 = np.clip(np.abs(self.fading.correlation(age_per_ue[:, None])[:, 0]) ** 2, 0.0, 1.0)
        ap_scale = np.minimum(1.0, np.divide(sent, offered, out=np.ones_like(sent), where=offered > 0))
        rates = delivered / self.step_s
        diagnostics = {}
        if burst:
            diagnostics = dict(older_pilot_blocks=stale_count, inactive_blocks=np.array(
                [no_payload, no_csi, no_stream], dtype=np.int64))
        return {
            **diagnostics,
            'rate': rates, 'rate_bh': rates, 'rate_pre': air_bits / self.step_s,
            'signal': signal / self.blocks, 'interference': interference / self.blocks,
            'sinr': sinr / self.blocks,
            'offered_load': offered / self.step_s, 'effective_load': sent / self.step_s,
            'ap_scale': ap_scale, 'backhaul_scale': np.divide(delivered, air_bits, out=np.ones_like(delivered), where=air_bits > 0),
            'served_by_ap': served_blocks > 0, 'serving_fraction': served_blocks / self.blocks,
            'max_ap_streams': peak_streams, 'overloaded': offered > payload_bits.sum(axis=0) + 1e-6,
            'fronthaul_queue_bits': waiting, 'fronthaul_queue_capacity_bits': self.payload.capacity,
            'fronthaul_queue_ratio': np.divide(waiting, self.payload.capacity, out=np.zeros_like(waiting), where=self.payload.capacity > 0),
            'fronthaul_arrival_bits': offered, 'fronthaul_served_bits': sent,
            'fronthaul_delivered_copies_bits': delivered_copies,
            'fronthaul_current_drop_bits': discarded,
            'fronthaul_buffered_before_bits': previous_buffer,
            'fronthaul_drop_ratio': np.divide(discarded, offered + previous_buffer, out=np.zeros_like(discarded), where=offered + previous_buffer > 0),
            'fronthaul_queue_delay_ms': np.divide(self.payload.pending.sum(axis=0), self.capacity, out=np.zeros_like(waiting), where=self.capacity > 0) * 1000.0,
            'fronthaul_service_capacity_bits': service, 'fronthaul_dl_control_bits': control_bits.sum(axis=0),
            'fronthaul_ul_control_bits': ul_bits, 'fronthaul_ul_service_capacity_bits': service.copy(),
            'fronthaul_coordination_bits': coordination, 'fronthaul_telemetry_bits': telemetry_sent,
            'fronthaul_csi_dl_bits': np.maximum(control_bits.sum(axis=0) - coordination, 0.0),
            'fronthaul_csi_ul_bits': np.maximum(ul_bits - telemetry_sent, 0.0),
            'cb_active_fraction': active_cb / self.blocks, 'ap_streams': ap_streams / self.blocks,
            'peer_cb_requests': cb_requests, 'peer_cb_ready': cb_ready, 'peer_cb_age_sum_ms': 1000 * cb_age,
            'ap_power': ap_power / self.blocks, 'max_ap_power': max_ap_power, 'ap_interference': leakage / self.blocks,
            'applied_mode_shares': used_modes / self.blocks, 'applied_mode': self.schedule.mode.copy(),
            'transmitting_mode_shares': transmitting_modes / self.blocks,
            'csi_age_ms': 1000 * age_per_ue, 'csi_age_samples_ms': 1000 * np.asarray(measured_ages),
            'rho2': rho2 if self.aging else np.ones_like(rho2), 'report_time': report_time,
        }
