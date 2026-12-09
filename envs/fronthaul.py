"""Capacity and payload accounting for AP–CPU links."""

from __future__ import annotations

import numpy as np


class ControlLink:
    """One direction of the fronthaul, with serial control messages per AP."""

    def __init__(self, capacity_bps: np.ndarray):
        self.capacity = np.asarray(capacity_bps, dtype=float)
        self.available = np.zeros_like(self.capacity)
        self.transmissions: list[tuple[str, np.ndarray, np.ndarray]] = []

    def send(self, bits: np.ndarray, earliest: float | np.ndarray, deadline: float, kind: str = 'control') -> np.ndarray:
        bits = np.asarray(bits, dtype=float)
        earliest = np.broadcast_to(earliest, bits.shape)
        start = np.maximum(earliest, self.available)
        duration = np.divide(bits, self.capacity, out=np.full_like(bits, np.inf), where=self.capacity > 0.0)
        finish = start + duration
        accepted = (bits > 0.0) & (finish <= deadline)
        if accepted.any():
            self.available[accepted] = finish[accepted]
            starts = np.where(accepted, start, 0.0)
            ends = np.where(accepted, finish, 0.0)
            self.transmissions.append((kind, starts, ends))
        return np.where(bits <= 0.0, earliest, np.where(accepted, finish, np.inf))

    def usage(self, boundaries: np.ndarray, kind: str | None = None) -> np.ndarray:
        """Control bits sent in each time window, independently for each AP."""
        boundaries = np.asarray(boundaries, dtype=float)
        used = np.zeros((boundaries.size - 1, self.capacity.size))
        selected = [(start, end) for (label, start, end) in self.transmissions if kind is None or label == kind]
        if selected:
            starts, ends = (np.stack(values) for values in zip(*selected))
            before = np.maximum(boundaries[:-1, None, None], starts)
            after = np.minimum(boundaries[1:, None, None], ends)
            used = np.maximum(after - before, 0.0).sum(axis=1) * self.capacity
        return used

    def prune(self, before: float) -> None:
        self.transmissions = [(kind, start, end) for kind, start, end in self.transmissions if np.any(end > before)]


class PayloadQueues:
    """Fluid UE streams whose JT copies carry the same ordered payload prefix."""

    def __init__(self, agents: int, capacity_bps: np.ndarray, buffer_s: float, retain: bool):
        self.capacity = np.asarray(capacity_bps, dtype=float) * buffer_s
        self.retain = retain
        self.serving = np.zeros((agents, self.capacity.size), dtype=bool)
        self.pending = np.zeros(self.serving.shape)
        self.at_radio = np.zeros(self.serving.shape)
        self.discarded = np.zeros_like(self.capacity)

    def reconfigure(self, serving: np.ndarray) -> np.ndarray:
        added = serving & ~self.serving
        removed = self.serving & ~serving
        if not (added.any() or removed.any()):
            return np.zeros_like(self.capacity)
        old_bits = self.pending + self.at_radio
        outstanding = old_bits.max(axis=1)
        self.discarded += (old_bits * removed).sum(axis=0)
        self.pending[removed] = 0.0
        self.at_radio[removed] = 0.0
        # APs that remain in the serving set retain their radio-ready prefix.
        # New APs replay the outstanding sequence from the CPU.
        replay = outstanding[:, None] * added
        offered = replay.sum(axis=0)
        room = np.maximum(self.capacity - self.buffered_by_ap, 0.0)
        ratio = np.divide(room, offered, out=np.ones_like(room), where=offered > 0.0)
        keep = outstanding * np.minimum(1.0, np.where(added, ratio, np.inf).min(axis=1))
        allowed = keep[:, None] * (serving & ~added)
        retained = np.minimum(self.pending + self.at_radio, allowed)
        self.discarded += (self.pending + self.at_radio - retained).sum(axis=0)
        self.at_radio = np.minimum(self.at_radio, retained)
        newly_admitted = keep[:, None] * added
        self.pending = retained - self.at_radio + newly_admitted
        self.discarded += offered - newly_admitted.sum(axis=0)
        self.serving = serving.copy()
        return offered

    @property
    def buffered_by_ap(self) -> np.ndarray:
        return (self.pending + self.at_radio).sum(axis=0)

    def send(self, offered_bits: np.ndarray, service_by_ap: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        offered = offered_bits[:, None] * self.serving
        offered_by_ap = offered.sum(axis=0)
        room = np.maximum(self.capacity - self.buffered_by_ap, 0.0) if self.retain else service_by_ap
        admission = np.divide(room, offered_by_ap, out=np.ones_like(room), where=offered_by_ap > 0.0)
        shared_ratio = np.minimum(1.0, np.where(self.serving, admission, np.inf).min(axis=1))
        admitted = offered * shared_ratio[:, None]
        self.discarded += offered_by_ap - admitted.sum(axis=0)
        self.pending += admitted
        ap_backlog = self.pending.sum(axis=0)
        service_ratio = np.divide(service_by_ap, ap_backlog, out=np.ones_like(ap_backlog), where=ap_backlog > 0.0)
        transmitted = self.pending * np.minimum(1.0, service_ratio)
        self.pending -= transmitted
        self.at_radio += transmitted
        return offered_by_ap, transmitted.sum(axis=0)

    def ready_bits(self) -> np.ndarray:
        ready = np.where(self.serving, self.at_radio, np.inf).min(axis=1)
        return np.where(self.serving.any(axis=1), ready, 0.0)

    def deliver(self, radio_bits: np.ndarray) -> np.ndarray:
        delivered = np.minimum(self.ready_bits(), radio_bits)
        self.at_radio -= delivered[:, None] * self.serving
        if not self.retain:
            self.discarded += self.buffered_by_ap
            self.pending.fill(0.0)
            self.at_radio.fill(0.0)
        return delivered
