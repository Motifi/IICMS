"""The physical peer protocol with optional history and precoding processors."""
import ctypes
import os
from dataclasses import dataclass
from copy import copy, deepcopy

import numpy as np

from scripts.peer_control import Window, baseline
from scripts.peer_study import checked_step
from scripts.wcl_beams import Precoders, PriceUpdate
from scripts.wcl_predict import Forecast, ReportSpeed
from utils.peer_baselines import FIXED, choose_actions


def affinity():
    """Read worker process affinity for the study record. Never reassign other processes."""
    if os.name == 'nt':
        mask, system = ctypes.c_size_t(), ctypes.c_size_t()
        if not ctypes.windll.kernel32.GetProcessAffinityMask(
                ctypes.c_void_p(-1), ctypes.byref(mask), ctypes.byref(system)):
            raise OSError('Cannot read Windows CPU affinity')
        return mask.value
    if hasattr(os, 'sched_getaffinity'):
        return sum(1 << k for k in os.sched_getaffinity(0))
    return None


@dataclass(frozen=True)
class Radio:
    taps: int = 64
    precoder: Precoders = Precoders()
    floor: float = .001


REFERENCE = Precoders('reference', 'equal')
NATIVE = Radio(0, REFERENCE)


class StudyWindow(Window):
    """One 100 ms held mode decision, with ranking refresh at each 10 ms step."""

    def __init__(self, panel, seed, steps, speed, spec, *, compact=True):
        if steps < 10 or steps % 10:
            raise ValueError('Expected complete decision windows')
        super().__init__(panel, seed, steps, speed=speed)
        c = self.c
        self.spec = spec
        self.speed = ReportSpeed()
        self.radio = radio = c._radio
        if spec.taps:
            radio.forecast = Forecast(radio, c.carrier_ghz, spec.taps, spec.floor)
        if spec.precoder != REFERENCE:
            radio.beam_policy = PriceUpdate(spec.precoder)
        if compact:
            # Study actors consume the arrived report, never the legacy Gym
            # observation. Skip only that unused encoding after environment reset.
            zeros = np.zeros((c.agent_num, c.obs_frame_dim), dtype=np.float32)
            c._observe_radio_report = lambda: zeros
        self.qos = 0
        self.transmitted = np.zeros(3)
        self.copies = 0.
        self.air = 0.
        self.first = self.geo.copy()
        for array in (c.users_xy, c.mu, c._waypoints, c._rate_req_mbps):
            self.first.update(array.tobytes())

    def fork(self):
        """Offline twin before a training intervention, including queues and RNG."""
        twin = copy(self)
        twin.env = deepcopy(self.env)
        twin.c = twin.env.env
        twin.radio = twin.c._radio
        twin.geo = self.geo.copy()
        twin.first = self.first.copy()
        twin.speed = deepcopy(self.speed)
        twin.peaks = self.peaks.copy()
        twin.transmitted = self.transmitted.copy()
        return twin

    @property
    def side_bits(self):
        r = self.radio
        return ((r.forecast.side_bits if r.forecast else 0) +
                (r.beam_policy.bits if r.beam_policy else 0))

    def step(self, action):
        if self.t + 10 > self.cfg['objective_horizon']:
            raise ValueError('Window exceeds horizon')
        if (action.shape != (30,) or action.dtype.kind not in 'iu' or action.min() < 0 or action.max() > 8):
            raise ValueError('Invalid coordination action')
        c, radio = self.c, self.radio
        report = c._radio_report
        if report.ready_at > radio.time + 1e-12:
            raise ValueError('Unavailable observation')
        if radio.forecast:
            radio.forecast.announce(radio, self.speed(report))
        if radio.beam_policy:
            radio.beam_policy.announce(radio, report)
        rate, loads = np.zeros(30), np.zeros(4)
        for _ in range(10):
            m = checked_step(self.env, action, self.eye, self.peaks)
            self.geo.update(c.users_xy.tobytes() + c.mu.tobytes())
            r = m['rate'] / 1e6
            rate += r
            self.qos += np.count_nonzero(r >= c._rate_req_mbps)
            self.transmitted += m['transmitting_mode_shares'].sum(0)
            self.copies += m['fronthaul_delivered_copies_bits'].sum()
            self.air += m['rate_pre'].sum() * c.slot_dt
            loads += [m[k].sum() for k in ('fronthaul_served_bits', 'fronthaul_dl_control_bits',
                                          'fronthaul_ul_control_bits', 'fronthaul_current_drop_bits')]
            self.t += 1
        return rate / 10, loads / (10 * c.slot_dt * 1e6)


def rule(c, name):
    return choose_actions(c, name) if name in FIXED else baseline(c, name)
