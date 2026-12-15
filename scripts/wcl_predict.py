"""Causal pilot-history prediction at each AP for the matrix peer-CSI protocol."""
from functools import lru_cache

import numpy as np

# Ratios of receiver noise to total variance in a *despread pilot*, not
# individual UE estimation errors. Users reusing a pilot do not give
# independent observations. The floor regularizes the finite-history solve.
NOISE_FRACTIONS = np.array([.001, .003, .01, .03, .1, .25, .5, .8, .97, 1.])


def isotropic(v, carrier, seconds):
    """Angular quadrature for J0. Independent of the simulated scatterers."""
    phase = (2 * np.pi * v * carrier * 1e9 / 299792458.) * np.asarray(seconds)
    # Long banks need finer quadrature to avoid aliasing large phase lags.
    size = max(64, 2 ** int(np.ceil(np.log2(2 * np.max(np.abs(phase)) + 32))))
    angles = np.cos(2 * np.pi * np.arange(size) / size)
    return np.cos(phase[..., None] * angles).mean(-1)


@lru_cache(maxsize=256)
def filters(v, carrier, block, delay, taps, floor):
    """Wiener coefficients for a group with a common Doppler spectrum.

    y/sqrt(sum(beta)+noise) has unit variance. Its autocovariance is
    (1-f)R + fI. Cross covariance with a user's future channel is
    beta/sqrt(sum(beta)+noise) times the shifted correlation vector.
    """
    lags = np.arange(taps)
    corr = isotropic(v, carrier, block * lags)
    shifted = isotropic(v, carrier, delay + block * lags)
    toeplitz = corr[np.abs(lags[:, None] - lags)]
    frac = np.maximum(NOISE_FRACTIONS, floor)[:, None, None]
    covariance = (1. - frac) * toeplitz + frac * np.eye(taps)
    target = np.broadcast_to(shifted[:, None], (len(frac), taps, 1))
    weights = np.linalg.solve(covariance, target)[..., 0]
    return weights.astype(np.float32), weights @ shifted


class PilotHistory:
    """Per-AP causal filter. Only common speed and locally known pilot data enter."""

    def __init__(self, pilots, antennas, aps, block, delay, carrier, taps, floor=.001):
        if taps < 1 or taps > 256 or not 0. < floor <= 1.:
            raise ValueError('Expected 1..256 taps and positive regularization <= 1')
        self.pilots, self.taps, self.floor = pilots, taps, floor
        self.block, self.delay, self.carrier = block, delay, carrier
        # Mirrored ring gives a contiguous most-recent-first view without
        # copying a whole pilot history at every block.
        self.history = np.zeros((2*taps, pilots, aps, antennas), dtype=np.complex64)
        self.start = 0
        self.count = 0
        self.speed = None

    def predict(self, pilots, beta, noise):
        """Use exactly the pilot prefix ending at the current sample.

        Inputs are despread noisy observations [blocks, pilots, APs, antennas]
        and the corresponding per-UE slow gains at pilot time. The return is
        already a forecast for the first data midpoint after each pilot.
        """
        b, users, aps = beta.shape
        if users % self.pilots or pilots.shape != (b, *self.history.shape[1:]):
            raise ValueError('Expected uniform pilot reuse and aligned observations')
        groups = np.arange(users) % self.pilots
        variance = beta.reshape(b, -1, self.pilots, aps).sum(1) + noise
        std = np.sqrt(variance)
        z = (pilots / std[..., None]).astype(np.complex64)
        bins = np.searchsorted((NOISE_FRACTIONS[1:] + NOISE_FRACTIONS[:-1]) * .5, noise / variance)
        pred = np.empty_like(z)
        reduction = np.empty_like(variance)
        for i in range(b):
            self.count = min(self.taps, self.count + 1)
            self.start = (self.start - 1) % self.taps
            self.history[self.start] = self.history[self.start + self.taps] = z[i]
            if self.speed is None:
                # No reported displacement yet. Use only the present observation.
                pred[i] = z[i]
                reduction[i].fill(1.)
                continue
            # Use powers of two during startup to bound the table size.
            n = self.taps if self.count == self.taps else 1 << (self.count.bit_length() - 1)
            bank, gain = filters(self.speed, self.carrier, self.block, self.delay, n, self.floor)
            pred[i] = np.einsum('pat,tpan->pan', bank[bins[i]], self.history[self.start:self.start+n])
            reduction[i] = gain[bins[i]]
        scale = beta / std[:, groups]
        estimate = (scale[..., None] * pred[:, groups]).astype(np.complex64)
        error = np.maximum(beta - scale**2 * reduction[:, groups], 0.)
        return estimate, error


class Forecast:
    """Pilot processor receiving a quantized speed estimate over the downlink."""

    def __init__(self, radio, carrier, taps, floor=.001):
        if (radio.time != 0 or radio.parameters.peer_csi != 'matrix' or not radio.aging
                or radio.parameters.csi_precoder != 'predict'):
            raise ValueError('Start at reset with causal matrix CSI')
        self.predictor = PilotHistory(radio.parameters.pilot_symbols, radio.antennas, len(radio.capacity),
                                      radio.block_s, .5 * radio.data_s, carrier, taps, floor)
        self.speed_update = None
        self.side_bits = 0
        self.correlations = {}

    def announce(self, radio, speed):
        """A new speed estimate costs one 16-byte header plus one octet per AP."""
        if speed is None or self.predictor.speed == speed:
            return
        if self.speed_update is not None or not (0 <= speed <= 63.75 and speed * 4 == int(speed * 4)):
            raise ValueError('Expected a single 8-bit speed update in units of 0.25 m/s')
        bits = np.full_like(radio.capacity, 8 * 17)
        sent = radio.downlink.send(bits, radio.time, radio.time + radio.step_s - radio.latency - radio.processing,
                                   'coordination')
        if not np.isfinite(sent).all():
            raise ValueError('Speed announcement failed')
        self.side_bits += int(bits.sum())
        self.speed_update = (sent.max() + radio.latency + radio.processing, speed)

    def observe(self, time, pilots, beta, noise):
        if self.speed_update is not None and self.speed_update[0] <= time + 1e-12:
            self.predictor.speed = self.speed_update[1]
            self.speed_update = None
            self.correlations.clear()
        return self.predictor.predict(pilots, beta, noise)

    def extrapolate(self, estimate, error, beta_pilot, age):
        # Forecast time is the first midpoint, not the original pilot. Extrapolate
        # a stale report from that midpoint without any newer pilot information.
        extra = age - self.predictor.delay
        if abs(extra) < 1e-9 or self.predictor.speed is None:
            return estimate, error
        if extra < 0:
            raise ValueError('Future transmitted prediction')
        lag = round(extra / self.predictor.block)
        if lag not in self.correlations:
            self.correlations[lag] = float(isotropic(self.predictor.speed, self.predictor.carrier,
                                                     lag * self.predictor.block))
        rho = self.correlations[lag]
        return estimate * rho, error * rho**2 + beta_pilot * (1 - rho**2)


class ReportSpeed:
    """Estimate the common speed using displacement of arrived position reports."""

    def __init__(self):
        self.last = None
        self.speed = None

    def __call__(self, report):
        if self.last is not None:
            t, xy = self.last
            dt = report.measured_at - t
            if dt < 0:
                raise ValueError('Reports out of order')
            if dt > 0:
                v = np.median(np.linalg.norm(report.xy - xy, axis=1)) / dt
                self.speed = float(np.clip(np.rint(4*v), 0, 255) * .25)
        self.last = report.measured_at, report.xy.copy()
        return self.speed
