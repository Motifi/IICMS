from __future__ import annotations
import os, json, math
from dataclasses import dataclass, asdict
from typing import Tuple, Dict, Any, Optional
import numpy as np

@dataclass
class ChannelConfig:
    M: int = 30
    N: int = 30
    map_size: float = 1000.0
    ap_min_distance: float = 0.0
    backhaul_cap_range: Tuple[float, float] = (400000000.0, 500000000.0)
    seed: int = 2

def _rng(seed: int):
    return np.random.default_rng(seed)

def _poisson_hardcore_aps(rng, N, L, dmin):
    if dmin <= 0:
        return rng.random((N, 2)) * L
    pts = []
    max_tries = 100000
    while len(pts) < N and max_tries > 0:
        max_tries -= 1
        p = rng.random(2) * L
        if all((np.linalg.norm(p - q) >= dmin for q in pts)):
            pts.append(p)
    if len(pts) < N:
        return rng.random((N, 2)) * L
    return np.array(pts)

def _shadow_and_pathloss(rng, dist):
    (M, N) = dist.shape
    a = rng.random((1, N))
    b = rng.random((1, M))
    delta = rng.random()
    theta = np.zeros((M, N))
    for i in range(M):
        for j in range(N):
            theta[i, j] = math.sqrt(delta) * a[0, j] + math.sqrt(1 - delta) * b[0, i]
    f = 1.9 * 10 ** 3
    (h_ap, h_u) = (15, 1.65)
    L = 46.3 + 33.9 * np.log10(f) - 13.82 * np.log10(h_ap) - (1.11 * np.log10(f) - 0.7) * h_u + 1.56 * np.log10(f) - 0.8
    (d0, d1) = (10.0, 50.0)
    mu_db = np.zeros_like(dist)
    for i in range(M):
        for j in range(N):
            d = dist[i, j]
            if d > d1:
                mu_db[i, j] = -L - 35 * np.log10(d / 1000.0) + theta[i, j]
            elif d0 <= d <= d1:
                mu_db[i, j] = -L - 10 * np.log10(d1 ** 1.5 * d / 1000.0 ** 2)
            else:
                mu_db[i, j] = -L - 10 * np.log10(d1 ** 1.5 * d0 ** 2)
    return 10 ** (mu_db / 10.0)

def generate_channel(cfg: ChannelConfig) -> Dict[str, Any]:
    rng = _rng(cfg.seed)
    users = rng.random((cfg.M, 2)) * cfg.map_size
    aps = _poisson_hardcore_aps(rng, cfg.N, cfg.map_size, cfg.ap_min_distance)
    caps = rng.uniform(cfg.backhaul_cap_range[0], cfg.backhaul_cap_range[1], size=cfg.N)
    dist = np.sqrt(((users[:, None, :] - aps[None, :, :]) ** 2).sum(axis=2))
    mu = _shadow_and_pathloss(rng, dist)
    return {'M': cfg.M, 'N': cfg.N, 'map_size': cfg.map_size, 'ap_min_distance': cfg.ap_min_distance, 'seed': cfg.seed, 'users': users, 'aps': aps, 'caps': caps, 'mu': mu}


def three_slope_gain(distance_m: np.ndarray, carrier_ghz: float) -> np.ndarray:
    """Continuous COST-Hata power gain with 10 m and 50 m breakpoints."""
    frequency = np.log10(carrier_ghz * 1000.0)
    loss_constant = 46.3 + 33.9 * frequency - 13.82 * np.log10(15.0) - (1.11 * frequency - 0.7) * 1.65 + 1.56 * frequency - 0.8
    distance_km = np.maximum(np.asarray(distance_m) / 1000.0, 0.01)
    far = 35.0 * np.log10(distance_km)
    near = 15.0 * np.log10(0.05) + 20.0 * np.log10(distance_km)
    return np.power(10.0, (-loss_constant - np.where(distance_km > 0.05, far, near)) / 10.0)


class SpatialShadow:
    """A stationary per-AP Gaussian shadow field over UE coordinates."""

    def __init__(self, rng, aps: int, sigma_db: float, decorrelation_m: float):
        waves = 32
        self.frequencies = rng.normal(size=(2, waves)) * np.sqrt(2 * np.log(2)) / decorrelation_m
        self.cos_weights = rng.normal(size=(waves, aps)) * sigma_db / np.sqrt(waves)
        self.sin_weights = rng.normal(size=(waves, aps)) * sigma_db / np.sqrt(waves)

    def gain(self, users_xy: np.ndarray) -> np.ndarray:
        phase = users_xy @ self.frequencies
        shadow_db = np.cos(phase) @ self.cos_weights + np.sin(phase) @ self.sin_weights
        return np.power(10.0, shadow_db / 10.0)


class DopplerFading:
    """Continuous Gaussian fading with a sampled isotropic Doppler spectrum."""

    def __init__(self, rng, shape: tuple[int, int, int], speed: np.ndarray, carrier_ghz: float, waves: int = 24):
        angles = rng.uniform(0.0, 2 * np.pi, (shape[0], 1)) + 2 * np.pi * np.arange(waves) / waves
        self.doppler = carrier_ghz * 1e9 * np.asarray(speed) / 299792458.0
        self.frequency = self.doppler[:, None] * np.cos(angles)
        self.coefficients = (
            (rng.normal(size=(*shape, waves)) + 1j * rng.normal(size=(*shape, waves))) / np.sqrt(2 * waves)
        ).astype(np.complex64)

    def sample(self, times: np.ndarray) -> np.ndarray:
        phase = np.exp(2j * np.pi * np.asarray(times)[:, None, None] * self.frequency).astype(np.complex64)
        if len(times) and not self.frequency.any():
            # Zero Doppler gives the same field at all requested times.
            sample = np.einsum('tkw,kmnw->tkmn', phase[:1], self.coefficients)
            return np.broadcast_to(sample, (len(times), *sample.shape[1:])).copy()
        return np.einsum('tkw,kmnw->tkmn', phase, self.coefficients)

    def correlation(self, ages_s: np.ndarray) -> np.ndarray:
        """Link-wise correlation for this same discrete Doppler spectrum."""
        phase = np.exp(2j * np.pi * np.asarray(ages_s)[..., None] * self.frequency[:, None, :])
        return phase.mean(axis=-1)


def save_channel(scn: Dict[str, Any], path: str) -> str:
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    np.savez_compressed(path, **scn)
    return path

def load_channel(path: str) -> Dict[str, Any]:
    data = np.load(path, allow_pickle=True)
    out = {k: data[k] for k in data.files}
    if 'users' not in out and path.endswith('.json'):
        with open(path, 'r', encoding='utf-8') as f:
            j = json.load(f)
        for (k, v) in j.items():
            out[k] = np.array(v) if isinstance(v, list) else v
    return out
