import unittest
import numpy as np
from envs.physical_downlink import StreamLayout, downlink_links, sparse_links
from utils.channel_api import DopplerFading


class SparseRadioKernelTests(unittest.TestCase):
    def test_sparse_fields_preserve_dense_interference_and_combining(self):
        rng = np.random.default_rng(87502)
        for ue_count, ap_count in ((1, 3), (7, 9), (30, 30)):
            shape = (ue_count, ap_count, 4)
            channel = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(np.complex64)
            for dtype in (np.complex64, np.complex128):
                for density in (0.0, 0.09, 0.7):
                    serving = rng.random(shape[:2]) < density
                    beams = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(dtype)
                    beams *= serving[..., None]
                    layout = StreamLayout.from_serving(serving)
                    for combining in ('coherent', 'power'):
                        expected = downlink_links(channel, beams, 1e-3, combining)
                        computed = sparse_links(channel, beams, 1e-3, combining, layout)
                        for a, b in zip(expected, computed):
                            np.testing.assert_array_equal(a, b)

    def test_stationary_fading_matches_full_time_grid_and_is_writable(self):
        fading = DopplerFading(np.random.default_rng(87502), (3, 7, 4), np.zeros(3), 1.9)
        times = np.arange(100) * 0.005
        phase = np.exp(2j * np.pi * times[:, None, None] * fading.frequency).astype(np.complex64)
        reference = np.einsum('tkw,kmnw->tkmn', phase, fading.coefficients)
        samples = fading.sample(times)
        np.testing.assert_array_equal(reference, samples)
        samples[0] = 0
        np.testing.assert_array_equal(reference[1:], samples[1:])

