import unittest

import numpy as np

from envs.paper_downlink import paper_beams
from envs.physical_downlink import Schedule
from scripts.nc_switch_requests import requested_beams


class ReceiverRequestTest(unittest.TestCase):
    def setUp(self):
        self.h = np.array([[[1, 1j], [1, 0]], [[0, 1], [1, 1j]]],
                          dtype=np.complex128)
        self.power = 0.2
        self.noise = 0.01

    def test_no_requests_reproduces_native_precoder(self):
        schedule = Schedule.from_clusters([2, 2], [[0], [1]], 2)
        actual, changed = requested_beams(self.h, schedule, self.power, self.noise)
        self.assertEqual(changed, 0)
        np.testing.assert_array_equal(actual, paper_beams(self.h, schedule, self.power, self.noise))

    def test_explicit_request_reduces_leakage_at_equal_power(self):
        schedule = Schedule.from_clusters([1, 2], [[0, 1], [1]], 2)
        native = paper_beams(self.h, schedule, self.power, self.noise)
        actual, changed = requested_beams(self.h, schedule, self.power, self.noise)
        self.assertEqual(changed, 1)
        victim_channel = self.h[0, 1]
        self.assertLess(abs(np.vdot(victim_channel, actual[1, 1])),
                        abs(np.vdot(victim_channel, native[1, 1])))
        np.testing.assert_array_equal(actual[0], native[0])
        np.testing.assert_array_equal(actual[1, 0], native[1, 0])
        np.testing.assert_allclose((abs(actual) ** 2).sum(axis=(0, 2)),
                                   (abs(native) ** 2).sum(axis=(0, 2)))
