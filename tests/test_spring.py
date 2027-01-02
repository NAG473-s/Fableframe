# SPDX-License-Identifier: Apache-2.0
"""Closed-form follow-through for out-of-order frames."""

import unittest
from math import cos, exp, pi, sin, tau

import numpy as np

from fableframe import SpringTrack


class FollowThrough(unittest.TestCase):
    def test_exact_undamped_ramp_and_release(self):
        spring = SpringTrack((0, 4), (0.25, 4.5), frequency=1, damping=0)
        for t in (0, 0.084, 0.25):
            self.assertAlmostEqual(spring.at(t), 4 + 2 * (t - sin(t * tau) / tau))
            self.assertAlmostEqual(spring.velocity(t), 2 * (1 - cos(t * tau)))
        self.assertAlmostEqual(spring.at(0.5), 4.5 + 2 / tau)
        self.assertAlmostEqual(spring.velocity(0.5), 2)

    def test_critical_damping_tracks_a_moving_target_without_overshoot(self):
        spring = SpringTrack((0, 0), (1, 1), frequency=1 / pi, damping=1)
        for t in (0, 0.13, 0.89, 1):
            self.assertAlmostEqual(spring.at(t), t - 1 + (1 + t) * exp(-2 * t))
            self.assertAlmostEqual(spring.velocity(t), 1 - (1 + 2 * t) * exp(-2 * t))
        self.assertLess(spring.at(1.6), 1)
        self.assertAlmostEqual(spring.at(18), 1)
        self.assertAlmostEqual(spring.velocity(18), 0)

    def test_any_frame_order_and_vector_continuity(self):
        path = ((0, (0.3, -1.5)), (0.267, (1, 3)), (0.96, (-0.2, 0.4)), (1.45, (0, 0.9)))
        spring = SpringTrack(*path, frequency=3.1)
        self.assertEqual(spring.at(-4), path[0][1])
        self.assertEqual(spring.velocity(-4), (0, 0))
        times = np.arange(53) / 24
        forward = [spring.at(t) for t in times]
        np.testing.assert_array_equal(forward[::-1], [spring.at(t) for t in reversed(times)])
        for t, _ in path:
            h = 1e-6
            dx = np.subtract(spring.at(t + h), spring.at(t - h))
            np.testing.assert_allclose(dx / (2 * h), spring.velocity(t), atol=1e-6)
            np.testing.assert_allclose(spring.velocity(t - h), spring.velocity(t + h), atol=0.001)
        np.testing.assert_allclose(spring.at(5), (0, 0.9), atol=1e-10)

    def test_collinear_keys_leave_the_sample_unchanged(self):
        for damping in (0.21, 0.72, 0.999999999, 1):
            base = SpringTrack((-1, 2), (2, 5), frequency=2.2, damping=damping)
            split = SpringTrack((-1, 2), (0, 3), (0.3, 3.3), (2, 5), frequency=2.2, damping=damping)
            for t in np.linspace(-1, 4, 33):
                self.assertAlmostEqual(base.at(t), split.at(t), places=11)
                self.assertAlmostEqual(base.velocity(t), split.velocity(t), places=11)

    def test_single_value_and_invalid_parameters(self):
        spring = SpringTrack((0, (3, 0)), frequency=3)
        self.assertEqual(spring.at(2), (3, 0))
        self.assertEqual(spring.velocity(0.1), (0, 0))
        for keys in [
            (),
            ((0, 1), (0, 2)),
            ((np.inf, 1),),
            ((0, np.nan),),
            ((0, ()),),
            ((0, [[1]]),),
            ((0, (1,)), (1, (0, 1))),
        ]:
            with self.assertRaises(ValueError):
                SpringTrack(*keys, frequency=1)
        for f, d in ((np.inf, 0.5), (0, 0.4), (-1, 1), (1, 1.1), (1, -0.5), (1, np.nan)):
            with self.assertRaises(ValueError):
                SpringTrack((0, 0), frequency=f, damping=d)
        for query in [spring.at, spring.velocity]:
            with self.assertRaises(ValueError):
                query(np.nan)
