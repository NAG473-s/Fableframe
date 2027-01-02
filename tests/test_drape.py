# SPDX-License-Identifier: Apache-2.0
"""A moving pin under gravity, sampled at arbitrary shutter times."""

import unittest
from math import inf, nan

import numpy as np

from fableframe import RibbonTrack


class RibbonTests(unittest.TestCase):
    def test_constant_length_exact_guide_and_moving_pin(self):
        times = np.arange(121) / 120
        pins = np.column_stack((0.2 * times, np.sin(2 * times), np.zeros_like(times)))
        guide = np.column_stack((-np.sin(times), np.cos(times), np.zeros_like(times)))
        forces = np.column_stack((np.sin(times), 4 * np.cos(times), np.full_like(times, -9.81)))
        track = RibbonTrack(pins, guide, rate=120, length=0.8, links=16, acceleration=forces)
        self.assertEqual(track.duration, 1)
        for t in (0, 0.0007, 0.3881, 0.5, 0.5202, 0.85, 0.99999, 1):
            points = track.at(t)
            self.assertEqual(points.shape, (17, 3))
            self.assertAlmostEqual(points[0, 0], 0.2 * t)
            lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
            np.testing.assert_allclose(lengths, 0.05, rtol=0, atol=1e-14)
            new_pin = (0.03, -0.07, 0.14)
            moved = track.at(t, origin=new_pin)
            np.testing.assert_array_equal(moved[0], new_pin)
            np.testing.assert_allclose(moved - new_pin, points - points[0], atol=1e-14)
        for j in (0, 23, 81, 120):
            a = track.at(j / 120)
            np.testing.assert_allclose(a[0], pins[j], atol=1e-14)
            np.testing.assert_allclose(a[1] - a[0], 0.05 * guide[j], atol=1e-14)

    def test_inertia_recovery_and_damping(self):
        pins = np.zeros((481, 3))
        pins[:, 0] = 0.27 * np.clip((np.arange(len(pins)) - 240) / 48, 0, 1)
        track = RibbonTrack(pins, (0, 1, 0.1), rate=120, length=0.715, bend=0.5, settle=2.2, drag=4.2)

        def tip(t):
            p = track.at(t)
            return p[-1] - p[0]

        self.assertLess(tip(1.0)[2], -0.59)
        self.assertLess(tip(2.39)[0], -0.17)
        self.assertGreater(tip(2.93)[0], 0.028)
        self.assertLess(abs(tip(4.0)[0]), 0.016)
        guided = RibbonTrack(pins, (0, 1, 0.1), rate=120, length=0.715, bend=0)
        self.assertLess(guided.at(1)[-1, 1], tip(1)[1] - 0.05)

    def test_random_access_and_exact_endpoints(self):
        pins = np.array([[0, 0, 1], [0.01, 0.1, 1.2], [0.2, 0.01, 1.05]])
        axis = np.array([3, -4, 0], dtype=float)
        track = RibbonTrack(pins, axis, rate=30, length=0.36, links=7)
        initial = track.at(0)
        last = track.at(track.duration)
        sample = track.at(0.018)
        pins.fill(4)
        axis.fill(0)
        track.at(0.049).fill(5)
        np.testing.assert_array_equal(initial, track.at(-1))
        np.testing.assert_array_equal(last, track.at(6.99))
        np.testing.assert_array_equal(sample, track.at(0.018))
        self.assertFalse(np.allclose(initial[-1], last[-1]))

    def test_single_link_and_static_force_free_strip(self):
        params = {"rate": 30, "length": 0.25, "acceleration": (0, 0, 0), "settle": 0}
        track = RibbonTrack(np.zeros((12, 3)), (0, -3, 0), **params)
        np.testing.assert_allclose(track.at(0.15)[-1], (0, -0.25, 0), atol=1e-12)
        single = RibbonTrack([[0, 0, 0]], (0, 2, 0), **params, links=1)
        np.testing.assert_array_equal(single.at(0.001), [[0, 0, 0], [0, 0.25, 0]])

    def test_spheres_preserve_length_and_keep_the_chain_off_a_moving_shoulder(self):
        times = np.arange(241) / 120
        pins = np.zeros((len(times), 3))
        static = np.array([[0.15, 0, -0.268, 0.163], [-0.215, 0, -0.49, 0.136]])
        moving = np.tile(static, (len(times), 1, 1))
        moving[:, 0, 0] = 0.23 - 0.13 * np.sin(1.7 * times) ** 2

        def motion(spheres):
            return RibbonTrack(
                pins,
                (1, 0, 0),
                rate=120,
                length=0.635,
                drag=4,
                bend=0.38,
                links=22,
                spheres=spheres,
            )

        def gap(track):
            paths = np.array([track.at(t) for t in times])
            np.testing.assert_allclose(
                np.linalg.norm(np.diff(paths, axis=1), axis=-1), 0.635 / 22, atol=1e-14, rtol=0
            )
            distances = np.linalg.norm(paths[:, 2:, None, :] - moving[:, None, :, :3], axis=-1)
            return (distances - moving[:, None, :, 3]).min()

        self.assertLess(gap(motion(None)), -0.1)
        guided = motion(moving)
        before = guided.at(1.381)
        # Allow 5 mm of the proxy's padding for iterative constraint error.
        self.assertGreater(gap(guided), -0.005)
        np.testing.assert_array_equal(before, guided.at(1.381))
        plain = motion(static)
        repeated = motion(np.tile(static, (len(times), 1, 1)))
        for t in (0, 0.137, 1.0, 2):
            np.testing.assert_array_equal(plain.at(t), repeated.at(t))
        self.assertGreater(np.linalg.norm(plain.at(1)[-1] - guided.at(1)[-1]), 0.064)

    def test_centre_hit_and_fixed_guide(self):
        # The free particle starts exactly at the sphere centre.
        track = RibbonTrack(
            [[0, 0, 0]],
            (1, 0, 0),
            rate=60,
            links=3,
            length=0.75,
            settle=0,
            acceleration=(0, 0, 0),
            spheres=[[0.5, 0, 0, 0.08]],
        )
        self.assertTrue(np.all(np.isfinite(track.at(0))))
        np.testing.assert_array_equal(track.at(0)[:2], [[0, 0, 0], [0.25, 0, 0]])

    def test_invalid_inputs(self):
        args = {"rate": 60, "length": 0.71, "guide": (0, 1, 0), "origins": np.zeros((10, 3))}
        for patch in (
            {"rate": 0},
            {"rate": nan},
            {"settle": -1},
            {"settle": nan},
            {"length": -0.1},
            {"length": inf},
            {"drag": -2},
            {"bend": 1.1},
            {"links": 3.5},
            {"iterations": 0},
            {"guide": (0, 0, 0)},
            {"guide": np.ones((7, 3))},
            {"guide": (1, 0, nan)},
            {"origins": np.zeros((0, 3))},
            {"origins": [(1, inf, 3)]},
            {"acceleration": (0, 1)},
            {"acceleration": (1, 0, inf)},
            {"spheres": (0, 0, 0, 1)},
            {"spheres": [[0, 0, 0, -1]]},
            {"spheres": [[0, 0, 0, 0]]},
            {"spheres": [[0, nan, 0, 0.1]]},
            {"spheres": [[0, 1, 0, inf]]},
            {"spheres": np.ones((3, 5))},
            {"spheres": np.ones((9, 2, 4))},
            {"spheres": np.ones((10, 0, 4))},
        ):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                RibbonTrack(**(args | patch))
        track = RibbonTrack(**args)
        with self.assertRaises(ValueError):
            track.at(nan)
        with self.assertRaises(ValueError):
            track.at(0.04, origin=(1, 2))
