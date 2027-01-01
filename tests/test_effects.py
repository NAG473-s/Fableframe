# SPDX-License-Identifier: Apache-2.0
"""Geometry, ballistic motion, focus and energy conservation."""

import unittest
from dataclasses import replace

import numpy as np

from fableframe import Camera, Lighting, Material, merge, render
from fableframe.effects import camera_axes, flight, halos, streaks, trail
from fableframe.geometry import surface


class Effects(unittest.TestCase):
    def test_motion_with_and_without_drag(self):
        times = np.array([0, 0.2, 1, 2.4])
        gravity = (0, 0, -10)
        values = flight([2, 0, 0], [1, 0, 7], times, gravity=gravity)
        np.testing.assert_allclose(values[:, 0], 2 + times)
        np.testing.assert_allclose(values[:, 2], times * (7 - 5 * times))
        tiny = flight([2, 0, 0], [1, 0, 7], times, gravity=gravity, drag=1e-14)
        np.testing.assert_allclose(tiny, values, atol=1e-12)
        slowed = flight([2, 0, 0], [1, 0, 7], times, gravity=gravity, drag=2)
        np.testing.assert_allclose(slowed[:, 0], 2.5 - np.exp(-2 * times) / 2)
        np.testing.assert_allclose(slowed[:, 2], (1 - np.exp(-2 * times)) * 6 - times * 5)

    def test_batched_meshes(self):
        cam = Camera(roll=90)
        right, up = camera_axes(cam)
        np.testing.assert_allclose(right, (0, 0, -1), atol=1e-9)
        np.testing.assert_allclose(up, (1, 0, 0), atol=1e-9)
        p = np.array([[0, 0, 0], [1, 0, 1]])
        q = np.add(p, (0, 0.1, 1))
        color = (0, 2, 0)
        points = halos(cam, p, [0.1, 0.2], color, angle=[0, 0.3])
        self.assertAlmostEqual(float(points.vertices[:, 6:9].max()), 2)
        np.testing.assert_allclose(points.vertices[:, 1], 0)
        for mesh in (points, streaks(cam, p, q, 0.2, color), trail(p, q, color)):
            self.assertTrue(np.all(mesh.vertices[:, 11] == Material.ENERGY))
            self.assertLess(mesh.faces.max(), len(mesh.vertices))
            self.assertGreaterEqual(mesh.faces.min(), 0)
        self.assertFalse(len(halos(cam, [], 0.1, color).vertices))

    def test_focus_follows_the_spark(self):
        # Only the position of the receiving screen changes. A luminous dot
        # on the focal plane should retain the same intensity and sharpness.
        light = Lighting(bloom=0, exposure=1, fog=0, vignette=0)
        cam = Camera((0, -2, 0), (0, 0, 0), 66, focus=2, fstop=0.25)
        dot = halos(cam, (0, 0, 0), 0.021, [1, 0.7, 0], power=1)

        def sample(y, focus):
            panel = surface(
                [[(-9, y, -9), (9, y, -9)], [(-9, y, 9), (9, y, 9)]], (0, 0, 0), Material.UNLIT
            )
            return render(
                merge([dot, panel]),
                replace(cam, focus=focus),
                light,
                (201, 201),
                quality=False,
                linear=True,
            )

        focused = sample(0.1, 2)
        np.testing.assert_array_equal(focused, sample(6, 2))
        self.assertEqual(float(np.sum(sample(-0.2, 2))), 0)
        blurred = sample(6, 8)
        self.assertLess(blurred.max(), focused.max() * 0.4)
        np.testing.assert_allclose(blurred.sum(), focused.sum(), rtol=2e-5)

    def test_invalid_shapes(self):
        p = [(0, 1, 2)]
        with self.assertRaises(ValueError):
            trail(p, p, (1, 0, 0))
        with self.assertRaises(ValueError):
            halos(Camera(), p, -0.5, (1, 0, 0))
        with self.assertRaises(ValueError):
            streaks(Camera(), p, p * 2, 0.5, (1, 0, 0))
        with self.assertRaises(ValueError):
            flight(p, p, 0.1, drag=-1)
