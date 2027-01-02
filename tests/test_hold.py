# SPDX-License-Identifier: Apache-2.0
"""Closed shutters share world-space work while every camera sample stays independent."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from fableframe import Camera, Exposure, Lighting, Material, StackedViews, develop, merge, render
from fableframe.exposure import pixel_pattern
from fableframe.geometry import ball, surface
from fableframe.production import Take
from fableframe.renderer import _hold


class Hold(unittest.TestCase):
    def setUp(self):
        floor = surface(
            [[(-3, -2, -0.5), (3, -2, -0.5)], [(-3, 3, -0.5), (3, 3, -0.5)]],
            "306387",
            Material.WATER,
        )
        self.mesh = merge(
            [
                floor,
                ball((0.2, 0, 0), 0.4, "ce8951", Material.SKIN, n=20),
                ball((-0.3, -0.2, -0.1), 0.3, "719fad", Material.METAL, n=16),
                ball((0.1, -0.4, 0.2), 0.05, "ff8c35", Material.ENERGY, n=8),
            ]
        )
        self.light = Lighting(mist=0.1)
        self.view = self.mesh, Camera((0, -2.35, 0.45), (0, 0, 0), 43), self.light

    def test_linear_sum_matches_repeated_renders(self):
        for size, ss, n, rays, quality in [((54, 80), 1, 5, 6, True), ((45, 37), 2, 4, 0, False)]:
            pattern = [(x / ss, y / ss) for x, y in pixel_pattern(n)]
            expected = sum(
                render(*self.view, size, ss, quality, indirect=rays, jitter=jitter, linear=True)
                for jitter in pattern
            )
            np.testing.assert_array_equal(_hold(*self.view, size, ss, quality, rays, pattern), expected)

    def test_odd_rows_frozen_by_an_edit(self):
        second = (self.mesh, Camera((-1, -2, 0), (0, 0, 0), 40), self.light)
        stack = StackedViews((self.view, second, self.view))
        size = (64, 86)
        spec = SimpleNamespace(scene=lambda t: stack, DURATION=1, scene_time=lambda t: 0.25)
        take = Take(spec, size, 24, draft=True)
        reference = sum(
            stack.sample(size, 1, False, indirect=4, jitter=j, linear=True) for j in pixel_pattern(4)
        )
        with patch("fableframe.exposure._hold", wraps=_hold) as held:
            frame = Exposure(4, 180, 4).integrate(take, 0.5)
            self.assertEqual(held.call_count, 3)
        np.testing.assert_array_equal(frame, develop(reference * 0.25))

    def test_moving_exposure_never_shares_shadows(self):
        history = []

        def scene(t):
            history.append(t)
            return self.mesh.place((t, 0, 0)), *self.view[1:]

        spec = SimpleNamespace(scene=scene, DURATION=1)
        take = Take(spec, (48, 30), 24, draft=True)
        with patch("fableframe.exposure._hold", side_effect=AssertionError):
            Exposure(3, 180, 0).integrate(take, 0.5)
        self.assertEqual(len(set(history)), 3)

    def test_invalid_pattern(self):
        for bad in ([], (0, 0), [(0, -1)], [(np.nan, 0)], [(0, 0)] * 257):
            with self.assertRaises(ValueError):
                _hold(*self.view, (22, 20), 1, False, 0, bad)
