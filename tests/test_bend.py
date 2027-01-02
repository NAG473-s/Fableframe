# SPDX-License-Identifier: Apache-2.0
"""Geometric checks for a continuous sleeve around a swinging joint."""

import unittest

import numpy as np

from fableframe.geometry import bend, xyz
from fableframe.skeleton import align


class BendTests(unittest.TestCase):
    def test_sleeve_tracks_the_bones_beyond_the_fold(self):
        a = np.linspace(-np.pi, np.pi, 17)
        z = np.linspace(-0.25, 0.25, 51)[:, None]
        sleeve = xyz(0.055 * np.sin(a), -0.05 * np.cos(a), z)
        flat = sleeve.copy()
        for d in ((1, 0, 0), (0, 7, 0), (0.25, -0.82, 0.54), (0.00001, 0.0, -1), (-1, 0, 1)):
            grid = bend(sleeve, d)
            rotation = align((0, 0, -1), d)
            np.testing.assert_array_equal(grid[-1], flat[-1])
            np.testing.assert_allclose(grid[0], flat[0] @ rotation.T, atol=1e-12)
            np.testing.assert_allclose(grid[:, 0], grid[:, -1], atol=1e-12)
            # Every station advances towards the next on the angle bisector.
            bisector = (0, 0, 1) - np.asarray(d) / np.linalg.norm(d)
            self.assertTrue(np.all(np.diff(grid, axis=0) @ bisector > 0))
        np.testing.assert_array_equal(flat, sleeve)

    def test_fillet_remains_tangent_at_both_joins(self):
        # At 90 degrees the two setback distances are the arc radius.
        # Probe both sides of each join, including a tight inner fold.
        for x in (-0.08, 0, 0.08):
            setback = 0.018 + 0.006 + 0.5 * (x + np.hypot(x, 0.006))
            for z, tangent in ((setback, (0, 0, 1)), (-setback, (-1, 0, 0))):
                p = bend(xyz(x, 0.01, z + np.array([-1e-7, 0, 1e-7])), (1, 0, 0))
                edges = np.diff(p, axis=0)
                axes = edges / np.linalg.norm(edges, axis=1, keepdims=True)
                np.testing.assert_allclose(axes, [tangent, tangent], atol=1e-5)

    def test_identity_scale_and_small_angles(self):
        p = np.array([0.01, -0.045, -0.09])
        straight = bend(p, (0, 0, -20))
        self.assertFalse(np.shares_memory(straight, p))
        np.testing.assert_array_equal(straight, p)
        np.testing.assert_allclose(bend(p, (1e-9, 0, -1)), p, atol=1e-9)
        for k in (1e-280, 1, 1e290):
            np.testing.assert_allclose(bend(p, (k, k, 0)), bend(p, (1, 1, 0)), atol=1e-12)

    def test_validation(self):
        for d in ((0, 0, 0), (0, 0, 1), (np.inf, 0, 1), (0, np.nan, 0), (1, 1)):
            with self.assertRaises(ValueError):
                bend((0, 0, 0), d)
        for v in ((0, 0), [np.nan, 1, 2], [[0, 0, 0, 0]]):
            with self.assertRaises(ValueError):
                bend(v, (1, 0, 0))
        for key in ("span", "clearance"):
            for value in (0, -1, np.inf, np.nan, [1, 2]):
                with self.assertRaises(ValueError):
                    bend((0, 0, 0), (1, 0, 0), **{key: value})
