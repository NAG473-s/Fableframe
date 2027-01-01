# SPDX-License-Identifier: Apache-2.0
"""Guide continuity, repeatability and skin weights on loose hair."""

import unittest

import numpy as np

from fableframe import Material
from fableframe.geometry import normalize
from fableframe.groom import fibers, frames, lock


class Hair(unittest.TestCase):
    def test_sweep(self):
        curves = np.array([[(0, 0, 0), (0, 0, 1), (1, 0, 2)], [(1, 0, 0), (1, 1, 0), (1, 2, -1)]])
        a, b = frames(curves)
        tangent = normalize(np.gradient(curves, axis=1))
        np.testing.assert_allclose(np.cross(a, b), tangent, atol=1e-6)
        mesh = fibers(curves, [0.2, 0.12, 0], "821f12", sides=6)
        self.assertEqual(len(mesh.faces), 2 * 2 * 6 * 2)
        stations = mesh.vertices.reshape(2, 3, 7, 12)
        np.testing.assert_allclose(stations[:, :, -1, :3], stations[:, :, 0, :3], atol=1e-6)
        np.testing.assert_allclose(stations[:, :, 0, 10], np.tile([0, 0.5, 1], (2, 1)))
        self.assertTrue((mesh.vertices[:, 11] == Material.HAIR).all())
        with self.assertRaises(ValueError):
            frames(np.zeros((1, 2, 3)))
        with self.assertRaises(ValueError):
            fibers(curves, -1, "9c3412")

    def test_seed(self):
        path = [(0, 0, 0), (0.1, 0, 0.4), (0.3, 0.4, 0.7)]
        a, b = (lock(path, 0.03, "dd8866", seed=12) for _ in range(2))
        np.testing.assert_array_equal(a.vertices, b.vertices)
        self.assertFalse(np.array_equal(a.vertices, lock(path, 0.03, "dd8866", seed=2).vertices))
        self.assertTrue(np.isfinite(a.vertices).all())

    def test_roots_stay_fixed(self):
        from examples.test663.hair import beard, crop

        for style, bone in [(beard(), "beardTip"), (crop()[1], "fringeTip")]:
            mesh = next(chunk for chunk in style if bone in [joint for joint, _, _ in chunk.influences])
            pose = mesh.skeleton.pose()
            a = mesh.deform(pose)
            b = mesh.deform(pose.turn(bone, (16, 3, 7)))
            root = a.vertices[:, 10] == 0
            tip = a.vertices[:, 10] == 1
            np.testing.assert_array_equal(a.vertices[root, :3], b.vertices[root, :3])
            self.assertGreater(np.abs(a.vertices[tip, :3] - b.vertices[tip, :3]).max(), 0.004)
