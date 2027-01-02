# SPDX-License-Identifier: Apache-2.0
"""Repeated set dressing must preserve the single-placement geometry."""

import unittest

import numpy as np

from fableframe import Material, merge
from fableframe.geometry import ball, rgb, tube


class InstanceTests(unittest.TestCase):
    def setUp(self):
        self.model = merge(
            [
                ball((0.2, 0.3, 1), (0.32, 0.23, 0.31), "ff6b44", Material.LEAF, n=8),
                tube([(0, 0, 0), (0.2, 0.3, 1)], 0.03, "734018", n=5),
            ]
        )

    def test_exact_placement_order_and_normals_across_chunks(self):
        rng = np.random.default_rng(625)
        count = 1325
        at = rng.uniform(-5, 5, (count, 3))
        rotation = rng.uniform(-180, 180, (count, 3))
        extent = rng.uniform(0.13, 3.8, (count, 3))
        extent[::3, 2] *= -1
        self.assertGreater(len(self.model.vertices) * count, 65536)
        expected = merge(self.model.place(*args) for args in zip(at, rotation, extent, strict=True))
        actual = self.model.instances(at, rotation, extent)
        np.testing.assert_array_equal(actual.vertices, expected.vertices)
        np.testing.assert_array_equal(actual.faces, expected.faces)
        self.assertEqual(actual.vertices.dtype, np.float32)
        self.assertEqual(actual.faces.dtype, np.int32)

    def test_shared_attributes_and_per_copy_tint(self):
        at = [[1, 2, -1], [-4, -3, 3]]
        rot = np.array([43, 24, -65], np.float32)
        original = self.model.vertices.copy()
        for scale in (0.23, (2, 0.5, 1.3)):
            single = merge(self.model.place(p, rot, scale) for p in at)
            all_at_once = self.model.instances(at, rot, scale)
            np.testing.assert_array_equal(all_at_once.vertices, single.vertices)
        result = self.model.instances(at, scale=[[2], [3]], colors=[rgb("abcdef"), rgb("feede4")])
        n = len(original)
        self.assertTrue((result.vertices[:n, 6:9] == rgb("abcdef")).all())
        self.assertTrue((result.vertices[n:, 6:9] == rgb("feede4")).all())
        np.testing.assert_array_equal(
            result.vertices[n:, :6], self.model.place(at[1], scale=3).vertices[:, :6]
        )
        np.testing.assert_array_equal(result.vertices[:n, 9:], original[:, 9:])
        np.testing.assert_array_equal(self.model.vertices, original)

    def test_empty_and_invalid_inputs(self):
        m = self.model.instances(np.empty((0, 3)))
        self.assertEqual(m.vertices.shape, (0, 12))
        self.assertEqual(m.faces.shape, (0, 3))
        for kw in (
            {"at": (0, 1, 2)},
            {"scale": 0},
            {"scale": np.inf},
            {"scale": 1e-49},
            {"rot": (0, 0, np.nan)},
            {"colors": (1, 2)},
            {"colors": (0, np.inf, 1)},
        ):
            with self.assertRaises(ValueError):
                self.model.instances(**{"at": [(0, 0, 0)], **kw})
