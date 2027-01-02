# SPDX-License-Identifier: Apache-2.0
"""Geometry and shading of non-rigid point maps."""

import unittest

import numpy as np

from fableframe import Material, merge
from fableframe.geometry import ball, normalize, surface, transform, xyz


class DeformationTests(unittest.TestCase):
    def setUp(self):
        self.model = ball((0.2, -0.5, 0), (0.25, 0.6, 0.5), "ee4e18", Material.HAIR, n=14)

    def test_shear_and_reflection_transport_normals_as_inverse_transpose(self):
        for factor in (1, -1):
            matrix = transform((0.25, 0.41, -0.7), (28, 94, 2), (factor * 2.4, 0.19, 0.66))
            matrix[0, 1] += 0.28
            expected = self.model.moved(matrix)
            result = self.model.deformed(lambda p: p @ matrix[:3, :3].T + matrix[:3, 3])
            np.testing.assert_array_equal(result.faces, expected.faces)
            np.testing.assert_allclose(result.vertices[:, :3], expected.vertices[:, :3], atol=2e-7)
            np.testing.assert_allclose(
                result.vertices[:, 3:6], normalize(expected.vertices[:, 3:6]), atol=1e-6
            )
            np.testing.assert_array_equal(result.vertices[:, 6:], expected.vertices[:, 6:])

    def test_quadratic_bend_matches_analytic_shading_including_grid_edges(self):
        x = np.linspace(-1, 1, 7)
        y = x[:, None]
        sheet = surface(xyz(x, y, 0), "14402b")
        initial = sheet.vertices.copy()

        def curve(p):
            x, y, z = p.T
            return xyz(x, y, z + x * x + 0.25 * y * y)

        v = sheet.deformed(curve).vertices
        expected = normalize(xyz(-2 * x, -0.5 * y, 1).reshape(-1, 3))
        np.testing.assert_allclose(v[:, 3:6], expected, atol=1e-6)
        np.testing.assert_array_equal(initial, sheet.vertices)

    def test_mask_and_empty_mesh(self):
        mask = self.model.vertices[:, 0] > 0.3

        def compress(p):
            p[:, 2] *= 0.5
            return p

        result = self.model.deformed(compress, mask=mask)
        np.testing.assert_array_equal(result.vertices[~mask], self.model.vertices[~mask])
        np.testing.assert_array_equal(result.vertices[mask, 2], 0.5 * self.model.vertices[mask, 2])
        empty = merge([]).deformed(compress)
        self.assertEqual(len(empty.vertices), 0)

    def test_failed_map_preserves_source(self):
        original = self.model.vertices.copy()
        for step in (0, np.nan, -1, np.inf, [2]):
            with self.assertRaises(ValueError):
                self.model.deformed(lambda p: p, step=step)
        for mask in ([True], np.zeros(len(original), dtype=int)):
            with self.assertRaises(ValueError):
                self.model.deformed(lambda p: p, mask=mask)
        for bad in (lambda p: p * np.nan, lambda p: p[0], lambda p: p * [1, 0, 1]):
            with self.assertRaises(ValueError):
                self.model.deformed(bad)
        np.testing.assert_array_equal(original, self.model.vertices)

    def test_limit_working_set_without_breaking_vertex_order_or_normals(self):
        points = self.model.vertices
        baseline = points.copy()
        batches = []

        def warp(p):
            batches.append(len(p))
            x, y, z = p.T
            p[:, 2] = z + x * x + 0.125 * x * y
            return p

        mixed = np.ones(len(points), dtype=bool)
        mixed[5:21] = False
        mixed[23::3] = False
        for mask in [None, mixed, ~mixed, np.zeros(len(points), bool)]:
            expected = self.model.deformed(warp, mask=mask)
            for size in (1, 7, 32, len(points) + 1):
                batches.clear()
                result = self.model.deformed(warp, mask=mask, chunk_size=size)
                self.assertEqual(result.vertices.tobytes(), expected.vertices.tobytes())
                self.assertIs(result.faces, self.model.faces)
                self.assertTrue(all(0 < n <= size for n in batches))
                expected_count = len(points) if mask is None else mask.sum()
                self.assertEqual(sum(batches), expected_count * 7)
                np.testing.assert_array_equal(points, baseline)

    def test_reject_invalid_chunks_and_late_errors_without_mutation(self):
        for size in (False, 0, -1, True, 3.7, "1"):
            with self.assertRaises(ValueError):
                self.model.deformed(lambda p: p, chunk_size=size)
        original = self.model.vertices.copy()

        def bad(p):
            if len(p) == 1:
                return p * [1, 0, 1]
            return p

        with self.assertRaises(ValueError):
            self.model.deformed(bad, chunk_size=len(original) - 1)
        np.testing.assert_array_equal(self.model.vertices, original)
