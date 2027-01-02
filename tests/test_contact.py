# SPDX-License-Identifier: Apache-2.0
"""Contact binding on curved, moving and shared-edge geometry."""

import unittest
from math import inf, nan

import numpy as np

from fableframe import Mesh, SurfacePin, merge
from fableframe.geometry import ball, surface, transform


class SurfacePinTests(unittest.TestCase):
    def setUp(self):
        self.plane = surface([[(0, 0, 0), (1, 0, 0)], [(0, 1, 0), (1, 1, 0)]], "c2d4d8")

    def test_closest_positive_hit_from_either_side(self):
        stack = merge([self.plane.place((0, 0, z)) for z in (-2, 4, 1)])
        for start, direction in ((2, -500), (0, 0.001), (1, 12)):
            pin = SurfacePin.cast(stack, (0.25, 0.61, start), (0, 0, direction))
            self.assertTrue(all(i >= 8 for i in pin.triangle))
            self.assertAlmostEqual(sum(pin.weights), 1)
            np.testing.assert_allclose(pin.point(stack), (0.25, 0.61, 1))

    def test_move_and_bend_after_binding(self):
        pin = SurfacePin.cast(self.plane, (0.1, 0.2, 0.3), (0.2, -0.1, -0.3))
        self.assertEqual(pin.triangle, (0, 1, 2))
        np.testing.assert_allclose(pin.weights, (0.6, 0.3, 0.1))
        m = transform((1, 32, -5), (21, -16, 77), (0.8, 2.4, 0.6))
        bent = self.plane.moved(m)
        bent.vertices[1, 2] += 5
        target = np.add((m @ [0.3, 0.1, 0, 1])[:3], (0, 0, 1.5))
        np.testing.assert_allclose(pin.point(bent), target, atol=1e-6)

    def test_oblique_shared_edge_both_windings_and_vertices(self):
        for coord in (0, 0.25, 0.5, 0.78125, 1):
            target = np.array([coord, 1 - coord, 0])
            axis = np.array([2.5, 7, -1.0])
            for faces in (self.plane.faces, self.plane.faces[:, ::-1]):
                mesh = Mesh(self.plane.vertices, faces)
                pin = SurfacePin.cast(mesh, target - axis, axis)
                np.testing.assert_allclose(pin.point(mesh), target, atol=1e-12)

    def test_reach_uses_euclidean_distance(self):
        eye = (4, 0, 3)
        axis = (-4, 0, -3)
        self.assertIsNone(SurfacePin.cast(self.plane, eye, axis, reach=4.99))
        pin = SurfacePin.cast(self.plane, eye, axis, reach=5)
        np.testing.assert_array_equal(pin.point(self.plane), (0, 0, 0))

    def test_miss_parallel_backwards_and_degenerate(self):
        line = Mesh(self.plane.vertices, np.array([[0, 1, 1]], np.int32))
        for mesh, axis in (
            (self.plane, (0, 0, 1)),
            (self.plane, (0, -1, 0)),
            (self.plane, (2, 0, -1)),
            (line, (0, 0, -1)),
            (merge([]), (0, 0, -1)),
        ):
            self.assertIsNone(SurfacePin.cast(mesh, (0, 0, 1), axis))

    def test_invalid_queries(self):
        for direction in [(1, 2), (0, 0, 0), (0, nan, 0), (inf, 1, 2)]:
            with self.assertRaises(ValueError):
                SurfacePin.cast(self.plane, (0, 0, 1), direction)
        for reach in (-1, nan):
            with self.assertRaises(ValueError):
                SurfacePin.cast(self.plane, (0, 0, 1), (0, 0, -1), reach=reach)
        with self.assertRaises(ValueError):
            SurfacePin.cast(self.plane, (nan, 0, 1), (0, 0, -1))

    def test_very_small_and_large_scales(self):
        for size in (1e-6, 1, 1e5):
            sphere = ball((0, 0, 0), size, "bf4e39", n=24)
            pin = SurfacePin.cast(sphere, (-size * 2, 0, 0), (1, 0, 0))
            np.testing.assert_allclose(pin.point(sphere), (-size, 0, 0), atol=1e-7 * size)
