# SPDX-License-Identifier: Apache-2.0
"""Contact binding on curved, moving and shared-edge geometry."""

import unittest
from math import inf, nan

import numpy as np

from fableframe import Mesh, SurfacePin, merge, surface_contact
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

    def test_batch_hits_both_sides_and_keeps_misses_in_order(self):
        stack = merge([self.plane.place((0, 0, z)) for z in (-2, 4, 1)])
        starts = [(0.8, 0.1, 0), (1.1, 0.1, 0), (0.25, 0.25, 4), (0.8, 0.25, -2.01)]
        pins = SurfacePin.cast_many(stack, starts, (0, 0, 2), reach=1)
        self.assertEqual(len(pins), 4)
        self.assertIsNone(pins[1])
        for i, z in [(0, 1), (2, 4), (3, -2)]:
            pin = pins[i]
            self.assertAlmostEqual(sum(pin.weights), 1)
            np.testing.assert_allclose(pin.point(stack), (*starts[i][:2], z), atol=1e-14)
        self.assertEqual(SurfacePin.cast_many(merge([]), starts, (0, 0, 1)), (None,) * 4)
        self.assertFalse(SurfacePin.cast_many(stack, np.empty((0, 3)), (0, 1, 0)))

    def test_batch_oblique_shared_edges_reach_and_ties(self):
        vertices = np.tile(self.plane.vertices, (12, 1))
        faces = np.vstack([self.plane.faces + 4 * i for i in range(12)])
        block = Mesh(vertices, faces)
        axis = np.array([2.5, 7, -1])
        edge = np.linspace(0, 1, 17)
        points = np.column_stack((edge, 1 - edge, np.zeros_like(edge)))
        pins = SurfacePin.cast_many(block, points - axis, axis)
        for pin, target in zip(pins, points, strict=True):
            # Either side of the diagonal owns the point after the shear.
            # Identical copies must always choose the very first layer.
            self.assertLess(max(pin.triangle), 4)
            self.assertEqual(pin.triangle, SurfacePin.cast(block, target - axis, axis).triangle)
            np.testing.assert_allclose(pin.point(block), target, atol=1e-12)
        for pin in SurfacePin.cast_many(block, points, (0, 0, 1), reach=0):
            self.assertEqual(pin.triangle, (0, 1, 2))
        for reach in (4.9999, 5):
            (pin,) = SurfacePin.cast_many(block, [(4, 0, 3)], (-4, 0, -3), reach=reach)
            self.assertEqual(pin is None, reach < 5)

    def test_batch_matches_individual_queries_including_after_deformation(self):
        rng = np.random.default_rng(763)
        for scale in (1e-6, 1.0, 1e5):
            sphere = ball((0, 0, 0), scale, "bf4e39", n=27)
            next_pose = sphere.place((0.2, 0.7, -0.5), (23, -11, 5), (1.4, 0.71, 2))
            starts = rng.standard_normal((83, 3)) * scale
            axes = rng.standard_normal((83, 3)) - starts / scale
            for reach in (1.1 * scale, inf):
                pins = SurfacePin.cast_many(sphere, starts, axes, reach=reach)
                for pin, origin, ray in zip(pins, starts, axes, strict=True):
                    reference = SurfacePin.cast(sphere, origin, ray, reach=reach)
                    if reference is None:
                        self.assertIsNone(pin)
                    else:
                        self.assertEqual(pin.triangle, reference.triangle)
                        np.testing.assert_allclose(pin.point(next_pose), reference.point(next_pose))

    def test_bad_batches_and_degenerate_faces(self):
        for starts, axis, reach in [
            ([(1, 2)], (1, 2, 3), 1),
            ([(1, 2, 3)], [(5, 6, 7), (0, 1, 1)], 1),
            ([(nan, 2, 1)], (1, 0, 0), 1),
            ([(0, 0, 0)], (1, inf, 3), 1),
            ([(0, 0, 0)], (0, 0, 0), 1),
            ([(1, 1, 0)], (0, 1, 1), -0.1),
            ([(1, 1, 0)], (0, 1, 1), nan),
        ]:
            with self.assertRaises(ValueError):
                SurfacePin.cast_many(self.plane, starts, axis, reach=reach)
        bad = Mesh(self.plane.vertices, np.array([[0, 1, 4]], np.int32))
        with self.assertRaises(ValueError):
            SurfacePin.cast_many(bad, [(0, 0, 2)], (0, 0, -1))
        line = Mesh(self.plane.vertices, np.array([[0, 1, 1]], np.int32))
        self.assertEqual(SurfacePin.cast_many(line, [(0, 0, 2)], (0, 0, -1)), (None,))


class SurfaceContactTests(unittest.TestCase):
    def setUp(self):
        self.plane = self.triangle([(0, 0, 0), (1, 0, 0), (0, 1, 0)])

    @staticmethod
    def triangle(points):
        vertices = np.zeros((3, 12))
        vertices[:, :3] = points
        return Mesh(vertices, np.array([[0, 1, 2]], dtype=np.int64))

    def test_interior_and_reversed_order(self):
        other = self.triangle([(0.25, 0.25, -1), (0.25, 0.25, 1), (0.25, 1, 0)])
        for first, second in ((self.plane, other), (other, self.plane)):
            point = surface_contact(first, second)
            np.testing.assert_allclose(point[[0, 2]], [0.25, 0], atol=1e-14)
            self.assertTrue(0.25 <= point[1] <= 0.75)
            self.assertIsNone(surface_contact(first, second.place((0, 0, 2))))

    def test_coplanar_and_parallel(self):
        for points in [
            [(0.1, 0.1, 0), (0.1, 0.2, 0), (0.2, 0.1, 0)],
            [(1, 0, 0), (0.6, 0.4, 0), (1, 1, 0)],
            [(-1, 0, 0), (0, 0, 0), (0, -1, 0)],
            [(-1, 0.5, 0), (0.7, -0.1, 0), (0.4, 1, 0)],
        ]:
            other = self.triangle(points)
            self.assertIsNotNone(surface_contact(self.plane, other))
            self.assertIsNone(surface_contact(self.plane, other.place((0, 0, 0.0001))))
        beyond = self.triangle([(0.6, 0.6, 0), (1, 1, 0), (0.9, 0.6, 0)])
        self.assertIsNone(surface_contact(self.plane, beyond))

    def test_tilted_shared_vertex_and_non_contiguous_inputs(self):
        other = self.triangle([(0.125, 0.375, 0), (1, 2, 1), (0.5, 0, 1)])
        for scale in [1e-6, 1, 1e5]:
            matrix = transform((0.77 * scale, -0.25 * scale, 0.25 * scale), (23, 34, -12), scale)
            a, b = self.plane.moved(matrix), other.moved(matrix)
            a.faces = a.faces[:, ::-1]
            np.testing.assert_allclose(surface_contact(a, b), b.vertices[0, :3], atol=1e-10 * scale)

    def test_curved_surfaces_and_containment(self):
        sphere = ball((0, 0, 0), 1, "00ff88", n=29)
        self.assertIsNone(surface_contact(sphere, sphere.place(scale=0.28)))
        self.assertIsNone(surface_contact(sphere, sphere.place((1.7, 1.7, 0))))
        for x, y, z in [(1.68, 0, 0), (-0.78, 0.44, 0.55), (0, 0, 1.9)]:
            p = surface_contact(sphere, sphere.place((x, y, z)))
            for center in [(0, 0, 0), (x, y, z)]:
                self.assertAlmostEqual(np.linalg.norm(p - center), 1, delta=0.024)

    def test_empty_or_degenerate(self):
        for mesh in (
            merge([]),
            self.triangle([(0, 0, 0)] * 3),
            self.triangle([(0, 0, 0), (0.5, 0, 0), (1, 0, 0)]),
        ):
            self.assertIsNone(surface_contact(self.plane, mesh))
            self.assertIsNone(surface_contact(mesh, self.plane))

    def test_check_bounds_before_entering_native_code(self):
        a, b = self.plane.vertices, self.plane.faces
        for mesh in (
            Mesh(a, np.array([[0, -1, 1]])),
            Mesh(a, np.array([[0, 1, 2**32 + 2]])),
            Mesh(a, b.astype(float)),
            Mesh(a, b[:, 0]),
            Mesh(a[:, :2], b),
            Mesh(a[:, 0], b),
            Mesh(a + nan, b),
            Mesh(a + inf, b),
        ):
            with self.assertRaises(ValueError):
                surface_contact(self.plane, mesh)
