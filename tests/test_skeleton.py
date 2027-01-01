# SPDX-License-Identifier: Apache-2.0
"""Bone length, hierarchy, reachability and binding invariants."""

import unittest

import numpy as np

from fableframe import Joint, Skeleton, human_skeleton
from fableframe.biped import fingers
from fableframe.geometry import ball, transform
from fableframe.skeleton import align, basis


class SkeletonTests(unittest.TestCase):
    def setUp(self):
        self.body = human_skeleton()

    def test_build_and_validate(self):
        self.assertIn("littleTip.L", self.body.index)
        self.assertIn("toe.R", self.body.index)
        with self.assertRaises(ValueError):
            Skeleton([Joint("hip", "no", (0, 0, 0))])
        with self.assertRaises(ValueError):
            human_skeleton(0)
        with self.assertRaises(ValueError):
            Skeleton([Joint("a", None, (0, 0, 0)), Joint("a", "a", (0, 0, 0))])
        with self.assertRaises(ValueError):
            self.body.pose().reach("pelvis", "hip.L", "ankle.L", (0, 0, 0), (0, -1, 0))

    def test_parent_motion_and_grip(self):
        p = self.body.pose()
        np.testing.assert_allclose(p.world[:, :3, 3], self.body.bind, atol=1e-8)
        q = p.point("indexTip.R")
        p.turn("chest", (0, 0, 90))
        self.assertGreater(np.linalg.norm(q - p.point("indexTip.R")), 0.1)
        before = p.point("indexTip.L")
        wrist = p.point("wrist.L")
        fingers(p, "L", 1)
        self.assertGreater(np.linalg.norm(before - p.point("indexTip.L")), 0.09)
        np.testing.assert_allclose(p.point("wrist.L"), wrist)
        self.assertTrue(np.isfinite(p.debug_mesh().vertices).all())

    def test_reach_and_pole(self):
        for pole in (-1, 1):
            p = self.body.pose((3, -1, 2), (0, 0, 67))
            hip = p.point("hip.R")
            target = np.add(hip, (0, 0, -0.5))
            attained = p.reach("hip.R", "knee.R", "ankle.R", target, np.add(hip, (pole, 0, 0)))
            np.testing.assert_allclose(attained, target, atol=1e-6)
            self.assertGreater((p.point("knee.R") - hip)[0] * pole, 0.25)

    def test_unreachable_and_singular_goals(self):
        p = self.body.pose()
        start = p.point("shoulder.R")
        lengths = [np.linalg.norm(self.body.offset[self.body.index[b]]) for b in ("elbow.R", "wrist.R")]
        for distance in (0, 5):
            pos = p.reach("shoulder.R", "elbow.R", "wrist.R", np.add(start, (0, 0, distance)), start)
            self.assertAlmostEqual(
                np.linalg.norm(pos - start), sum(lengths) if distance else abs(lengths[0] - lengths[1])
            )
            self.assertAlmostEqual(np.linalg.norm(pos - p.point("elbow.R")), lengths[1])
            self.assertTrue(np.isfinite(p.world).all())

    def test_orientation(self):
        for axes in (basis((0, -1, 0)), align((0, 1, 0), (0, -1, 0)), basis((1, 0, -2))):
            np.testing.assert_allclose(axes @ axes.T, np.eye(3), atol=1e-8)
            self.assertAlmostEqual(np.linalg.det(axes), 1)
            p = self.body.pose(rot=(0, 0, 42))
            p.orient("wrist.R", axes)
            np.testing.assert_allclose(p.matrix("wrist.R")[:3, :3], axes, atol=1e-6)

    def test_sparse_weights_and_inverse_bind(self):
        mesh = ball((0, 0, 1), 0.15, "ffff88", n=14)
        w = (mesh.vertices[:, 2] > 1).astype(float)
        skin = self.body.skin(mesh, {"root": 1.0, "pelvis": w * 3})
        np.testing.assert_allclose(skin.deform(self.body.pose()).vertices, mesh.vertices, atol=1e-6)
        pose = self.body.pose()
        pose.turn("pelvis", (0, 0, 90))
        result = skin.deform(pose)
        rotated = mesh.moved(transform(rot=(0, 0, 90)))
        expected = mesh.vertices[:, :3] * 0.25 + 0.75 * rotated.vertices[:, :3]
        np.testing.assert_allclose(result.vertices[w == 1, :3], expected[w == 1], atol=1e-6)
        np.testing.assert_allclose(result.vertices[w == 0], mesh.vertices[w == 0], atol=1e-6)
        np.testing.assert_allclose(np.linalg.norm(result.vertices[:, 3:6], axis=1), 1, atol=1e-6)
        with self.assertRaises(ValueError):
            self.body.skin(mesh, {"pelvis": w})
        with self.assertRaises(ValueError):
            skin.deform(human_skeleton().pose())

    def test_dense_and_sparse_influences_keep_zero_weight_gaps(self):
        mesh = ball((0.2, 0.3, 0.7), 0.15, "9183ca", n=24)
        vertices = mesh.vertices.copy()
        mesh_count = len(vertices)
        dense = np.zeros(mesh_count, np.float32)
        dense[3:-3] = 0.25
        dense[5::5] = 0
        sparse = np.zeros_like(dense)
        sparse[::19] = 0.6
        weights = {"root": 1.0, "pelvis": dense, "neck": sparse}
        skin = self.body.skin(mesh, weights)
        pose = self.body.pose().turn("pelvis", (2, 13, -17)).turn("neck", (23, -12, 4))
        result = skin.deform(pose)
        expected = np.zeros((mesh_count, 3))
        for name, strength in weights.items():
            m = pose.deform_matrix(name)
            points = vertices[:, :3] @ m[:3, :3].T + m[:3, 3]
            expected += points * np.asarray(strength).reshape(-1, 1)
        expected /= (1 + dense + sparse)[:, None]
        np.testing.assert_allclose(result.vertices[:, :3], expected, atol=1e-6)
        np.testing.assert_array_equal(mesh.vertices, vertices)
        np.testing.assert_array_equal(result.vertices[:, 6:], vertices[:, 6:])
