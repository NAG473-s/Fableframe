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

    def test_independent_digit_curls(self):
        for sign in ("L", "R"):
            suffix = "." + sign
            plain = fingers(self.body.pose(), sign, 0.12, 0.5, 0.73)
            closed = fingers(self.body.pose(), sign, 0.94, 0.5, 0.73)
            pinching = fingers(
                self.body.pose(), sign, 0.12, 0.5, 0.73, curls={"thumb": 0.94, "index": 0.94}
            )
            for name in self.body.index:
                bent = name.endswith(suffix) and name.startswith(("thumb", "index"))
                expect = closed if bent else plain
                np.testing.assert_array_equal(pinching.matrix(name), expect.matrix(name))
            before = pinching.world.copy()
            for invalid in ({"toe": 0.5}, {"index": -1}, {"thumb": np.nan}, {"ring": 1.1}):
                with self.assertRaises(ValueError):
                    fingers(pinching, sign, 0.5, curls=invalid)
                np.testing.assert_array_equal(pinching.world, before)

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

    def test_swivel_follows_the_right_hand_rule_and_preserves_a_grip(self):
        names = ("shoulder", "elbow", "wrist")
        arm = Skeleton(
            (
                Joint("root", None, (0, 0, 0)),
                Joint("shoulder", "root", (0, 0, 0)),
                Joint("elbow", "shoulder", (1, 0, 1)),
                Joint("wrist", "elbow", (0, 0, 2)),
                Joint("grip", "wrist", (0.25, 0.1, 2.3)),
            )
        )
        p = arm.pose(at=(1, 2, 0), rot=(30, -20, 72)).turn("wrist", (44, 12, 27))
        original = p.world.copy()
        self.assertIs(p.swivel(*names, 90), p)
        np.testing.assert_allclose(p.point("elbow"), p.point("root", (0, 1, 1)), atol=1e-12)
        np.testing.assert_allclose(p.world[3:], original[3:], atol=1e-12)
        p.swivel(*names, -90)
        np.testing.assert_allclose(p.world, original, atol=1e-12)
        current = p.local.copy()
        p.swivel(*names, 720)
        np.testing.assert_array_equal(p.local, current)

    def test_knee_swivel_after_ik_keeps_the_sole_planted(self):
        p = self.body.pose(rot=(5, -12, 29))
        names = ("hip.L", "knee.L", "ankle.L")
        hip = p.point("hip.L")
        p.reach(*names, np.add(hip, (0.02, -0.08, -0.62)), np.add(hip, (0, -1, 0)))
        p.orient("ankle.L", np.eye(3))
        knee = p.point("knee.L")
        hinge = p.local[self.body.index["knee.L"]].copy()
        toe = p.matrix("toe.L")
        for angle in (-14, 33, -8):
            p.swivel(*names, angle)
            np.testing.assert_allclose(p.point("hip.L"), hip, atol=1e-12)
            np.testing.assert_array_equal(p.local[self.body.index["knee.L"]], hinge)
            np.testing.assert_allclose(p.matrix("toe.L"), toe, atol=1e-12)
            self.assertGreater(np.linalg.norm(p.point("knee.L") - knee), 0.01)

    def test_invalid_swivels_preserve_the_pose(self):
        names = ("a", "b", "c")
        for end in [(0, 0, 2), (0, 0, 0)]:
            p = Skeleton(
                [Joint("a", None, (0, 0, 0)), Joint("b", "a", (0, 0, 1)), Joint("c", "b", end)]
            ).pose()
            before = p.world.copy()
            for angle in (np.nan, np.inf, -np.inf):
                with self.assertRaises(ValueError):
                    p.swivel(*names, angle)
            with self.assertRaises(ValueError):
                p.swivel("a", "c", "b", 1)
            if end[2] == 0:
                with self.assertRaises(ValueError):
                    p.swivel(*names, -7)
                np.testing.assert_array_equal(p.world, before)
            else:
                p.swivel(*names, 35)
                np.testing.assert_allclose(p.matrix("c"), before[2], atol=1e-12)
                p.orient("a", np.diag([1, 2, 1]))
                invalid = p.world.copy()
                with self.assertRaises(ValueError):
                    p.swivel(*names, -7)
                np.testing.assert_array_equal(p.world, invalid)

    def test_axial_twist_removes_swing_and_uses_a_reference_turn(self):
        p = self.body.pose(rot=(49, 28, -63)).turn("elbow.R", (-72, 9, 0))
        parent = p.matrix("elbow.R")[:3, :3]
        for direction in ((0, 0, 1), (0.32, 0.46, 0.85), (0.85, 0.2, -0.5)):
            swing = align((0, 0, 1), direction)
            for roll in (-157, -23, 0, 119, 181, 350):
                z = transform(rot=(0, 0, roll))[:3, :3]
                p.orient("wrist.R", parent @ swing @ z)
                expected = (roll + 180) % 360 - 180
                self.assertAlmostEqual(p.axial_twist("wrist.R"), expected, places=4)
                self.assertAlmostEqual(p.axial_twist("wrist.R", reference=roll), roll, places=4)

    def test_axial_twist_rejects_non_rigid_or_ambiguous_frames(self):
        p = self.body.pose()
        for bad in (float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                p.axial_twist("wrist.R", reference=bad)
        for axes in (np.diag([-1, 1, 1]), np.diag([2, 1, 2]), np.diag([-1, 1, -1])):
            p.orient("wrist.R", axes)
            with self.assertRaises(ValueError):
                p.axial_twist("wrist.R")

    def test_offset_reach_hits_a_point_on_the_prop_in_world_space(self):
        p = self.body.pose(at=(1, 2, 0), rot=(0, 0, 35))
        chain = "shoulder.R", "elbow.R", "wrist.R"
        p.turn("wrist.R", (-22, 43, 7))
        axes = p.matrix("wrist.R")[:3, :3]
        offset = np.array((0.291, -0.02, 0.172))
        target = p.point("shoulder.R") + (0.03, -0.3, -0.14) + axes @ offset
        pole = (0, 1, 0)
        actual = p.reach_offset(*chain, target, pole, offset)
        np.testing.assert_allclose(actual, target, atol=2e-6)
        np.testing.assert_allclose(p.matrix("wrist.R")[:3, :3], axes, atol=2e-6)
        np.testing.assert_allclose(p.point("wrist.R", offset), actual)
        before = p.world.copy()
        p.reach_offset(*chain, target, pole, offset, axes=np.eye(3), weight=0)
        np.testing.assert_array_equal(before, p.world)

    def test_offset_reach_blends_world_rotation_and_reports_clipping(self):
        chain = "shoulder.L", "elbow.L", "wrist.L"
        offset = (0.5, 0, 0)
        axes = transform(rot=(0, 0, -120))[:3, :3]
        for weight in (0.125, 0.5, 1):
            p = self.body.pose()
            contact = p.point("shoulder.L") + (0.2, -0.3, -0.11) + axes @ offset
            actual = p.reach_offset(*chain, contact, (1, 0, 0), offset, axes=axes, weight=weight)
            expected = transform(rot=(0, 0, -120 * weight))[:3, :3]
            np.testing.assert_allclose(p.matrix("wrist.L")[:3, :3], expected, atol=1e-6)
            if weight == 1:
                np.testing.assert_allclose(actual, contact, atol=1e-6)
        actual = p.reach_offset(*chain, (18, 0, 1), (0, -1, 0), offset)
        np.testing.assert_allclose(actual, p.point("wrist.L", offset))
        self.assertLess(actual[0], 2)
        extent = sum(np.linalg.norm(self.body.offset[self.body.index[name]]) for name in chain[1:])
        self.assertAlmostEqual(np.linalg.norm(p.point(chain[2]) - p.point(chain[0])), extent)

    def test_offset_reach_rejects_bad_inputs_before_moving_the_arm(self):
        p = self.body.pose()
        before = p.world.copy()
        args = "shoulder.L", "elbow.L", "wrist.L"
        for invalid in (
            {"target": (1, 2)},
            {"offset": (1, 0, np.inf)},
            {"axes": np.diag((1, -1, 1))},
            {"axes": np.diag((2, 1, 1))},
            {"axes": np.eye(4)},
            {"axes": np.full((3, 3), np.nan)},
            {"weight": 1.1},
            {"pole": (1, 2, np.nan)},
        ):
            options = {"target": (1, 0, 0), "pole": (0, 1, 0), "offset": (0.04, 0, 0)} | invalid
            with self.assertRaises(ValueError):
                p.reach_offset(*args, **options)
            np.testing.assert_array_equal(p.world, before)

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

    def test_blending_reach_preserves_lengths_and_hits_goal_at_full_weight(self):
        names = ("shoulder.L", "elbow.L", "wrist.L")
        lengths = [np.linalg.norm(self.body.offset[self.body.index[name]]) for name in names[1:]]
        previous = None
        for weight in np.linspace(0, 1, 21):
            p = self.body.pose((1, 0, 0), (0, 0, 26))
            p.turn("shoulder.L", (-44, -15, 5)).turn("elbow.L", (-20, 0, 0))
            before = p.world.copy()
            target = np.add(p.point(names[0]), (0.17, -0.29, -0.18))
            pole = np.add(p.point(names[0]), (0.14, 0.1, -0.33))
            actual = p.reach(*names, target, pole, weight=weight)
            points = np.array([p.point(name) for name in names])
            np.testing.assert_allclose(
                np.linalg.norm(np.diff(points, axis=0), axis=1), lengths, atol=2e-6
            )
            np.testing.assert_array_equal(actual, points[2])
            if previous is None:
                np.testing.assert_array_equal(p.world, before)
            else:
                self.assertLess(float(np.max(np.linalg.norm(points - previous, axis=1))), 0.06)
            previous = points
        np.testing.assert_allclose(actual, target, atol=2e-6)

    def test_partial_orientation_uses_short_arc_including_half_turn(self):
        for start, target, expected in (
            (170, -170, 180),
            (0, 180, 90),
            (0, -179.999, -89.9995),
            (21, 21, 21),
        ):
            p = self.body.pose().turn("wrist.R", (0, 0, start))
            p.orient("wrist.R", transform(rot=(0, 0, target))[:3, :3], weight=0.5)
            axes = p.matrix("wrist.R")[:3, :3]
            np.testing.assert_allclose(axes, transform(rot=(0, 0, expected))[:3, :3], atol=1e-6)
            np.testing.assert_allclose(np.linalg.det(axes), 1, atol=1e-6)
        for axis in (np.array((1.0, 2.0, -3.0)), np.array((0.0, -2.0, 1.0))):
            end = 2 * np.outer(axis, axis) / (axis @ axis) - np.eye(3)
            p = self.body.pose().orient("wrist.R", end, weight=0.5)
            half = p.matrix("wrist.R")[:3, :3]
            np.testing.assert_allclose(half @ half, end, atol=1e-6)
            np.testing.assert_allclose(half @ axis, axis, atol=1e-6)

    def test_invalid_blends_leave_the_pose_intact(self):
        p = self.body.pose()
        saved = p.world.copy()
        for w in (-1, 1.1, np.nan, np.inf):
            with self.assertRaises(ValueError):
                p.orient("wrist.R", np.eye(3), weight=w)
            with self.assertRaises(ValueError):
                p.reach("hip.L", "knee.L", "ankle.L", (0, 0, 0), (0, 1, 1), weight=w)
        for bad in ((0, np.inf, 0), (1, 2), 1.2):
            with self.assertRaises(ValueError):
                p.reach("hip.L", "knee.L", "ankle.L", bad, (0, 1, 1))
        for bad in (np.eye(3) * 2, np.diag([1, 1, -1])):
            with self.assertRaises(ValueError):
                p.orient("wrist.R", bad, weight=0.5)
        np.testing.assert_array_equal(p.world, saved)
