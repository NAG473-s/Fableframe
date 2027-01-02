# SPDX-License-Identifier: Apache-2.0
"""Facial look-at, lip closures, shape topology and skinning invariants."""

import unittest
from dataclasses import astuple

import numpy as np

from fableframe import BlendShapes, Expression, GazeTrack, Mouth, VisemeTrack, aim_eyes, human_skeleton
from fableframe.acting import VISEMES
from fableframe.animation import blink
from fableframe.geometry import ball, surface


class Acting(unittest.TestCase):
    def test_quick_closure_and_slow_reopening(self):
        def lid(t):
            return blink(t, 1.0, duration=0.24, closing=0.30, hold=0.04)

        self.assertAlmostEqual(lid(0.94), 0)
        self.assertAlmostEqual(lid(0.97), 0.5)
        self.assertEqual(lid(1.0), 1)
        self.assertEqual(lid(1.04), 1)
        self.assertAlmostEqual(lid(1.11), 0.5)
        self.assertAlmostEqual(lid(1.18), 0)
        self.assertEqual(blink(1, closing=0.3), 0)
        self.assertEqual(blink(1.024, 1.0, 1.052, hold=0.032), 1.0)
        for t in np.linspace(0.8, 1.2, 71):
            expected = 0.5 + 0.5 * np.cos((t - 1) * np.pi / 0.1) if abs(t - 1) < 0.1 else 0
            self.assertAlmostEqual(blink(t, 1, duration=0.2), expected)

    def test_blink_timing_validation(self):
        for args in (
            {"duration": 0},
            {"closing": 0},
            {"hold": -1},
            {"hold": 0.2},
            {"closing": 1},
            {"hold": np.nan},
        ):
            with self.assertRaises(ValueError):
                blink(1, 1, **args)

    def setUp(self):
        self.body = human_skeleton()

    def test_redirect_eyes_preserves_keyed_lids_and_speech(self):
        p = self.body.pose((1, 0, 0.1), (0, 0, 37)).turn("head", (-12, 14, -20))
        Expression(blink_left=0.87, smile=0.73, mouth=Mouth(0.61, 0.25)).apply(p)
        before = p.local.copy()
        eye_ids = [self.body.index[name] for name in ("eye.R", "eye.L")]
        keep = np.ones(len(before), dtype=bool)
        keep[eye_ids] = False
        for target in ((1.2, -1.0, 1.77), (-5, 1, 0), None):
            self.assertIs(aim_eyes(p, target), p)
            ref = self.body.pose((1, 0, 0.1), (0, 0, 37)).turn("head", (-12, 14, -20))
            Expression().apply(ref, target)
            np.testing.assert_array_equal(p.local[eye_ids], ref.local[eye_ids])
            np.testing.assert_array_equal(p.local[keep], before[keep])
        for bad in (p.point("eye.L"), (1, np.inf, 2), (0,)):
            with self.assertRaises(ValueError):
                aim_eyes(p, bad)
            np.testing.assert_array_equal(p.local, before)

    def test_binocular_convergence_on_moving_head(self):
        p = self.body.pose((1, 0, 0.1), (0, 0, 37)).turn("head", (-12, 14, -20))
        target = p.point("head", (0.03, -0.5, 0.08))
        before = p.point("head")
        face = Expression(smile=0.76, brows=0.4, asymmetry=0.23, blink_left=0.91)
        self.assertIs(face.apply(p, target), p)
        for side in ("R", "L"):
            vector = target - p.point("eye." + side)
            axis = -p.matrix("eye." + side)[:3, 1]
            np.testing.assert_allclose(axis, vector / np.linalg.norm(vector), atol=1e-6)
        np.testing.assert_array_equal(before, p.point("head"))
        self.assertFalse(np.allclose(p.matrix("lidTop.R")[:3, :3], p.matrix("lidTop.L")[:3, :3]))
        original = p.world.copy()
        face.apply(p, target)
        np.testing.assert_array_equal(p.world, original)

    def test_independent_lid_cheek_brow_and_nose_controls(self):
        def pose(**controls):
            return Expression(**controls).apply(self.body.pose())

        raised = pose(asymmetry=0.82)
        implicit = pose(asymmetry=0.82, smile_bias=0.82)
        np.testing.assert_array_equal(raised.world, implicit.world)
        even = pose(asymmetry=0.82, smile_bias=0)
        tight = pose(asymmetry=0.82, smile_bias=0, squint=0.68, furrow=0.81, flare=0.47)
        for side in ("R", "L"):
            for name in ("brow", "eye", "nostril"):
                np.testing.assert_array_equal(
                    raised.matrix(name + "." + side), even.matrix(name + "." + side)
                )
            self.assertFalse(
                np.allclose(raised.matrix("lipCorner." + side), even.matrix("lipCorner." + side))
            )
            for name in ("lidTop", "lidBottom", "browInner", "cheek", "nostril"):
                self.assertFalse(
                    np.allclose(even.matrix(name + "." + side), tight.matrix(name + "." + side))
                )
            for name in ("eye", "lipCorner"):
                np.testing.assert_array_equal(
                    even.matrix(name + "." + side), tight.matrix(name + "." + side)
                )
        shut = pose(blink_left=1)
        squeezed = pose(blink_left=1, squint=1)
        for name in ("lidTop.L", "lidBottom.L"):
            np.testing.assert_array_equal(shut.matrix(name), squeezed.matrix(name))
        Expression().apply(tight)
        np.testing.assert_array_equal(tight.world, pose().world)
        for key in ("smile_bias", "squint", "furrow", "flare"):
            for value in (np.nan, 1.01, -1.01):
                with self.assertRaises(ValueError):
                    pose(**{key: value})

    def test_peripheral_and_invalid_goals(self):
        pose = self.body.pose()
        for target in [(0, 21, 0), (12, 0, 1), (-5, -1, 8)]:
            Expression().apply(pose, target)
            axis = -pose.matrix("eye.L")[:3, 1]
            self.assertGreater(-axis[1], 0.7)
            self.assertLessEqual(abs(axis[2]), 0.455)
        for point in (pose.point("eye.R"), (0, 0), (0, np.nan, 0)):
            with self.assertRaises(ValueError):
                Expression().apply(pose, point)
        with self.assertRaises(ValueError):
            Expression(blink_left=1.2)
        with self.assertRaises(ValueError):
            Expression(smile=-1.2)

    def test_saccade_distance_and_angular_motion_are_independent(self):
        track = GazeTrack((0, "flag"), (1, "hand", 0.125), (2, "friend"))
        up = np.array([3, 5, 8], float)
        targets = {
            "flag": np.add(up, (0, -10, 0)),
            "hand": np.add(up, (1, 0, 0)),
            "friend": np.add(up, (0, 0, 2)),
        }
        np.testing.assert_array_equal(track.at(-1, up, targets), targets["flag"])
        np.testing.assert_array_equal(track.at(0.875, up, targets), targets["flag"])
        np.testing.assert_array_equal(track.at(1.0, up, targets), targets["hand"])
        np.testing.assert_array_equal(track.at(2.5, up, targets), targets["friend"])
        middle = track.at(0.9375, up, targets) - up
        self.assertAlmostEqual(np.linalg.norm(middle), 1 / 0.55)
        np.testing.assert_allclose(middle / middle[0], [1, -1, 0])
        events = np.linspace(0.875, 1, 21)
        angles = []
        for t in events:
            x, y, _ = track.at(t, up, targets) - up
            angles.append(np.arctan2(x, -y))
        self.assertTrue(np.all(np.diff(angles) > 0))
        self.assertLess(angles[1], 0.002)
        self.assertLess(np.pi / 2 - angles[-2], 0.002)
        self.assertAlmostEqual(angles[4] + angles[-5], np.pi / 2)

    def test_still_eye_direction_changes_distance_with_moving_targets(self):
        track = GazeTrack((0, "a"), (1, "b", 0.25))
        for t in (0.875, 1.3, 1.0, 0.875, -1.0):
            origin = np.array([t, 0, 1.4])
            targets = {"a": np.add(origin, (0, -0.25, 0)), "b": np.add(origin, (0, -1.0, 0))}
            point = track.at(t, origin, targets)
            length = 0.4 if t == 0.875 else 1 if t >= 1 else 0.25
            np.testing.assert_allclose(point, np.add(origin, (0, -length, 0)))
            point[:] = 0
            self.assertEqual(targets["a"][1], -0.25)
            self.assertEqual(targets["b"][1], -1)

    def test_gaze_rejects_bad_keys_or_ambiguous_interpolation(self):
        for args in (
            (),
            ((0,),),
            ((0, ""),),
            ((0, "a"), (0.04, "b")),
            ((1, "a"), (0.4, "b")),
            ((0, "a"), (1, "b", 0)),
            ((0, "a"), (1, "b", np.inf)),
            ((np.nan, "a"),),
        ):
            with self.assertRaises(ValueError):
                GazeTrack(*args)
        with self.assertRaises(ValueError):
            GazeTrack((0, "a"), duration=0)
        track = GazeTrack((0, "a"), (1, "b"))
        targets = {"a": (0, 0, -1), "b": (0, 0, 1)}
        for t, origin, points in [
            (np.nan, (0, 0, 0), targets),
            (0, (np.inf, 0, 0), targets),
            (0, (0, 0, 0), {}),
            (0, (0, 0, 0), {"a": (np.nan, 2, 3)}),
            (0, (0, 0, -1), targets),
            (0.956, (0, 0, 0), targets),
        ]:
            with self.assertRaises(ValueError):
                track.at(t, origin, points)
        valid = GazeTrack((0, "a"), (0.5, "side"), (1, "b"))
        p = valid.at(0.955, (0, 0, 0), {**targets, "side": (0, 1, 0)})
        self.assertAlmostEqual(np.linalg.norm(p), 1)
        self.assertTrue(p[1] > 0 and p[2] > 0)

    def test_speech_envelope_and_seal(self):
        take = VisemeTrack(
            (0, "rest"), (0.1, "AA"), (0.23, "MBP"), (0.26, "MBP"), (0.31, "OO"), (0.48, "rest")
        )
        self.assertEqual(take.at(-0.2), Mouth())
        self.assertEqual(take.at(0.8), Mouth())
        self.assertEqual(take.at(0.24), VISEMES["MBP"])
        self.assertGreater(take.at(0.29).roundness, take.at(0.27).roundness)
        for t in np.linspace(0, 0.5, 200):
            self.assertTrue(all(0 <= v <= 1 for v in astuple(take.at(t))))
        p = self.body.pose()
        neutral = p.point("chin")
        Expression(mouth=take.at(0.1)).apply(p)
        self.assertLess(p.point("chin")[2], neutral[2])
        Expression(mouth=take.at(0.24)).apply(p)
        np.testing.assert_allclose(p.point("chin"), neutral)
        special = Mouth(0.7, 0.2, 0.1)
        self.assertEqual(VisemeTrack((0, special)).at(0.1), special)
        for cues in [(), ((0, "invalid"),), ((0, "AA"), (0, "EE")), ((np.nan, "rest"),)]:
            with self.assertRaises(ValueError):
                VisemeTrack(*cues)

    def test_shapes_are_sparse_independent_and_repeatable(self):
        base = surface([[(-1, 0, 0), (1, 0, 0)], [(-1, 0, 1), (1, 0, 1)]], "888888")
        shifted = base.place((0, -0.04, 0))
        raised = base.place()
        raised.vertices[0, 2] += 0.08
        raised.vertices[0, 3:6] = [1, 0, 0]
        shapes = BlendShapes(base, smile=raised, breath=shifted)
        raised.vertices.fill(0)
        np.testing.assert_array_equal(shapes.deform().vertices, base.vertices)
        sample = shapes.deform(smile=0.5, breath=0.25)
        np.testing.assert_allclose(sample.vertices[:, 1], -0.01)
        np.testing.assert_allclose(sample.vertices[:, 2], [0.04, 0, 1, 1])
        np.testing.assert_allclose(np.linalg.norm(sample.vertices[:, 3:6], axis=1), 1, atol=1e-6)
        np.testing.assert_array_equal(sample.vertices[:, 6:], base.vertices[:, 6:])
        other = shapes.deform(breath=0.25, smile=0.5)
        np.testing.assert_array_equal(sample.vertices, other.vertices)
        sample.faces.fill(0)
        np.testing.assert_array_equal(shapes.deform().faces, base.faces)
        with self.assertRaises(ValueError):
            shapes.deform(frown=0.5)
        with self.assertRaises(ValueError):
            shapes.deform(smile=np.inf)
        with self.assertRaises(ValueError):
            BlendShapes(base, mismatch=ball((0, 0, 0), 0.1, "112233"))
        other.faces = other.faces[::-1]
        with self.assertRaises(ValueError):
            BlendShapes(base, reversed=other)
