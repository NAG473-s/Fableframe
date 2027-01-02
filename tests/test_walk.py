# SPDX-License-Identifier: Apache-2.0
"""Walk tests sample a continuous path in both directions and across cycle boundaries."""

import unittest

import numpy as np

from fableframe import Anatomy, Walk, human_skeleton


class WalkTests(unittest.TestCase):
    def setUp(self):
        self.body = human_skeleton()
        self.walk = Walk(self.body)

    def test_pivot_points_stay_fixed_at_floor_height(self):
        for heading in (0, 37, 90, 177):
            options = {"heading": heading, "origin": (1.1, 0.7, 0.5)}
            for side, phase in [("R", 0), ("L", 0.5)]:
                heel = (0, 0.247 * 0.21, -0.09)
                toe = (0, -0.21, -0.09)
                for contact, point, times in [
                    ("heel", heel, (0.01, 0.04, 0.08)),
                    ("flat", heel, (0.16, 0.3, 0.42)),
                    ("flat", toe, (0.16, 0.3, 0.42)),
                    ("toe", toe, (0.46, 0.51, 0.59)),
                ]:
                    locations = []
                    for t in times:
                        distance = (phase + t) * 2 * self.walk.step
                        pose = self.walk.at(distance, **options)
                        foot = self.walk.feet(distance, **options)[side]
                        self.assertEqual(foot.contact, contact)
                        actual = pose.point("ankle." + side, point)
                        np.testing.assert_allclose(actual, foot.point(point), atol=1e-6)
                        self.assertAlmostEqual(actual[2], 0.5, places=6)
                        locations.append(actual)
                    np.testing.assert_allclose(np.diff(locations, axis=0), 0, atol=1e-6)

    def test_stature_swing_and_bone_lengths(self):
        for rig in [human_skeleton(1.05), human_skeleton(2.15), Anatomy(knee=0.56).skeleton()]:
            walk = Walk(rig)
            for phase in np.arange(-0.02, 1.03, 0.04):
                d = phase * 2 * walk.step
                feet = walk.feet(d)
                self.assertTrue(any(f.contact for f in feet.values()))
                pose = walk.at(d, crouch=0.08)
                for side, foot in feet.items():
                    np.testing.assert_allclose(pose.point("ankle." + side), foot.ankle, atol=1e-6)
                    for target in ["heel", "tip"]:
                        p = rig.bind[rig.index[target + "." + side]]
                        ankle = rig.bind[rig.index["ankle." + side]]
                        self.assertGreaterEqual(foot.point((0, p[1] - ankle[1], -ankle[2]))[2], -1e-7)
                joints = pose.world[:, :3, 3]
                lengths = np.linalg.norm(joints[1:] - joints[rig.parents[1:]], axis=1)
                np.testing.assert_allclose(lengths, np.linalg.norm(rig.offset[1:], axis=1), atol=1e-6)

    def test_reverse_repeat_and_contralateral_arm_swing(self):
        d = self.walk.step * 0.12
        pose = self.walk.at(d)
        self.assertLess(pose.point("wrist.L")[1], pose.point("wrist.R")[1])
        self.assertGreater(pose.point("ankle.L")[1], pose.point("ankle.R")[1])
        self.walk.at(d + 4)
        self.walk.at(-d)
        np.testing.assert_array_equal(self.walk.at(d).world, pose.world)
        cycle = self.walk.at(d + 2 * self.walk.step)
        cycle.translate_root((0, 2 * self.walk.step, 0))
        np.testing.assert_allclose(cycle.world, pose.world, atol=1e-6)

    def test_continuity_at_contact_and_lift(self):
        for phase in [0, 0.1, 0.44, 0.6, 0.832, 1]:
            left, right = [
                self.walk.at(2 * self.walk.step * (phase + epsilon)) for epsilon in (-1e-7, 1e-7)
            ]
            np.testing.assert_allclose(left.world, right.world, atol=1e-5)

    def test_invalid_moves(self):
        for options in [{"step": 1}, {"lift": -2}, {"stance": 0.4}, {"toe": 80}]:
            with self.assertRaises(ValueError):
                Walk(self.body, **options)
        with self.assertRaises(ValueError):
            self.walk.at(np.nan)
        with self.assertRaises(ValueError):
            self.walk.at(0, heading=np.inf)
        with self.assertRaises(ValueError):
            self.walk.at(0, crouch=2)
        with self.assertRaises(ValueError):
            self.body.pose().translate_root((0, 0))
