# SPDX-License-Identifier: Apache-2.0
"""Production character rigs and their attachment points."""

import unittest

import numpy as np

from examples.test663.actors import KING, KNIGHT, Action, animate
from examples.test663.cast import character
from fableframe.biped import CERVICAL, LUMBAR, THORACIC


class Rigs(unittest.TestCase):
    def test_articulation(self):
        for boss, skeleton in ((False, KNIGHT), (True, KING)):
            with self.subTest(boss=boss):
                action = Action(
                    shift=(0.04, 0, -0.124),
                    chest=(22, -12, 28),
                    face=(-8, 6, 9),
                    speech=0.67,
                    wind=0.57,
                )
                actor = animate(action, 1.45, boss)
                p = actor.pose
                self.assertIs(p.skeleton, skeleton)
                for name in (*THORACIC, *LUMBAR, *CERVICAL, "jaw", "lipTop"):
                    self.assertFalse(np.allclose(p.local[skeleton.index[name], :3, :3], np.eye(3)))
                self.assertIn("earTip.L" if boss else "scarf.tip", skeleton.index)
                for i, parent in enumerate(skeleton.parents[1:], 1):
                    offset = p.world[i, :3, 3] - p.world[parent, :3, 3]
                    self.assertAlmostEqual(
                        np.linalg.norm(offset), np.linalg.norm(skeleton.offset[i]), places=5
                    )
                for s in ("R", "L"):
                    self.assertAlmostEqual(p.point("ankle." + s)[2], actor.body.ankle, places=5)
                self.assertTrue(np.isfinite(character(actor).vertices).all())

    def test_weapon_moves_with_wrist(self):
        far_target = (-3, -4, 9, 47, -21, 31)
        near_target = (-0.36, -0.37, 0.91, 47, -21, 31)
        a, b = (animate(Action(right=x), 0.15) for x in (far_target, near_target))

        def grip(actor):
            return np.linalg.inv(actor.pose.matrix("wrist.R")) @ actor.weapon

        np.testing.assert_allclose(grip(a), grip(b), atol=1e-6)
        np.testing.assert_allclose(b.weapon[:3, 3], near_target[:3], atol=1e-6)
        self.assertFalse(np.allclose(a.weapon[:3, 3], far_target[:3]))

    def test_thumb_and_fingers_uncurl(self):
        open_hand = animate(Action(curl=0.0, spread=1), 0, True).pose
        closed = animate(Action(curl=1), 0, True).pose
        np.testing.assert_allclose(open_hand.matrix("wrist.L"), closed.matrix("wrist.L"))
        for digit in ("thumb", "index", "middle", "ring", "little"):
            tip = digit + "Tip.L"
            self.assertGreater(np.linalg.norm(open_hand.point(tip) - closed.point(tip)), 0.075)


class Fight(unittest.TestCase):
    def test_motion_curves(self):
        from fableframe.animation import curve

        keys = [(0, 0.0), (1, 2.0), (2, 3.0), (2.5, 0.0)]
        self.assertEqual(curve(-0.5, *keys), 0.0)
        self.assertEqual(curve(2, *keys), 3.0)
        self.assertEqual(curve(4, *keys), 0.0)
        self.assertGreater(curve(1.001, *keys) - curve(0.999, *keys), 0.002)
        self.assertLess(curve(1.98, *keys), 3.0)
        self.assertLess(curve(2.02, *keys), 3.0)
        with self.assertRaises(ValueError):
            curve(0, (0, 0), (0, 1))

    def test_impacts_are_contacts(self):
        from examples.test663.duel import BLOCK, COUNTER, EDGE, duel

        for f in np.linspace(BLOCK, BLOCK + 3, 7):
            pose = duel(f)
            np.testing.assert_allclose(pose.hammer(), pose.shield(), atol=2e-6)
        pose = duel(COUNTER)
        np.testing.assert_allclose(pose.hammer(), pose.sword(EDGE), atol=2e-6)

    def test_dodge_and_clearance(self):
        from examples.test663.duel import DODGE, A, duel, point

        # The head drops far enough to clear even the lower hammer face.
        for f in range(DODGE - 1, DODGE + 2):
            pose = duel(f)
            head = point(A, pose.brin.pose.point("head"))
            self.assertGreater(pose.hammer()[2] - head[2], 0.36)

    def test_ground_and_foot_plants(self):
        from examples.test663.duel import duel

        for f in range(136, 228):
            pose = duel(f)
            self.assertGreater(pose.sword()[2], 0)
            for actor in (pose.brin, pose.mallow):
                for sign, step in zip("RL", actor.action.feet, strict=True):
                    self.assertAlmostEqual(
                        actor.pose.point("ankle." + sign)[2], actor.body.ankle + step[2], places=5
                    )


class Faces(unittest.TestCase):
    def test_manual_pose_controls_the_visible_surface(self):
        from examples.test663 import brin, faces
        from fableframe import Material

        for king in (False, True):
            actor = animate(Action(speech=0.3), 1, king)
            model = faces.face if king else brin.expression
            before = model(actor).vertices
            for joint in ["lipTop", "jaw", "lidTop.L", "browOuter.L", "eye.L"]:
                actor = animate(Action(speech=0.3), 1, king)
                actor.pose.turn(joint, (-23, 0, 9))
                after = model(actor).vertices
                self.assertEqual(len(before), len(after))
                self.assertTrue(np.isfinite(after).all())
                if joint == "eye.L":
                    ids = after[:, 11] == Material.EYE
                    self.assertGreater(np.abs(after[ids, 9:11] - before[ids, 9:11]).max(), 0.08)
                else:
                    self.assertGreater(np.abs(after[:, :3] - before[:, :3]).max(), 0.002)

    def test_blink_hides_the_eyes(self):
        from examples.test663 import brin, faces
        from fableframe import Material

        for king in (False, True):
            actor = animate(Action(blink=1), 0, king)
            m = (faces.face if king else brin.expression)(actor)
            self.assertFalse((m.vertices[:, 11] == Material.EYE).any())

    def test_buddy_closure(self):
        from unittest.mock import patch

        from examples.test663 import story
        from examples.test663.faces import portrait, sculpt
        from examples.test663.features import FacePose, mouth

        def opening(t):
            with patch.object(story, "character", lambda actor: actor):
                actor = story.reward(t)[0]
            rim = portrait()[-1]
            lips = mouth(FacePose(actor), rim, sculpt)[0]
            edge = lips.vertices[: len(rim.u)]
            return edge[rim.v.argmax(), 2] - edge[rim.v.argmin(), 2]

        self.assertGreater(opening(17.25), 0.25)
        self.assertLess(opening(18.06), 0.01)
        self.assertGreater(opening(18.21), 0.23)
