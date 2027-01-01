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
