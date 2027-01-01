# SPDX-License-Identifier: Apache-2.0
"""Physical landmarks in the Test 663 stage."""

import unittest

import numpy as np

from examples.test663.duel import BLOCK, DODGE, duel
from examples.test663.garden import flag, torch
from examples.test663.grove import foliage
from examples.test663.wardrobe import boot, footwear


class Stage(unittest.TestCase):
    def test_sway_is_repeatable_and_keeps_roots_in_place(self):
        a, b, c = (foliage(663, t).vertices for t in (0, 1.26, 0))
        np.testing.assert_array_equal(a, c)
        root = a[:, 2] <= 0
        self.assertTrue(root.any())
        np.testing.assert_array_equal(a[root], b[root])
        self.assertGreater(np.abs(a[:, 0] - b[:, 0]).max(), 0.015)

    def test_banner_and_torch(self):
        x, y = (flag((0, 0, 0), 3, "992947", t, 0.5) for t in (0, 1))
        np.testing.assert_array_equal(x.faces, y.faces)
        np.testing.assert_array_equal(x.vertices[:57, :3], y.vertices[:57, :3])
        self.assertGreater(np.max(np.abs(x.vertices[:, :3] - y.vertices[:, :3])), 0.12)
        for t in (0, 2.1, 19.5):
            v = torch(1, 2, 1.3, t).vertices
            self.assertTrue(np.isfinite(v).all())

    def test_boot_cuff_tracks_bent_leg_and_sole_stays_level(self):
        for frame in (BLOCK, DODGE):
            d = duel(frame)
            for actor in (d.brin, d.mallow):
                for sign in ("R", "L"):
                    base, leather = boot(actor.king)
                    pos = footwear(actor, sign).vertices[:, :3]
                    ankle = actor.pose.point("ankle." + sign)
                    shin = actor.pose.point("knee." + sign) - ankle
                    axis = shin / np.linalg.norm(shin)
                    level = leather.vertices[:, 2].max()
                    top = pos[len(base.vertices) :][leather.vertices[:, 2] >= level - 0.001]
                    along = (top - ankle) @ axis
                    np.testing.assert_allclose(along, level, atol=0.0011)
                    self.assertLess(abs(float(pos[: len(base.vertices), 2].min())), 0.00001)

    def test_sparks_keep_their_own_trajectory_after_recoil(self):
        from examples.test663 import fx
        from examples.test663.scene import choice, outdoor, strike_pose

        # The chip origins are anchored to the impact on the shield.
        t = 10.317
        a, cam = choice(t)
        b, _ = choice(10.191)
        parts, _ = fx.glance(a, cam, outdoor(), t - 10.191, strike_pose(False))
        reference, _ = fx.glance(b, cam, outdoor(), t - 10.191, strike_pose(False))
        np.testing.assert_array_equal(parts[0].vertices, reference[0].vertices)
        self.assertFalse(np.array_equal(a.shield, b.shield))

    def test_orb_position_matches_across_cut(self):
        from examples.test663 import fx
        from examples.test663.scene import choice, outdoor, reward
        from fableframe.effects import camera_axes
        from fableframe.geometry import normalize

        def project(cam, p):
            d = np.subtract(p, cam.eye)
            z = d @ normalize(np.subtract(cam.target, cam.eye))
            right, up = camera_axes(cam)
            return np.array([d @ right * 16 / 9, -d @ up]) * (cam.lens / (36 * z))

        _, outgoing = choice(13.25)
        actor, incoming, _ = reward(13.25)
        _, a = fx.charge(outgoing, outdoor(), 13.25)
        _, b = fx.spell(actor, incoming, outdoor(), 13.25)
        np.testing.assert_allclose(project(outgoing, a.point), project(incoming, b.point), atol=0.001)
