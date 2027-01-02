# SPDX-License-Identifier: Apache-2.0
"""Timing, anatomy, contact and camera framing in the second fencing take."""

from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image

from examples import sliding_boot as film
from examples.sliding_boot import after, motion, players, rehearsal, rematch, silk
from examples.sliding_boot.boots import base
from examples.sliding_boot.fencing import TIP, buckler, foil
from examples.sliding_boot.scene import BOTH, FIRST, FREEZE, HINT, INTRO, OUT, SECOND, moment
from examples.test663.props import point
from examples.test663.wardrobe import guards
from fableframe import project, surface_contact
from fableframe.geometry import normalize, surface, transform
from fableframe.production import Take


class RematchTests(TestCase):
    def test_scarf_shares_the_knot_as_the_shoulders_brake(self):
        tracks = silk.tails(rematch.drill, False, 3.0)
        self.assertIn("silk.py", rematch.SOURCES)
        for t in (0, 0.531, 1.22, 1.347, 1.612, 2.67):
            k = rematch.drill(t, False)
            root = silk.knot(k)
            strips = [silk.strip(k, t, track, j) for j, track in enumerate(tracks)]
            for j, strip in enumerate(strips):
                centre = strip[:, strip.shape[1] // 2]
                np.testing.assert_array_equal(centre[0], root)
                length = np.linalg.norm(np.diff(centre, axis=0), axis=1).sum()
                self.assertAlmostEqual(length, 0.742 - 0.136 * j)
                self.assertLess(centre[-1, 2] - root[2], -0.18)
            # Ignore the first two links inside the knot.
            pieces = [surface(p[2:], "994444") for p in strips]
            self.assertIsNone(surface_contact(*pieces))
        first = tracks[0].at(1.151)
        late = tracks[0].at(1.693)
        self.assertGreater((first[-1] - first[0])[1] - (late[-1] - late[0])[1], 0.16)
        np.testing.assert_array_equal(tracks[0].at(1.151), first)

    def test_short_tail_clears_the_long_one_as_tavi_turns(self):
        tracks = silk.tails(rehearsal.performance, True, rehearsal.DURATION)
        for t in (2.417, 2.459, 3.535, 3.598, 3.625):
            k = rehearsal.performance(t, True)
            pair = [surface(silk.strip(k, t, tr, j)[2:], "994444") for j, tr in enumerate(tracks)]
            self.assertIsNone(surface_contact(*pair))

    def test_story_uses_the_same_shutter_clock_and_reveal(self):
        take = Take(rematch, rematch.SIZE, rematch.FPS)
        self.assertEqual(take.count, 612)
        self.assertEqual(take.cuts, film.CUTS)
        self.assertIs(rematch.AUDIO, film.AUDIO)
        self.assertIs(rematch.exposure, film.exposure)
        self.assertIs(rematch.scene_time, film.scene_time)
        self.assertEqual(take.render_time(OUT - 1 / 24), FREEZE)
        self.assertNotEqual(take.cache_key(), Take(film, film.SIZE, film.FPS).cache_key())
        self.assertNotEqual(take.shot_keys()[1], take.shot_keys()[-1])
        self.assertIn("fencing.py", rematch.SOURCES)
        self.assertIn("../sparring/grip.py", rematch.SOURCES)
        self.assertIs(rematch.original, film.scene)
        with patch.object(rematch, "original") as original:
            for t in (0, INTRO - 0.01, HINT, 19.24, FREEZE, OUT - 0.01):
                self.assertIs(rematch.scene(t), original.return_value)
                original.assert_called_with(t)
        for t in (0.18, 2.1, 3.8, 5.8, 12.79, 19.04, 21.03, 23.12, OUT, 25.45):
            background = Image.new("RGB", (162, 288), (52, 41, 98))
            a = np.asarray(film.composite(background.copy(), t))
            b = np.asarray(rematch.composite(background, t))
            if t < OUT:
                np.testing.assert_array_equal(a, b)
            else:
                self.assertFalse(np.array_equal(a, b))

    def test_drill_preserves_the_original_soles_and_only_the_red_boot_slips(self):
        for t in (0, 0.481, 0.949, 1.108, motion.CONTACT, 1.619, motion.STOP, 2.22, 2.653, 2.94):
            for start in FIRST, SECOND, BOTH:
                self.assertAlmostEqual(moment(start + t), t)
            for b in (False, True):
                k = rematch.drill(t, b)
                a = motion.strike(t, b)
                for side in "RL":
                    ankle = "ankle." + side
                    np.testing.assert_allclose(k.pose.matrix(ankle), a.pose.matrix(ankle), atol=2e-6)
                if motion.STOP <= t <= motion.RELEASE:
                    self.assertAlmostEqual(
                        motion.heel(k.actor) - motion.CHALK, b * motion.LENGTH / 2, places=6
                    )
                self.assert_gaze(k, rematch.mark(b))
                self.assert_grip(k)

    def assert_gaze(self, k, target):
        for side in "RL":
            eye = k.pose.matrix("eye." + side)
            np.testing.assert_allclose(-eye[:3, 1], normalize(target - eye[:3, 3]), atol=3e-6)

    def assert_grip(self, k):
        p = k.pose
        a = k.actor
        for sign, direction, frame, obj in (
            ("R", -1, a.weapon, foil(k.second)),
            ("L", 1, a.shield, buckler()),
        ):
            hand = p.matrix("wrist." + sign)
            arm = p.matrix("elbow." + sign)
            self.assertGreater(hand[:3, 2] @ arm[:3, 2], np.cos(np.radians(16)))
            np.testing.assert_allclose(hand[:3, 0] * direction, frame[:3, 2], atol=3e-6)
            contact = point(hand, np.multiply((0, -0.24, -0.772), a.body.palm))
            np.testing.assert_allclose(contact, frame[:3, 3], atol=2e-6)
            sleeve = p.matrix("foreTwist." + sign) @ transform((0, 0, 0.59 * a.body.forearm))
            self.assertIsNone(surface_contact(guards(False, True).moved(sleeve), obj.moved(frame)))

    def test_foil_is_rigid_through_the_change_of_direction(self):
        for b in (False, True):
            actors = [rematch.drill(t, b).actor for t in (0.1, 0.616, 0.887, 1.24, 1.53, 2.411, 2.875)]
            grip = [np.linalg.inv(a.pose.matrix("wrist.R")) @ a.weapon for a in actors]
            for f in grip:
                np.testing.assert_allclose(f, grip[0], atol=3e-6)
            reach = [point(a.weapon, TIP)[1] for a in actors]
            self.assertLess(reach[3], reach[1] - 0.64)
            self.assertLess(reach[3], reach[-1] - 0.52)

    def test_shoes_clear_the_question_and_both_chins_remain_visible(self):
        for t in (0, 0.475, 0.913, 1.19, 1.387, 1.633, 1.94, 2.389, 2.753, 3):
            for b in (False, True):
                k = rematch.drill(t, b)
                for split in (False, True):
                    cam = rematch.drill_camera(t, split)
                    size = (1080, 960 if split else 1920)
                    for sign in "RL":
                        at = motion.FACING @ k.pose.matrix("ankle." + sign)
                        feet = project(cam, base(b).moved(at).vertices[:, :3], size)[:, :2] / size
                        self.assertGreater(feet[:, 0].min(), 0.1)
                        self.assertLess(feet.max(), 0.902)
        for t in (0, 0.393, 0.644, 0.975, 1, 1.029, 1.08, 1.201, 1.53, 1.671, 2.034, 2.374):
            knights = after.cast(t)
            for i, k in enumerate(knights):
                self.assert_grip(k)
                self.assert_gaze(k, after.focus(knights, i, t))
                camera = rematch.portrait_camera(t, k, last=True)
                stage = rehearsal.STATIONS[i]
                size = (1080, 960)
                chin = k.pose.point("head", (0, -0.095, -0.137))
                marks = project(camera, [point(stage, k.eyes), point(stage, chin)], size)[:, :2] / size
                self.assertTrue(((marks > 0.15) & (marks < 0.92)).all())
                # A line of sight can be blocked even when blade and head never touch.
                blade = foil(k.second).moved(stage @ k.actor.weapon)
                visible = project(camera, blade.vertices[:, :3], size)[:, :2] / size
                self.assertGreater(np.linalg.norm(visible - marks[0], axis=1).min(), 0.32)

    def test_suppressed_laughter_and_the_deep_bow(self):
        first = after.cast(0.31)
        answer = after.cast(1.31)
        for i, k in enumerate(first):
            spot = first[1].pose.point("ankle.R", (0, -0.154, -0.031))
            np.testing.assert_allclose(
                rehearsal.world(i, after.focus(first, i, 0.31)), rehearsal.world(1, spot), atol=2e-6
            )
        self.assertGreater(answer[0].expression.smile, 0.7)
        self.assertLess(answer[1].expression.smile, 0)
        self.assertGreater(after.cast(2.182)[1].expression.smile, 0.6)
        for t in (0, 0.324, 0.419, 0.562, 0.871, 1.011, 1.279):
            face = players.portrait(after.cast(t)[1])
            v = face.vertices[face.faces[: 27 * 320 * 2]]
            normal = normalize(np.cross(v[:, 1, :3] - v[:, 0, :3], v[:, 2, :3] - v[:, 0, :3]))
            self.assertGreater((normal[:, None] * normalize(v[:, :, 3:6])).sum(axis=-1).min(), 0.85)
