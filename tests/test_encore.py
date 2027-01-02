# SPDX-License-Identifier: Apache-2.0
"""Acting, framing and contact in the second performance of Test 663."""

import unittest
import wave

import numpy as np

from examples import sparring, test663
from examples.firefly import portrait as face
from examples.sliding_boot.boots import base
from examples.sliding_boot.players import shoulder
from examples.sliding_boot.silk import knot
from examples.sparring.check import weapons
from examples.sparring.king import eye
from examples.test663 import closeups, encore, gratitude
from examples.test663.cards import H, W, layout
from examples.test663.faces import portrait
from examples.test663.features import FacePose
from examples.test663.hair import beard
from examples.test663.wardrobe import boot, hands
from fableframe import merge, project, surface_contact
from fableframe.production import Take


class EncoreTests(unittest.TestCase):
    def test_scarf_settles_separately_for_each_closeup(self):
        self.assertIn("../sliding_boot/silk.py", encore.SOURCES)
        for start, end in ((-1.5, 0), (2.25, 136 / 24), (9.5, 13.25), (478 / 24, 24)):
            with self.subTest(start=start):
                trails = encore.close_trails(start, end)
                first = knot(closeups.take(start)[0])
                last = knot(closeups.take(np.nextafter(end, start))[0])
                for track in trails:
                    np.testing.assert_allclose(track.at(track.duration)[0], last, atol=1e-8)
                    np.testing.assert_allclose(track.at(0)[0], first, atol=1e-8)
                    self.assertAlmostEqual(track.duration, end - start)
                middle = (start + end) / 2
                actor = closeups.take(middle)[0]
                self.assertIsNone(
                    surface_contact(encore.scarf(actor, middle), weapons()[0].moved(actor.actor.weapon))
                )

    def test_share_the_released_titles_mix_and_edit(self):
        take = Take(encore, encore.SIZE, encore.FPS)
        self.assertEqual(take.count, 612)
        self.assertIs(encore.composite, test663.composite)
        self.assertEqual(take.render_time(0), -1.5)
        np.testing.assert_allclose(np.array(take.cuts) * 24, [36, 90, 172, 232, 264, 354, 426, 514])
        self.assertEqual(len(take.shot_keys()), 9)
        self.assertNotEqual(take.cache_key(), Take(test663, test663.SIZE, test663.FPS).cache_key())
        self.assertEqual(encore.AUDIO, test663.AUDIO)
        with wave.open(str(encore.AUDIO)) as wav:
            self.assertEqual(wav.getnframes() * take.fps, take.count * wav.getframerate())
        self.assertGreater(take.exposure(1.5 + 10.191).samples, take.exposure(1.5 + 3.99).samples)

    def test_camera_does_not_cut_into_the_other_performance(self):
        for frame in [147, 190, 216]:
            pair = sparring.partners(frame)
            a, b = (encore.action_camera((frame + delta) / 24, pair) for delta in [-0.001, 0.001])
            np.testing.assert_allclose(a.eye, b.eye, atol=0.001)
            np.testing.assert_allclose(a.target, b.target, atol=0.001)
        for frame in [136, 154, 180, 185, 195, 196, 206, 227]:
            pair = sparring.partners(frame)
            cam = encore.action_camera(frame / 24, pair)
            h, m = sparring.marks(pair)
            for focus in [h, m] if frame < 196 else [h]:
                x, y, _ = project(cam, focus, encore.SIZE)
                self.assertTrue(0.065 < x / 1080 < 0.935)
                self.assertTrue(0.185 < y / 1920 < 0.495)

    def test_read_the_actual_rotating_print(self):
        for t, card, x, y in [
            (-1.48, 0, 133, 454),
            (-0.55, 1, 270, 454),
            (9.81, 0, 133, 454),
            (11.21, 0, 361, 455),
            (12.343, 0, 361, 455),
        ]:
            k, c = closeups.take(t)
            p = closeups.focus(t, k, c)
            pose = layout(9.5 + (t + 1.5) * 1.09 / 1.5 if t < 0 else t, t < 0)[card]
            screen = project(c, p, (W, H))
            np.testing.assert_allclose(screen[:2], closeups.label(pose, x, y), atol=0.001)
            self.assertLess(screen[2], c.focus)
        np.testing.assert_allclose(closeups.label((10, 20, 540, 90), 273, 358), (67, 17))

    def test_closed_lips_and_vowels_land_on_the_dialogue(self):
        self.assertGreater(closeups.expression(3.846).mouth.roundness, 0.95)
        self.assertGreater(closeups.expression(4.256).mouth.opening, 0.8)
        self.assertEqual(closeups.expression(5.231).mouth.seal, 1)
        self.assertGreater(closeups.expression(5.303).mouth.spread, 0.9)
        self.assertGreater(gratitude.thanks(16.778)[0].action.tongue, 0.9)
        self.assertGreater(FacePose(gratitude.thanks(17.221)[0]).opening, 0.94)
        for t in (18.035, 18.112, 18.14):
            king = gratitude.thanks(t)[0]
            self.assertAlmostEqual(king.action.seal, 1)
            self.assertLess(FacePose(king).opening, 1e-5)
        self.assertGreater(FacePose(gratitude.thanks(18.225)[0]).opening, 0.8)
        for t in (16.486, 18.784):
            before, after = (FacePose(gratitude.thanks(t + dt)[0]).opening for dt in [-0.0001, 0.0001])
            self.assertLess(abs(after - before), 0.001)

    def test_follow_through_and_weapon_clearance(self):
        blade, disc, hammer = weapons()
        for t in [-1.282, 10.191]:
            k, _ = closeups.take(t)
            prop = disc.moved(k.actor.shield)
            swing = closeups.maul_frame(k.actor.shield, 0)
            hit = hammer.moved(swing)
            self.assertIsNone(surface_contact(prop, hit))
            self.assertIsNotNone(surface_contact(prop, hit.place(-0.015 * swing[:3, 1])))
        for t in [9.708, 9.75, 9.784, 9.83, 10.47, 10.648, 11.132, 11.43]:
            k, _ = closeups.take(t)
            self.assertIsNone(surface_contact(blade.moved(k.actor.weapon), shoulder(k.pose, -1, "R")))

    def test_both_eyes_aim_at_the_same_mark_and_the_feet_remain_planted(self):
        for t in [
            -1.411,
            -0.679,
            3.643,
            4.876,
            9.97,
            10.453,
            12.213,
            13.54,
            14.379,
            15.062,
            16.962,
            17.209,
            18.999,
            20.111,
            21.454,
            23.321,
        ]:
            if 13.25 <= t < 478 / 24:
                actor, cam, _ = gratitude.thanks(t)
                target = gratitude.destination(t, actor, cam)
                shoe = boot(True)[0]
            else:
                k, cam = closeups.take(t)
                actor = k.actor
                target = closeups.focus(t, k, cam)
                shoe = base(False)
            for sign in "LR":
                p = actor.pose
                eye = p.matrix("eye." + sign)
                ray = target - eye[:3, 3]
                np.testing.assert_allclose(ray / np.linalg.norm(ray), -eye[:3, 1], atol=2e-5)
                ankle = p.matrix("ankle." + sign)
                self.assertAlmostEqual(
                    np.min(shoe.vertices[:, :3] @ ankle[2, :3]) + ankle[2, 3], 0, places=5
                )
                wrist = p.matrix("wrist." + sign)
                elbow = p.matrix("elbow." + sign)
                self.assertGreater(wrist[:3, 2] @ elbow[:3, 2], np.cos(np.deg2rad(22)))

    def test_wave_towards_camera_clear_of_beard_and_edge(self):
        tips = []
        for t in [14.492, 16.528, 16.86, 17.121, 17.708, 18.047, 18.409, 19.065, 19.251, 19.811]:
            actor, cam, _ = gratitude.thanks(t)
            p = actor.pose
            hand = hands(actor, 1, "L")
            hair = merge([chunk.deform(p) for chunk in beard()])
            self.assertIsNone(surface_contact(hand, hair))
            if 16.83 <= t <= 19.27:
                x = project(cam, hand.vertices[:, :3], encore.SIZE)[:, 0]
                self.assertLess(x.max(), 1079)
                self.assertGreater(x.min(), 540)
                if t < 19.1:
                    palm = p.matrix("wrist.L")
                    self.assertGreater(palm[1, 1], 0.79)
                    tips.append(p.point("middleTip.L"))
        self.assertGreater(np.ptp(np.array(tips)[:, 0]), 0.24)

    def test_corner_triangles_keep_their_winding_through_frown_and_blink(self):
        def check(mesh, faces):
            a, b, c = mesh.vertices[faces, :3].transpose(1, 0, 2)
            self.assertTrue(np.all(np.cross(b - a, c - a)[:, 1] > 0))

        dialogue = [closeups.take(t)[0] for t in (2.49, 2.54, 2.68, 2.73, 2.85, 2.93)]
        braced = [sparring.partners(f).brin for f in (154.25, 155, 155.75)]
        for knight in dialogue + braced:
            e = knight.expression
            skin = face.shapes(42).deform(
                smile=max(0, e.smile), open=e.mouth.opening * (1 - e.mouth.seal)
            )
            face.facial_motion(skin, e, 1)
            lips = face.mouth(skin, e)
            # Lip rolls plus the band that connects them to the cheeks.
            check(lips, lips.faces[(lips.faces < 409 * 39).all(axis=1)])
            loops = lips.vertices[: 409 * 39].reshape(39, 409, -1)
            np.testing.assert_array_equal(loops[17], loops[18])

        for t in (14.225, 14.33, 14.375, 14.39, 14.42, 14.45):
            rig = FacePose(gratitude.thanks(t)[0])
            for side, rim in zip((-1, 1), portrait()[1:3], strict=True):
                lid, skin = eye(rig, side, rim)[-4:-2]
                check(lid, lid.faces)
                check(skin, skin.faces)
                np.testing.assert_array_equal(skin.vertices[-len(rim.u) :, :3], rim.points)

    def test_pigment_tracks_the_flash_without_moving_the_cornea(self):
        # Brin sees a second flash at 13 s. Check recovery before the next stimulus.
        for take, t, recovered in (
            (closeups.PUPIL, 10.191, 12.52),
            (gratitude.PUPIL, 13.634, 16.8),
        ):
            self.assertEqual(take.at(t + 0.1), take.at(t))
            self.assertGreater(take.at(t + 0.43) - take.at(t), 0.086)
            self.assertLessEqual(take.at(recovered), take.at(t) + 0.01)
        self.assertGreater(closeups.PUPIL.at(13.35) - closeups.PUPIL.at(12.52), 0.16)
        self.assertAlmostEqual(closeups.take(10.61)[0].pupil, closeups.PUPIL.at(10.61))
        for t in (13.96, 14.61, 15.38, 16.75, 18.291):
            rig = FacePose(gratitude.thanks(t)[0])
            for side, rim in zip((-1, 1), portrait()[1:3], strict=True):
                baseline = eye(rig, side, rim)[0].vertices
                changed = eye(rig, side, rim, pupil=gratitude.PUPIL.at(t))[0].vertices
                np.testing.assert_array_equal(changed[:, :9], baseline[:, :9])
                r0 = np.linalg.norm(baseline[:, 9:11], axis=1)
                r1 = np.linalg.norm(changed[:, 9:11], axis=1)
                np.testing.assert_array_equal(r0[r0 > 0.96], r1[r0 > 0.96])
                if t == 14.61:
                    self.assertLess((r1 < 0.54).sum(), 0.83 * (r0 < 0.54).sum())
                if t == 18.291:
                    self.assertGreater((r1 < 0.54).sum(), (r0 < 0.54).sum())

    def test_pupil_extremes_preserve_iris_order(self):
        radial = np.linspace(0, 1.3, 8193)
        uv = np.column_stack([radial, np.zeros_like(radial)])
        for k in (-0.33, -0.141, 0, 0.136, 0.37, 0.4):
            altered = face.pupil_uv(uv, radial, k)
            self.assertGreater(np.diff(altered[:, 0]).min(), 0)
            np.testing.assert_array_equal(altered[radial >= 0.95], uv[radial >= 0.95])
        for k in (-0.34, 0.41, np.nan):
            with self.assertRaises(ValueError):
                face.pupil_uv(uv, radial, k)

    def test_no_hammer_flip_on_the_downstroke(self):
        hammer = weapons()[2]
        before = None
        for t in np.arange(13.45, 14.93, 1 / 24):
            actor, _, _ = gratitude.thanks(t)
            frame = actor.weapon
            self.assertGreater((hammer.vertices[:, :3] @ frame[2, :3]).min() + frame[2, 3], 0.3)
            if before is not None:
                dot = np.trace(before.T @ frame[:3, :3])
                self.assertGreater(dot, 1 + 2 * np.cos(np.deg2rad(9)))
            before = frame[:3, :3]
