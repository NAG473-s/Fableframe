# SPDX-License-Identifier: Apache-2.0
"""Second fittings, mutual eyelines, hand grips and the independent rehearsals."""

import unittest
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np

from examples.firefly.portrait import eye, shapes
from examples.sliding_boot import rehearsal as study
from examples.sliding_boot.fencing import TIP, buckler, foil
from examples.sliding_boot.motion import CONTACT, STOP, heel, reaction, strike
from examples.sliding_boot.players import (
    clothes,
    fitting,
    hair,
    kerchief,
    likeness,
    player,
    portrait,
    shoulder,
    suit,
)
from examples.test663.actors import KNIGHT, Action, animate, grip_axes
from examples.test663.props import point
from fableframe import Expression, Material, Mouth, project, surface_contact
from fableframe.biped import SIDES
from fableframe.geometry import normalize
from fableframe.production import Take


class RehearsalTests(unittest.TestCase):
    def test_existing_drill_preserves_heel_slide_and_local_grips(self):
        for second in (False, True):
            body, rig = fitting(second)
            for t in (0.25, 0.62, 0.98, CONTACT, 1.422, STOP, 2.26, 2.523, 2.9):
                original = strike(t, second)
                before = original.pose.world.copy()
                knight = player(original, second)
                a = knight.actor
                self.assertIsNot(rig, KNIGHT)
                self.assertIs(knight.pose.skeleton, rig)
                self.assertIs(a.body, body)
                self.assertAlmostEqual(heel(original), heel(a), places=5)
                for side, sign in SIDES:
                    ankle = "ankle." + sign
                    np.testing.assert_allclose(
                        knight.pose.matrix(ankle), original.pose.matrix(ankle), atol=2e-6
                    )
                    wrist = knight.pose.matrix("wrist." + sign)
                    hilt = a.weapon if side < 0 else a.shield
                    np.testing.assert_allclose(
                        hilt[:3, 3], point(wrist, np.array([0, -0.24, -0.772]) * body.palm), atol=1e-6
                    )
                    np.testing.assert_allclose(hilt[:3, :3] @ grip_axes(side), wrist[:3, :3], atol=1e-6)
                np.testing.assert_array_equal(original.pose.world, before)
        with self.assertRaises(ValueError):
            player(animate(Action(), 1, king=True), True)

    def test_index_and_flag_share_the_same_bind_skeleton(self):
        for i in range(2):
            self.assertIs(fitting(i)[1], fitting(bool(i))[1])
            k = player(strike(1.42, bool(i)), i)
            self.assertTrue(len(hair(k, 1.42).faces))

    def test_same_motion_two_different_performers(self):
        a, b = (fitting(who) for who in (False, True))
        self.assertEqual(len(a[1].joints), len(KNIGHT.joints))
        self.assertEqual(len(b[1].joints), len(KNIGHT.joints))
        self.assertGreater(b[0].head - a[0].head, 0.08)
        for body, _ in [a, b]:
            self.assertGreater((body.head + body.head_radius) / (body.head_radius * 2), 5.83)
        profile = np.array([[0.37, -0.7, -0.633], [0.14, -1.11, -0.31], [0.59, -0.712, -0.41]])
        narrow, wide = (likeness(profile, second) for second in (False, True))
        self.assertGreater(wide[0, 0] - narrow[0, 0], 0.053)
        self.assertGreater(wide[1, 0] - narrow[1, 0], 0.024)
        self.assertGreater(wide[2, 0] - narrow[2, 0], 0.04)
        self.assertIsNot(kerchief(True), kerchief(False))

    def test_tavi_holds_one_corner_before_laughing(self):
        skeptical, restrained, laugh = (study.cast(t)[1].expression for t in (1.648, 2.121, 2.612))
        self.assertGreater(skeptical.asymmetry, 0.6)
        self.assertLess(abs(skeptical.corners), 0.05)
        self.assertGreater(skeptical.furrow, restrained.furrow)
        self.assertLess(restrained.corners, -0.58)
        self.assertEqual(restrained.mouth.seal, 1.0)
        self.assertGreater(laugh.smile, 0.5)
        self.assertGreater(laugh.squint, 0.3)
        self.assertEqual(laugh.mouth.seal, 0.0)

    def test_actor_looks_at_the_partner_before_both_turn_away(self):
        for t in (
            0,
            0.457,
            0.578,
            0.746,
            1.0,
            1.065,
            1.23,
            1.313,
            1.622,
            2.14,
            2.626,
            2.913,
            3.082,
            3.519,
            3.567,
            3.819,
            3.846,
            4.14,
            4.72,
        ):
            actors = study.cast(t)
            camera = study.camera_at(t, actors)
            for i, k in enumerate(actors):
                aim = study.focus(actors, i, t)
                for sign in ("R", "L"):
                    orbit = k.pose.matrix("eye." + sign)
                    sight = normalize(aim - orbit[:3, 3])
                    np.testing.assert_allclose(normalize(-orbit[:3, 1]), sight, atol=3e-6)
                if t in (1.23, 1.622, 2.626, 3.082):
                    np.testing.assert_allclose(
                        study.world(i, aim), study.world(1 - i, actors[1 - i].eyes), atol=2e-7
                    )
                if (1.25 <= t < 2.75) == bool(i) or t >= 3.75:
                    pos = project(camera, study.world(i, k.eyes), study.SIZE)[:2] / study.SIZE
                    self.assertTrue(np.all((pos > 0.115) & (pos < 0.895)), (t, pos))
                    self.assertTrue(0.35 < pos[1] < 0.53)
        left, right = study.cast(2.51)
        self.assertGreater(right.expression.blink_left, 0.98)
        self.assertLess(left.expression.blink_left, 0.02)
        self.assertGreater(right.expression.mouth.opening, left.expression.mouth.opening + 0.15)

    def test_foil_clears_the_other_shield_and_the_face(self):
        for t in (0, 0.361, 0.927, 1.113, 2.53, 3.341, 3.81, 4, 4.21, 4.289, 4.421, 4.643, 4.75):
            knights = study.cast(t)
            for i, k in enumerate(knights):
                weapon = study.STATIONS[i] @ k.actor.weapon
                blade = foil(k.second).moved(weapon).vertices[:, :3]
                tip = point(weapon, TIP)
                self.assertGreater(tip[2], 0.416)
                shield = study.STATIONS[1 - i] @ knights[1 - i].actor.shield
                v = buckler().vertices
                boss = point(shield, v[v[:, 1].argmin(), :3])
                self.assertGreater(np.linalg.norm(blade - boss, axis=1).min(), 0.39)
                partner = study.world(1 - i, knights[1 - i].eyes)
                self.assertGreater(np.linalg.norm(blade - partner, axis=1).min(), 0.8)
                self.assertGreater(blade[:, 2].min(), 0.416)

    def test_pauldrons_stay_on_the_sleeve_and_clear_the_rolled_collar(self):
        for t in (0, 0.638, 1.58, 2.75, 3.218, 4.13):
            for knight in study.cast(t):
                p = knight.pose
                _, _, collar, layers = clothes(knight.second)
                scarf = collar.moved(p.deform_matrix("T2"))
                for i, (side, sign) in enumerate(SIDES):
                    with self.subTest(t=t, second=knight.second, arm=sign):
                        shell = shoulder(p, side, sign)
                        sleeve = layers[2 + 2 * i].deform(p)
                        self.assertIsNone(surface_contact(shell, scarf))
                        self.assertIsNotNone(surface_contact(shell, sleeve))

    def test_outer_lid_keeps_its_winding_on_both_fitted_faces(self):
        for side in (-1, 1):
            for blink in (0, 0.96, 0.99949, 1):
                for up in (-0.56, 0.385):
                    lid = eye(shapes().deform(), side, np.array([0.27, up]), blink, 0.24, 0.54)
                    v = lid.vertices
                    start = np.flatnonzero(v[:, 11] == Material.COMPLEXION)[0]
                    stop = start + 273 * 43
                    faces = lid.faces[(lid.faces < stop).all(axis=1)]
                    for second in (False, True):
                        points = likeness(v[:stop, :3].astype(float), second).astype(np.float32)
                        a, b, c = points[faces].transpose(1, 0, 2)
                        self.assertGreater(np.cross(b - a, c - a)[:, 1].min(), 0)

    def test_brins_bridge_chin_and_resting_eye_line(self):
        samples = np.array(
            [
                (0.0, -0.981, -0.092),
                (0.0, -0.937, -0.796),
                (-0.341, -0.833, -0.042),
                (0.341, -0.833, -0.042),
            ]
        )
        nose, chin, right, left = likeness(samples, False)
        self.assertLess(nose[1], samples[0, 1] - 0.071)
        self.assertLess(chin[1], samples[1, 1] - 0.061)
        self.assertGreater(right[2] - left[2], 0.008)
        self.assertLess(right[2] - left[2], 0.017)

    def test_open_lids_contain_iris_and_closed_lids_do_not(self):
        for second in (False, True):
            source = reaction(1.43, second)
            k = player(source, second, expression=Expression(smile=0.3), target=(0.012, -1.43, 1.44))
            face = portrait(k)
            v = face.vertices
            self.assertTrue(np.isfinite(v).all())
            self.assertGreater(np.count_nonzero(v[:, 11] == Material.CORNEA), 8000)
            closed = replace(k, expression=Expression(blink_left=1, blink_right=1, mouth=Mouth(0.36)))
            self.assertFalse(np.any(portrait(closed).vertices[:, 11] == Material.CORNEA))
            # The first 27 rings span the chin, throat and nape.
            ring = v[face.faces[: 27 * 320 * 2], :6]
            a, b, c = ring[:, :, :3].transpose(1, 0, 2)
            normals = normalize(np.cross(b - a, c - a))
            dots = (normals[:, None] * normalize(ring[:, :, 3:6])).sum(axis=-1)
            self.assertGreater(dots.min(), 0.9)

    def test_out_of_order_fittings_keep_costumes_and_grooms_independent(self):
        def sample(t, second):
            a = study.performance(t, second)
            digest = sha256()
            for layer in (suit(a), hair(a, t)):
                self.assertTrue(np.isfinite(layer.vertices).all())
                self.assertTrue(0 <= layer.faces.min() <= layer.faces.max() < len(layer.vertices))
                digest.update(layer.vertices)
                digest.update(layer.faces)
            return digest.digest()

        one = sample(0.411, False)
        two = sample(3.128, True)
        self.assertNotEqual(one, two)
        self.assertEqual(sample(0.411, False), one)
        self.assertEqual(sample(3.128, True), two)

    def test_rehearsal_is_an_independent_take(self):
        take = Take(study, study.SIZE, study.FPS)
        self.assertEqual(take.count, 114)
        self.assertEqual(take.cuts, (1.25, 2.75, 3.75))
        root = Path(study.__file__).parent
        for path in study.SOURCES:
            self.assertTrue((root / path).is_file())
        self.assertIn("players.py", study.SOURCES)
        self.assertIn("../firefly/portrait.py", study.SOURCES)
        self.assertIsInstance(take.cache_key(), str)
