# SPDX-License-Identifier: Apache-2.0
"""A complete performance with reacting partners, precise strikes and planted feet."""

import unittest
from pathlib import Path

import numpy as np

from examples import sparring as study
from examples.sparring.acting import look
from examples.sparring.check import check_pose, check_scarf, check_surfaces, equipment
from examples.sparring.footwork import targets
from examples.sparring.king import eye
from examples.test663.duel import BLOCK, COUNTER, A, B
from examples.test663.faces import portrait
from examples.test663.features import FacePose
from fableframe import Material, project, surface_contact
from fableframe.production import Take


class RehearsalTests(unittest.TestCase):
    def test_silk_clears_the_glove_and_sword_as_brin_gets_back_up(self):
        self.assertIn("../sliding_boot/silk.py", study.SOURCES)
        for f in (157.0, 170.5, 194.5, 210.75, 211.5, 216.25, 217, 222):
            with self.subTest(f=f):
                check_scarf(f, study.partners(f))

    def test_six_independently_addressable_shots(self):
        take = Take(study, study.SIZE, study.FPS)
        self.assertEqual(take.count, 156)
        np.testing.assert_allclose(np.array(take.cuts) * 24, (20, 33, 76, 102, 134))
        root = Path(study.__file__).parent
        for path in study.SOURCES:
            self.assertTrue((root / path).is_file())
        self.assertIn("footwork.py", study.SOURCES)
        self.assertIn("../sliding_boot/motion.py", study.SOURCES)
        self.assertIsInstance(take.cache_key(), str)
        for f in [116, 141, 154, 180, 205, 231, 261]:
            pair = study.partners(f)
            cam = study.camera(f, pair)
            h, k = study.marks(pair)
            focus = pair.hammer if f in (BLOCK, COUNTER) else h if 134 <= f < 216 or f >= 248 else k
            x, y, z = project(cam, focus, study.SIZE)
            self.assertTrue(0.25 < x / study.SIZE[0] < 0.82)
            self.assertTrue(0.28 < y / study.SIZE[1] < 0.68)
            self.assertLess(abs(z - cam.focus), 0.55)
            self.assertGreaterEqual(study.exposure((f - 114) / 24).samples, 10)

    def test_block_gives_and_counter_meets_the_blade(self):
        for f in (154, 154.25, 155.5, 156, 156.875, 157, 180):
            pair = study.partners(f)
            other = pair.edge if f == COUNTER else pair.shield
            np.testing.assert_allclose(pair.hammer, other, atol=3e-6)
            if f != COUNTER:
                normal = (A @ pair.brin.actor.shield)[:3, 1]
                hammer = (B @ pair.mallow.weapon)[:3, 1]
                self.assertAlmostEqual(normal @ hammer, -1, places=5)
        self.assertGreater(study.partners(154).shield[2] - study.partners(157).shield[2], 0.18)

    def test_fifteen_millimetres_of_extra_follow_through_are_detected(self):
        for f in (BLOCK, COUNTER):
            pair = study.partners(f)
            blade, disc, hammer = equipment(pair)
            prop = disc if f == BLOCK else blade
            self.assertIsNone(surface_contact(hammer, prop))
            too_far = hammer.place(-0.015 * (B @ pair.mallow.weapon)[:3, 1])
            self.assertIsNotNone(surface_contact(too_far, prop))

    def test_grips_weights_eye_lines_and_clearance_between_frames(self):
        for f in (
            114,
            136.75,
            149.5,
            155,
            162,
            165.75,
            166.5,
            177.52,
            180,
            183.5,
            184.25,
            189.5,
            205.25,
            208.5,
            214,
            228,
            249,
            269.8,
        ):
            pair = study.partners(f)
            check_pose(f, pair)
            check_surfaces(f, pair, full=f in (162, 166.5, 214))

    def test_catch_the_weight_before_pushing_off(self):
        for start, end, king in [(173, 184, False), (176, 196, True)]:
            for f in np.arange(start, end, 0.5):
                pair = study.partners(f)
                actor = pair.mallow if king else pair.brin.actor
                feet = targets(f, actor)
                self.assertTrue(feet["R"].contact or feet["L"].contact)
        self.assertEqual(targets(177.75, study.partners(177.75).brin.actor)["R"].contact, "toe")
        self.assertEqual(targets(177.75, study.partners(177.75).brin.actor)["L"].contact, "heel")

    def test_miss_then_recognition_and_an_answer(self):
        duck = study.partners(206)
        self.assertGreater(duck.brin.expression.blink_left, 0.99)
        self.assertLess(duck.brin.expression.smile, 0)
        check = study.partners(226)
        self.assertGreater(np.linalg.norm(look(check, 226)[1] - study.marks(check)[0]), 1)
        for f in (120, 249, 262):
            pair = study.partners(f)
            np.testing.assert_allclose(look(pair, f), study.marks(pair)[::-1], atol=1e-6)
        answer = study.partners(260)
        self.assertGreater(answer.brin.expression.smile, 0.8)
        self.assertGreater(answer.mallow.action.mood, 0.8)

    def test_eyelids_wrap_without_folding_or_reversing_winding(self):
        for f in (114, 127.51, 128.33, 128.8, 129.44, 154.8, 183.17, 211, 235.83, 247):
            actor = study.partners(f).mallow
            for side, rim in zip((-1, 1), portrait()[1:3], strict=True):
                parts = eye(FacePose(actor), side, rim)
                lid, skin = parts[-4:-2]
                meshes = [(lid, 1), (skin, 1)]
                if len(parts) == 5:
                    self.assertTrue(np.all(parts[0].vertices[:, 11] == Material.CORNEA))
                    meshes.append((parts[0], -1))
                if f == 128.33:
                    self.assertEqual(len(parts), 4)
                for mesh, sign in meshes:
                    a, b, c = mesh.vertices[mesh.faces, :3].transpose(1, 0, 2)
                    normal = np.cross(b - a, c - a)
                    self.assertTrue(np.all(sign * normal[:, 1] > 0))
