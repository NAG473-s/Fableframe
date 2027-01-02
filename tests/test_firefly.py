# SPDX-License-Identifier: Apache-2.0
"""Continuity of the five camera setups and their shared character performance."""

import unittest
from hashlib import sha256
from pathlib import Path

import numpy as np

from examples import firefly as study
from examples.firefly.costume import boot, hand, palm
from examples.firefly.firelight import legs, tripod
from examples.firefly.performance import LANDING, LAUNCH, REST, RIG, WALK, performance
from examples.firefly.portrait import eye, mouth, shapes
from fableframe import FrameRange, Material, SurfacePin, project, render
from fableframe.geometry import transform
from fableframe.production import Take


class FireflyTests(unittest.TestCase):
    def test_edit_has_no_overlapping_exposures(self):
        take = Take(study, study.SIZE, study.FPS)
        self.assertEqual(take.count, 180)
        self.assertEqual(len(RIG.joints), 179)
        self.assertEqual(len(study.EDIT.shots), 5)
        self.assertEqual(
            {p.name for p in Path(study.__file__).parent.glob("*.py")}, {"__init__.py", *study.SOURCES}
        )
        counts = []
        for i, shot in enumerate(study.EDIT.shots, 1):
            indices = FrameRange.shot(take, i).indices(take)
            counts.append(len(indices))
            for idx in indices:
                t = take.at(idx)
                for moment, _ in take.exposure(t).instants(t, take.fps, study.DURATION, take.cuts):
                    self.assertIs(study.EDIT.at(moment).shot, shot)
        self.assertEqual(counts, [42, 39, 33, 36, 30])

    def test_gaze_and_framing(self):
        for i in range(0, 180, 3):
            t = i / study.FPS
            a = performance(t)
            camera = study.camera_at(t, a)
            pos = project(camera, [a.bug, a.eyes], study.SIZE)
            xy = pos[:, :2] / study.SIZE
            self.assertTrue(((0.103 < xy[0]) & (xy[0] < 0.897)).all(), (i, xy))
            if study.EDIT.at(t).shot.name == "Touchdown":
                self.assertAlmostEqual(pos[0, 2], camera.focus)
            else:
                self.assertTrue(((0.16 < xy[1]) & (xy[1] < 0.84)).all(), (i, xy))
            # Both eyes should track during the near approach and the steep
            # ascent. Deliberately break eye contact for the glance at the palm.
            if 0.936 <= t <= 2.638 or t >= 3.015:
                for side in "LR":
                    eye = a.pose.matrix("eye." + side)
                    direction = a.bug - eye[:3, 3]
                    self.assertGreater(
                        -eye[:3, 1] @ direction / np.linalg.norm(direction),
                        np.cos(np.deg2rad(1)),
                        (i, side),
                    )

    def test_face_is_closed_at_the_edges_and_both_lids_cover_the_iris(self):
        for t in (0.0, 1.64, 3.2, 5.3, 5.937, 6.03):
            actor = performance(t)
            face = actor.face
            skin = shapes().deform(smile=max(0, face.smile), open=face.mouth.opening)
            original = len(skin.faces)
            parts = [mouth(skin, face)]
            for side, sign in ((-1, "R"), (1, "L")):
                blink = face.blink_left if side > 0 else face.blink_right
                direction = (
                    actor.pose.matrix("head")[:3, :3].T @ -actor.pose.matrix("eye." + sign)[:3, 1]
                )
                lid = eye(skin, side, direction[[0, 2]], blink, face.brows, face.smile)
                cornea = lid.vertices[:, 11] == Material.EYE
                self.assertEqual(cornea.any(), t != 5.937)
                parts.append(lid)
            self.assertLess(len(skin.faces), original)
            known = {row.tobytes() for row in skin.vertices[:, :9]}
            for mesh in parts:
                self.assertTrue(np.all(np.isfinite(mesh.vertices)))
                self.assertGreater(np.linalg.norm(mesh.vertices[:, 3:6], axis=1).min(), 0.99)
                # The outermost ring matches the deformed base skin down
                # to its positions, normals and pigment at every boundary.
                self.assertGreater(sum(row.tobytes() in known for row in mesh.vertices[:, :9]), 250)
        self.assertEqual(len(shapes().deform().faces), original)

    def test_farewell_keeps_the_expression_visible(self):
        for t in np.linspace(6.25, 7.499, 20):
            a = performance(t)
            camera = study.camera_at(t, a)
            head = a.pose.matrix("head")
            view = camera.eye - head[:3, 3]
            self.assertGreater(-head[:3, 1] @ view / np.linalg.norm(view), np.cos(np.deg2rad(31)))
            palm = project(camera, a.palm, study.SIZE)[:2] / study.SIZE
            self.assertTrue(((palm > 0.1) & (palm < 0.90)).all())

    def test_walking_contact_uses_the_rendered_sole(self):
        contacts = set()
        for i in range(0, 61, 2):
            a = performance(i / 24)
            feet = WALK.feet(a.distance, origin=(0, REST, 0))
            for sign, foot in feet.items():
                points = boot().vertices[:, :3]
                m = a.pose.matrix("ankle." + sign)
                height = (points * m[2, :3]).sum(axis=1).min() + m[2, 3]
                self.assertGreater(height, -0.003)
                if foot.contact:
                    self.assertLess(height, 0.003)
                    contacts.add(foot.contact)
        self.assertEqual(contacts, {"flat", "heel", "toe"})

    def test_landing_follows_the_moving_palm(self):
        offsets = []
        for t in (LANDING, 4.77, 5.18, 5.59, LAUNCH):
            a = performance(t)
            self.assertEqual(a.flight, 0)
            np.testing.assert_allclose(a.bug, a.palm, atol=1e-10)
            wrist = a.pose.matrix("wrist.L")
            offsets.append(wrist[:3, :3].T @ (a.bug - wrist[:3, 3]))
        np.testing.assert_allclose(offsets, np.broadcast_to(offsets[0], (5, 3)), atol=1e-6)
        for t in (LANDING - 0.33, LAUNCH + 0.33):
            a = performance(t)
            self.assertGreater(np.linalg.norm(a.bug - a.palm), 0.07)

    def test_tripod_steps_keep_support_and_follow_the_rendered_hand(self):
        support = []
        mesh = palm(1)
        original = mesh.vertices.copy()
        for t in np.linspace(LANDING, LAUNCH, 27):
            actor = performance(t)
            p = actor.pose
            wrist = p.matrix("wrist.L")
            axes = wrist[:3, :3] @ transform(rot=(85, 0, -31))[:3, :3]
            limb, feet = legs(actor, t, axes)
            self.assertTrue(np.isfinite(limb.vertices).all())
            np.testing.assert_allclose(
                feet, tripod(t) @ wrist[:3, :3].T + wrist[:3, 3], rtol=0, atol=1e-7
            )
            heights = []
            for x, y, z in tripod(t):
                pin = SurfacePin.cast(mesh, (x, -0.05, z), (0, 1, 0))
                heights.append(pin.point(mesh)[1] - y)
            self.assertGreater(min(heights), 0.00036)
            self.assertLess(max(heights), 0.0043)
            support.append(sum(value < 0.00048 for value in heights))
        self.assertEqual(min(support), 3)
        self.assertEqual(max(support), 6)
        model = hand(p, "L", feet)
        unshaded = hand(p, "L")
        self.assertLess((model.vertices[:, 6:9] - unshaded.vertices[:, 6:9]).min(), -0.18)
        np.testing.assert_array_equal(original, mesh.vertices)

    def test_transition_to_the_reach_has_no_pop(self):
        for t in (1.58, 1.7, 2.4, 3.54, LANDING, LAUNCH):
            a, b = (performance(t + x).pose for x in (-0.0001, 0.0001))
            for side in "LR":
                for joint in ("shoulder", "elbow", "wrist", "indexTip"):
                    name = joint + "." + side
                    self.assertLess(np.linalg.norm(a.matrix(name) - b.matrix(name)), 0.003, (t, name))

    def test_out_of_order_replay(self):
        def sample(t):
            mesh, cam, lighting = study.scene(t)
            self.assertTrue(np.isfinite(mesh.vertices).all())
            self.assertGreaterEqual(mesh.faces.min(), 0)
            self.assertLess(mesh.faces.max(), len(mesh.vertices))
            self.assertGreater(len(lighting.lamps), 1)
            image = render(mesh, cam, lighting, (54, 96), 1, False)
            self.assertGreater(float(np.std(image)), 25)
            return sha256(mesh.vertices).digest(), sha256(mesh.faces).digest(), image.tobytes()

        expected = sample(5.132)
        self.assertNotEqual(expected, sample(0.371))
        self.assertEqual(expected, sample(5.132))
