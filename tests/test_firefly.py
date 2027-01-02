# SPDX-License-Identifier: Apache-2.0
"""Continuity of the five camera setups and their shared character performance."""

import itertools
import unittest
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np

from examples import firefly as study
from examples.firefly.costume import (
    CLASP,
    SATCHEL,
    arm,
    boot,
    coat,
    cuff_frame,
    ribbon,
    satchel_frame,
)
from examples.firefly.firelight import legs, tripod
from examples.firefly.hands import PERCH, hand, landing_patch, palm
from examples.firefly.performance import (
    LANDING,
    LAUNCH,
    PUPIL,
    REST,
    RIG,
    WALK,
    performance,
    respiration,
)
from examples.firefly.portrait import (
    BAND_HEIGHT,
    GROOM_SCALE,
    RADIUS,
    band_center,
    band_radius,
    curls,
    ear,
    eye,
    facial_motion,
    jawline,
    mouth,
    pendant_frame,
    shapes,
    sway,
    throat,
)
from fableframe import Expression, FrameRange, Material, Mouth, SurfacePin, merge, project, render
from fableframe.geometry import surface, transform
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

    def test_she_checks_the_actual_landing_spot_with_both_eyes(self):
        pin = SurfacePin.cast(palm(1), PERCH, (0, 1, 0), reach=0.034)
        np.testing.assert_allclose(pin.point(palm(1)), landing_patch(), atol=1e-8)
        for t in (2.767, 2.79, 2.81, 2.839, 2.856):
            a = performance(t)
            site = a.pose.point("wrist.L", landing_patch())
            # The hand is already high enough to be in the frame and the
            # beetle is still well above the fingers.
            self.assertGreater(a.bug[2] - site[2], 0.21)
            uv = project(study.camera_at(t, a), [site], study.SIZE)[0, :2] / study.SIZE
            self.assertTrue(((uv > 0.18) & (uv < 0.82)).all())
            for sign in "LR":
                eye = a.pose.matrix("eye." + sign)
                toward = site - eye[:3, 3]
                np.testing.assert_allclose(-eye[:3, 1], toward / np.linalg.norm(toward), atol=1e-6)

    def test_short_fixations_follow_the_beetle_through_its_turn(self):
        # Recover each sightline in the same rotating space used by the
        # lantern mesh. Check both the hold and the shift to the other side.
        for t, spot in (
            (4.791, (0.7, -1.5, 0.8)),
            (4.956, (0.2, 2.3, -0.3)),
            (5.210, (0.2, 2.3, -0.3)),
            (5.410, (-1.9, -0.3, 1.3)),
            (5.743, (-1.9, -0.3, 1.3)),
            (5.854, (0.7, -1.5, 0.8)),
        ):
            a = performance(t)
            for sign in "LR":
                eye = a.pose.matrix("eye." + sign)
                direction = a.axes.T @ -eye[:3, 1]
                origin = a.axes.T @ (eye[:3, 3] - a.bug) * 1000
                miss = np.linalg.norm(np.cross(direction, spot - origin))
                self.assertLess(miss, 0.001, (t, sign))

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
                cornea = lid.vertices[:, 11] == Material.CORNEA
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

    def test_facial_surfaces_do_not_turn_inside_out(self):
        def check(mesh, columns, rows, inner):
            # In head space every triangle on the front chart should
            # cover a positive area, even when the lid is almost closed.
            v = mesh.vertices
            start = np.flatnonzero(v[:, 11] == Material.COMPLEXION)[0]
            end = start + columns * rows
            faces = mesh.faces[(mesh.faces < end).all(axis=1)]
            a, b, c = v[faces, :3].transpose(1, 0, 2)
            self.assertTrue(np.all(np.cross(b - a, c - a)[:, 1] > 0))
            rings = v[start:end].reshape(rows, columns, 12)
            np.testing.assert_array_equal(rings[inner - 1], rings[inner])
            self.assertGreater((rings[1:, :, 3:6] * rings[:-1, :, 3:6]).sum(axis=2).min(), 0.4)

        for t in (0, 1.84, 5.19, 6.46, 7.5):
            expression = performance(t).face
            skin = shapes().deform(smile=max(0, expression.smile), open=expression.mouth.opening)
            check(mouth(skin, expression), 409, 39, 18)
        for side in (-1, 1):
            for blink in (0, 0.5, 0.91, 0.99, 0.999, 0.99949, 0.99999, 1):
                skin = shapes().deform(smile=0.64)
                check(eye(skin, side, np.array([-0.31, 0.27]), blink, 0.29, 0.64), 273, 43, 22)

    def test_inner_corner_shares_the_lens_edge_and_shrinks_with_the_blink(self):
        for side in (-1, 1):
            area = []
            for blink in (0, 0.62, 0.98, 0.99949, 1):
                skin = shapes().deform(smile=0.46)
                mesh = eye(skin, side, np.array([0.24, -0.07]), blink, 0.21, 0.46)
                v = mesh.vertices
                lens = v[v[:, 11] == Material.CORNEA, :3]
                corner = v[v[:, 11] == Material.SKIN, :3]
                if blink == 1:
                    self.assertFalse(len(corner) or len(lens))
                    continue
                edge = {row.tobytes() for row in lens}
                shared = [row for row in corner if row.tobytes() in edge]
                self.assertEqual(len(shared), 37)
                self.assertLess((side * corner[:, 0]).max(), 0.21)
                tris = mesh.faces[(v[mesh.faces, 11] == Material.SKIN).all(axis=1)]
                a, b, c = v[tris, :3].transpose(1, 0, 2)
                signed = np.cross(b - a, c - a)[:, 1]
                self.assertGreater(signed.min(), 0)
                area.append(signed.sum())
                self.assertGreater(np.linalg.norm(v[:, 3:6], axis=1).min(), 0.99)
            self.assertTrue(np.all(np.diff(area) < 0))
            self.assertLess(area[-1] / area[0], 0.001)

    def test_brow_follows_the_moving_forehead_and_eyelid(self):
        def sample(side, offset):
            base = shapes().deform()
            base.vertices[:, 1] += offset
            mesh = eye(base, side, np.array([0.042, 0.12]), 0.24, 0.69, 0.28, furrow=0.13)
            hair = mesh.vertices[mesh.vertices[:, 11] == Material.HAIR]
            # Both brow arches include the front of the forehead at their peak.
            return hair[hair[:, 2] > 0.224, :3]

        for side in (-1, 1):
            rest = sample(side, 0)
            forward = sample(side, -0.009)
            self.assertGreater(len(rest), 120)
            np.testing.assert_allclose(
                forward - rest, np.broadcast_to([0, -0.009, 0], rest.shape), atol=3e-6
            )

    def test_complexion_is_attached_to_the_face_and_continues_across_the_lids(self):
        base = shapes().deform()
        smile = shapes().deform(smile=0.93, open=0.65)
        np.testing.assert_array_equal(smile.vertices[:, 6:], base.vertices[:, 6:])
        v = base.vertices
        self.assertTrue(np.all(v[:, 11] == Material.COMPLEXION))
        self.assertGreater(v[:, 9].min(), 0.08)
        self.assertLess(v[:, 9].max(), 0.85)
        self.assertLess(v[:, 9].min(), 0.26)
        self.assertGreater(v[:, 9].max(), 0.48)
        self.assertGreater(v[:, 10].max(), 0.49)
        rim = {row.tobytes() for row in v}
        for side in (-1, 1):
            lid = eye(base, side, np.array([0.29, -0.18]), 0.97, 0.61, 0.74)
            matches = sum(row.tobytes() in rim for row in lid.vertices)
            self.assertGreaterEqual(matches, 273)
        self.assertGreaterEqual(
            sum(row.tobytes() in rim for row in mouth(base, performance(0).face).vertices), 409
        )

    def test_breath_moves_the_nose_without_sliding_pigment(self):
        held, intake = (performance(t).face for t in (4.303, 6.158))
        self.assertGreater(intake.flare, held.flare + 0.53)
        self.assertLess(intake.squint, held.squint)
        face = shapes().deform()
        rest = facial_motion(shapes().deform(), held)
        flex = facial_motion(face, replace(held, flare=intake.flare))
        before, after = rest.vertices, flex.vertices
        np.testing.assert_array_equal(before[:, 6:], after[:, 6:])
        n = before[:, :3]
        displacement = after[:, :3] - n
        for sign in (-1, 1):
            wing = (abs(n[:, 2] + 0.319) < 0.04) & (abs(n[:, 0] - sign * 0.123) < 0.07)
            self.assertGreater((sign * displacement[wing, 0]).max() * RADIUS, 0.001)
        np.testing.assert_array_equal(displacement[n[:, 2] > 0.63], 0)
        np.testing.assert_allclose(np.linalg.norm(after[321:-321, 3:6], axis=1), 1, atol=1e-5)

    def test_lip_corner_diagonals_support_a_seal(self):
        for smile, bias in ((-0.18, -0.622), (-0.16, 0.52), (0.32, -0.27), (0.69, 0.38)):
            for seal in (0.985, 0.99999, 1):
                expression = Expression(smile=smile, smile_bias=bias, mouth=Mouth(0.11, seal=seal))
                skin = shapes().deform(smile=max(0, smile), open=0.11 * (1 - seal))
                lips = mouth(facial_motion(skin, expression), expression)
                faces = lips.faces[(lips.faces < 409 * 18).all(axis=1)]
                a, b, c = lips.vertices[faces, :3].transpose(1, 0, 2)
                self.assertGreater(np.min(np.cross(b - a, c - a)[:, 1]), 1e-9)

    def test_palm_leaves_room_for_the_smile_and_surprise(self):
        # Check the on-screen distance from the actual fingers to each
        # eye, cheek, lip corner and the nose throughout the close-up.
        landmarks = [
            (0, -1.142, -0.31),
            (0, -0.99, -0.52),
        ]
        for sign in (-1, 1):
            landmarks.extend([(sign * 0.26, -0.984, -0.52), (sign * 0.49, -0.806, -0.31)])
        for frame in range(114, 150):
            t = frame / study.FPS
            a = performance(t)
            camera = study.camera_at(t, a)
            points = [a.pose.point("eye." + sign) for sign in "LR"]
            points.extend(a.pose.point("head", np.multiply(mark, RADIUS)) for mark in landmarks)
            fingers = hand(a.pose, "L").vertices[:, :3]
            pixels = project(camera, fingers, study.SIZE)[:, :2]
            for pt in project(camera, points, study.SIZE)[:, :2]:
                self.assertGreater(np.linalg.norm(pixels - pt, axis=1).min(), 20, (frame, pt))

    def test_jaw_and_neck_share_skin_through_the_steep_upward_glance(self):
        for t in (0.28, 1.74, 3.2, 4.31, 5.19, 5.76, 6.24, 6.92, 7.35, 7.5):
            actor = performance(t)
            p = actor.pose
            face = actor.face
            skin = shapes().deform(smile=max(0, face.smile), open=face.mouth.opening)
            grid = skin.vertices.reshape(193, 321, 12)
            lip = grid[28:64, 74:247].copy()
            throat(skin, p)
            np.testing.assert_array_equal(grid[28:64, 74:247], lip)
            np.testing.assert_allclose(grid[:65, 0, :9], grid[:65, -1, :9], atol=1e-6)
            # Follow the lower rim in neck space as the head turns.
            m = p.matrix("head")
            base = grid[0, :, :3] * RADIUS @ m[:3, :3].T + m[:3, 3]
            local = (base - p.point("neck")) @ p.matrix("chest")[:3, :3]
            np.testing.assert_allclose(local[:, 2], -0.089, atol=1e-6)
            # Check every lower triangle, including the nape in a deep bend.
            v = skin.vertices[skin.faces[: 64 * 320 * 2], :6]
            a, b, c = v[:, :, :3].transpose(1, 0, 2)
            normal = np.cross(b - a, c - a)
            self.assertGreater(np.linalg.norm(normal, axis=1).min(), 1e-6, t)
            self.assertGreater((normal[:, None, :] * v[:, :, 3:6]).sum(axis=2).min(), 0, t)

    def test_round_chin_follows_the_open_mouth_and_meets_the_neck(self):
        for t in (0.41, 2.79, 4.38, 5.21, 6.197, 7.47):
            actor = performance(t)
            e = actor.face
            skin = shapes().deform(smile=max(0, e.smile), open=e.mouth.opening)
            facial_motion(skin, e)
            throat(skin, actor.pose)
            lips = mouth(skin, e)
            before = merge([skin, lips])
            after = jawline(before)
            size = len(skin.vertices)
            base = before.vertices[:size].reshape(193, 321, 12)
            head = after.vertices[:size].reshape(193, 321, 12)
            # Round the point and carry the volume out towards both cheeks.
            np.testing.assert_array_equal(head[0], base[0])
            np.testing.assert_array_equal(head[64:], base[64:])
            self.assertGreater(head[20, 160, 2] - base[20, 160, 2], 0.045)
            for column in (100, 220):
                self.assertGreater(abs(head[20, column, 0]), 1.09 * abs(base[20, column, 0]))
            # Check the stitch in position, normal, pigment and roughness.
            seam = {row.tobytes() for row in head[28:61, 74:247].reshape(-1, 12)}
            joined = sum(row.tobytes() in seam for row in after.vertices[size:])
            self.assertGreaterEqual(joined, 409)
            np.testing.assert_array_equal(before.vertices[:, 6:], after.vertices[:, 6:])
            affected = np.any(before.vertices[:, :3] != after.vertices[:, :3], axis=1)
            faces = after.faces[affected[after.faces].any(axis=1)]

            def normals(mesh):
                a, b, c = mesh.vertices[faces, :3].transpose(1, 0, 2)
                return np.cross(b - a, c - a)

            self.assertTrue(np.all((normals(before) * normals(after)).sum(axis=1) > 0))

    def test_landing_and_takeoff_have_different_reactions(self):
        self.assertLess(abs(respiration(4.52) - respiration(4.28)), 0.04)
        self.assertGreater(respiration(4.52) - respiration(5.34), 1.2)
        landed = performance(5.21).face
        surprise = performance(6.197).face
        self.assertGreater(landed.smile - surprise.smile, 0.5)
        self.assertGreater(surprise.brows - landed.brows, 0.5)
        self.assertGreater(surprise.mouth.opening, 0.32)
        self.assertGreater(performance(7.46).face.smile, 0.7)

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
            feet = WALK.feet(a.distance, origin=(0, REST, 0), plant=a.plant)
            for sign, foot in feet.items():
                points = boot().vertices[:, :3]
                m = a.pose.matrix("ankle." + sign)
                height = (points * m[2, :3]).sum(axis=1).min() + m[2, 3]
                self.assertGreater(height, -0.003)
                if foot.contact:
                    self.assertLess(height, 0.003)
                    contacts.add(foot.contact)
        self.assertEqual(contacts, {"flat", "heel", "toe"})

    def test_pupil_constricts_inside_a_stable_iris_and_recovers(self):
        def chart(t):
            lens = eye(shapes().deform(), -1, np.array([0.1, 0]), 0, 0, 0, PUPIL.at(t))
            return lens.vertices[lens.vertices[:, 11] == Material.CORNEA]

        initial = chart(0)
        near = chart(6.14)
        away = chart(7.5)
        np.testing.assert_array_equal(initial[:, :9], near[:, :9])
        radii = [np.linalg.norm(mesh[:, 9:11], axis=1) for mesh in (initial, near, away)]
        outside = radii[0] > 0.96
        self.assertTrue(outside.any())
        np.testing.assert_array_equal(radii[0][outside], radii[1][outside])
        area = [(radius < 0.54).sum() for radius in radii]
        self.assertLess(area[1], area[2])
        self.assertLess(area[2], area[0])

    def test_loose_hair_moves_while_the_band_stays_seated(self):
        model = curls().vertices
        strand = model[:, 11] == Material.HAIR
        self.assertTrue(np.all(np.linalg.norm(model[:, 3:6], axis=1) > 0.99))
        for t in (0.25, 2.21, 4.12, 6.35, 7.19):
            v = sway(t).vertices
            np.testing.assert_array_equal(v[~strand], model[~strand])
            self.assertGreater(np.max(abs(v[strand, :3] - model[strand, :3])), 0.01)
            x, y, z = (v[strand, :3] / GROOM_SCALE).T
            a = np.arctan2(x, z - BAND_HEIGHT)
            r = np.hypot(x, z - BAND_HEIGHT)
            under = (abs(y - band_center(a)) < 0.08) & (abs(a) < 1.5)
            self.assertGreater(under.sum(), 100)
            self.assertLess(np.max(r[under] - band_radius(a[under])), 0)

    def test_outer_ear_carries_its_stud_and_has_two_smooth_caps(self):
        for side in (-1, 1):
            shell = ear(side)
            v = shell.vertices
            self.assertTrue(np.all(v[:, 11] == Material.COMPLEXION))
            np.testing.assert_allclose(v[::137], v[136::137], atol=1e-6)
            a, b, c = v[shell.faces, :3].transpose(1, 0, 2)
            axes = np.cross(b - a, c - a)
            normals = v[shell.faces, 3:6].mean(1)
            self.assertGreater((axes * normals).sum(1).min(), 1e-8)
            # The deployed stud should meet the skin near the pivot.
            stud = np.array([side * 0.808, -0.115, -0.379])
            hit = SurfacePin.cast(shell, stud - (0, 0.17, 0), (0, 1, 0))
            self.assertLess(np.linalg.norm(hit.point(shell) - stud) * RADIUS, 0.001)
            for t in (0.81, 2.762, 4.183, 5.94, 6.17):
                hair = sway(t).vertices[:, :3]
                self.assertGreater(np.linalg.norm(hair - stud, axis=1).min(), 0.093)

    def test_pendants_follow_gravity_and_scarf_lengths_are_constant(self):
        for t in (0, 0.83, 1.72, 2.19, 3.8, 4.494, 5.86, 6.21, 6.47, 7.498):
            head = performance(t).pose.matrix("head")
            for side in (-1, 1):
                m = pendant_frame(head, side, t)
                np.testing.assert_allclose(m[:3, 3], (side * 0.808, -0.115, -0.379), atol=1e-6)
                np.testing.assert_allclose(m[:3, :3].T @ m[:3, :3], np.eye(3), atol=1e-6)
                self.assertGreater(head[2, :3] @ m[:3, 2], np.cos(np.deg2rad(22)))
            for j in (0, 1):
                cloth = ribbon(t, j)
                path = cloth[:, cloth.shape[1] // 2, :]
                lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
                self.assertAlmostEqual(lengths.sum(), 0.449 + 0.102 * j, places=10)
                self.assertLess(float(np.ptp(lengths)), 1e-9)

    def test_weight_shift_after_stopping_keeps_both_feet_planted(self):
        poses = [performance(t).pose for t in np.linspace(2.5, 7.5, 21)]
        hips = np.array([pose.point("pelvis") for pose in poses])
        self.assertGreater(np.ptp(hips[:, 0]), 0.04)
        self.assertGreater(np.ptp(hips[:, 1]), 0.092)
        for side in "LR":
            ankle = "ankle." + side
            for pose in poses:
                np.testing.assert_allclose(pose.matrix(ankle), poses[0].matrix(ankle), atol=1e-6)
                np.testing.assert_allclose(pose.matrix(ankle)[:3, :3], np.eye(3), atol=1e-6)

    def test_hand_clears_the_satchel_then_rests_on_the_flap(self):
        for t in (
            0.29,
            0.32,
            0.62,
            1.18,
            1.217,
            1.225,
            1.56,
            1.98,
            2.43,
            2.95,
            3.58,
            4.49,
            5.42,
            5.91,
            6.14,
            7.46,
        ):
            pose = performance(t).pose
            surface = hand(pose, "R").vertices[:, :3]
            frame = satchel_frame(pose)
            v = (surface - frame[:3, 3]) @ frame[:3, :3]
            nearby = np.zeros(len(v), dtype=bool)
            for center, radii, power, _ in (*SATCHEL, (CLASP, (0.019, 0.01, 0.019), 1, None)):
                # Evaluate each superellipsoid and estimate signed distance
                # from its implicit function and local gradient.
                r = np.abs((v - center) / radii)
                n = 2 / power
                scale = (r**n).sum(axis=1) ** (1 / n)
                self.assertGreater(scale.min(), 1, t)
                grad = np.linalg.norm((r / scale[:, None]) ** (n - 1) / radii, axis=1)
                nearby |= (scale - 1) / grad < 0.0016
            if 2.85 <= t <= 5.94:
                for name in ("thumb", "index", "middle", "ring", "little"):
                    tip = pose.point(name + "Tip.R")
                    self.assertLess(
                        np.linalg.norm(surface[nearby] - tip, axis=1).min(), 0.011, (t, name)
                    )
            else:
                self.assertFalse(nearby.any(), t)

    def test_resting_the_hand_does_not_force_the_wrist_sideways(self):
        for t in (2.85, 2.94, 3.53, 4.12, LANDING, 4.88, 5.38, 5.92, 6.35, 7.12):
            p = performance(t).pose
            for side in "LR":
                wrist = p.matrix("wrist." + side)
                forearm = p.matrix("elbow." + side)[:3, 2]
                # Measure the direction of the forearm in the hand frame.
                # This separates lateral deviation from turning the palm up.
                x, y, z = wrist[:3, :3].T @ forearm
                limit = 14 if side == "R" and t <= 5.94 else 18.5
                self.assertLess(abs(np.degrees(np.arcsin(np.clip(x, -1, 1)))), limit, (t, side))
                self.assertLess(abs(np.degrees(np.arctan2(y, z))), 46, (t, side))

    def test_palm_and_fingers_share_edges_and_shading_at_the_knuckles(self):
        for t in (0.32, 1.33, 2.81, 4.52, 5.57, 6.34):
            p = performance(t).pose
            for sign in "LR":
                model = hand(p, sign)
                v = model.vertices
                fingers = v[-5 * 81 * 41 :].reshape(5, 81, 41, 12)
                # Join the 112 original rim edges and both sides of three
                # eight-edge webs. Never draw the wrap vertex twice.
                loops = [v[:113], *fingers[:4, 0]]
                shared = {}
                for loop in loops:
                    for a, b in itertools.pairwise(loop):
                        edge = tuple(sorted((a[:9].tobytes(), b[:9].tobytes())))
                        shared[edge] = shared.get(edge, 0) + 1
                self.assertEqual(len(shared), 112 + 3 * 8, (t, sign))
                self.assertEqual(set(shared.values()), {2})
                start = len(v) - 5 * 81 * 41
                faces = model.faces
                selected = (faces[:, 0] >= start) & (faces[:, 0] < start + 4 * 81 * 41)
                corners = v[faces[selected], :6]
                a, b, c = corners[:, :, :3].transpose(1, 0, 2)
                normal = np.cross(b - a, c - a)
                self.assertGreater((normal[:, None] * corners[:, :, 3:6]).sum(axis=2).min(), 0)

    def test_nail_beds_follow_the_dorsal_surface_even_on_a_bent_thumb(self):
        for t in (0.28, 2.88, 4.61, 6.19):
            for sign in "LR":
                v = hand(performance(t).pose, sign).vertices
                nails = v[v[:, 11] == Material.COMPLEXION].reshape(5, 27, 31, 12)
                shafts = v[-5 * 81 * 41 :].reshape(5, 81, 41, 12)
                # Each nail rises above the curved dorsal skin. Use a
                # separate ray test on the actual triangles for the rim
                # and the interior, independent of the nail coordinates.
                for grid, finger in zip(nails, shafts, strict=True):
                    chart = surface(finger[:, :, :3], "ffffff")
                    rows = grid[[0, 4, 11, 16, 23, 26], 15]
                    origin = rows[:, :3] + 0.002 * rows[:, 3:6]
                    pins = SurfacePin.cast_many(chart, origin, -rows[:, 3:6], reach=0.005)
                    self.assertNotIn(None, pins)
                    offset = rows[:, :3] - np.stack([pin.point(chart) for pin in pins])
                    lift = (offset * rows[:, 3:6]).sum(axis=1)
                    self.assertTrue((lift[[0, -1]] < 0).all())
                    self.assertTrue(((0.00027 < lift[1:-1]) & (lift[1:-1] < 0.00065)).all())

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

    def test_turning_the_palm_rotates_the_cuff_without_shrinking_the_sleeve(self):
        angles = []
        for t in (1.11, 2.9, 3.84, 5.31, 6.256):
            pose = performance(t).pose
            hand_frame = pose.matrix("wrist.L")
            cuff = cuff_frame(pose, "L")
            elbow = pose.matrix("elbow.L")
            local = elbow[:3, :3].T @ cuff[:3, :3]
            angles.append(np.degrees(np.arctan2(local[1, 0], local[0, 0])))
            self.assertAlmostEqual(angles[-1], 0.53 * pose.axial_twist("wrist.L"), places=4)
            np.testing.assert_array_equal(cuff[:, 2:], elbow[:, 2:])
            before = arm(pose, 1, "L").vertices
            pose.turn("foreTwist.L", (0, 0, 0))
            np.testing.assert_array_equal(pose.matrix("wrist.L"), hand_frame)
            after = arm(pose, 1, "L").vertices
            upper = before[:, 10] > 0.5
            np.testing.assert_array_equal(before[upper], after[upper])
            lower = before[:, 10] < 0.08
            a = (before[lower, :3] - elbow[:3, 3]) @ elbow[:3, :3]
            b = (after[lower, :3] - elbow[:3, 3]) @ elbow[:3, :3]
            self.assertGreater(np.linalg.norm(a - b, axis=1).max(), 0.000065 * abs(angles[-1]))
            self.assertGreater(np.linalg.norm(a[:, :2], axis=1).min(), 0.04)
        self.assertGreater(max(angles) - min(angles), 67)

    def test_sleeve_closes_around_the_arm_and_reaches_the_cuff(self):
        for t in (0.34, 2.85, 4.65, 5.25, 6.58, 7.5):
            pose = performance(t).pose
            for side, sign in ((-1, "R"), (1, "L")):
                sleeve = arm(pose, side, sign)
                v = sleeve.vertices
                np.testing.assert_array_equal(v[v[:, 9] == 0, :6], v[v[:, 9] == 1, :6])
                elbow = pose.matrix("elbow." + sign)
                cuff = (v[v[:, 10] == 0, :3] - elbow[:3, 3]) @ elbow[:3, :3]
                np.testing.assert_allclose(cuff[:, 2], -0.219, atol=1e-6)
                # A flipped triangle would put a sharp lighting seam across the folds.
                a, b, c = v[sleeve.faces].transpose(1, 0, 2)
                face = np.cross(b[:, :3] - a[:, :3], c[:, :3] - a[:, :3])
                for vertex in (a, b, c):
                    self.assertTrue(np.all(np.sum(face * vertex[:, 3:6], axis=1) > 0), (t, sign))

    def test_coat_clears_the_leading_thigh(self):
        for t in (0.33, 0.8, 1.24, 4.8):
            pose = performance(t).pose
            cloth = coat().deform(pose)
            # Sample the original coat panel and the centers of its faces.
            panel = cloth.vertices[: 34 * 57, :3]
            triangles = panel[cloth.faces[: 33 * 56 * 2]]
            points = np.vstack((panel, triangles.mean(axis=1)))
            for side in "LR":
                hip = pose.matrix("hip." + side)
                local = (points - hip[:3, 3]) @ hip[:3, :3]
                upper = local[(local[:, 2] > -0.07) & (local[:, 2] < 0)]
                self.assertGreater(len(upper), 0)
                self.assertGreater(np.linalg.norm(upper[:, :2], axis=1).min(), 0.067, (t, side))

    def test_transition_to_the_reach_has_no_pop(self):
        for t in (1.528, 1.58, 1.7, 2.1, 2.4, 2.85, 3.54, LANDING, 5.94, LAUNCH, 6.46):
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
