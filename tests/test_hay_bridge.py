# SPDX-License-Identifier: Apache-2.0
"""Physical and editorial continuity for The Bridge Upgrade."""

import unittest
import wave
from math import radians
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from examples import hay_bridge as film
from examples.hay_bridge import ponies, stonework, titles, wagons
from examples.hay_bridge.scene import BUILD, CHASE, INTRO, PASS, PEEP, REACT, VOTE, first_run
from fableframe.production import Production, Take


class BridgeTests(unittest.TestCase):
    def test_edit_and_cache(self):
        take = Take(film, film.SIZE, film.FPS)
        self.assertEqual((take.size, take.fps, take.count), ((1080, 1920), 24, 564))
        self.assertEqual((INTRO, film.DURATION - INTRO), (1.5, 22))
        times = [take.at(i) for i in range(take.count)]
        self.assertTrue(all(c in times for c in take.cuts))
        with TemporaryDirectory() as d:
            job = Production(take, Path(d))
            self.assertEqual(len({job.path(t) for t in times}), take.count)
        self.assertTrue(
            INTRO
            < BUILD
            < stonework.DECK
            < stonework.APEX
            < VOTE
            < PASS
            < CHASE
            < wagons.CONTACT
            < REACT
            < PEEP
        )
        self.assertEqual(sum(film.exposure(t).samples for t in times), 5917)
        self.assertEqual(take.at(36), INTRO)

    def test_before_and_after(self):
        # Even the trailing cart clears the plain span before new stones appear.
        rear = first_run(stonework.DECK) - 5.975 - 1.3
        self.assertGreater(rear, stonework.HALF)
        # Compare actual straw vertices with the circular opening at their own lateral coordinates.
        catches = []
        for k in (0, 1):
            for i, size in enumerate(wagons.cargo(k)):
                z = wagons.bed_level(k, i) + 0.5 * size[2]
                mesh = wagons.bale(k, i).place((0, 0, z))
                p = mesh.vertices[:, :3]
                roof = np.array([wagons.clearance(y) for y in p[:, 1]])
                if any(p[:, 2] > roof):
                    catches.append((k, i))
        self.assertEqual(catches, [(1, 3)])
        self.assertAlmostEqual(wagons.clearance(0), wagons.EAVE + wagons.OPENING)
        self.assertEqual(wagons.clearance(2), 0)
        self.assertAlmostEqual(wagons.progress(wagons.CONTACT) + 0.5 * wagons.TOP[0], wagons.CROWN_FACE)

    def test_snag_and_rebound(self):
        t = wagons.CONTACT
        before = wagons.progress(t - 0.2)
        hit = wagons.progress(t)
        after = wagons.progress(t + 0.178)
        end = wagons.progress(t + 2)
        self.assertAlmostEqual(hit - before, 0.2 * wagons.SPEED)
        self.assertTrue(hit < end < after)
        self.assertAlmostEqual(end, wagons.progress(PEEP))
        frames = []
        for when in (t, t + 0.178, t + 0.53, t + 2):
            x = wagons.progress(when)
            vertices = wagons.wagon(1, when, x, True).vertices
            # The bundled straw is the last component in the wagon.
            top = vertices[-len(wagons.bale(1, 3).vertices) :, :3].copy()
            top[:, 0] += x
            frames.append(top)
            self.assertLess(float(top[:, 0].max()), wagons.GATE_FACE)
        self.assertGreater(abs(frames[1][:, 2] - frames[0][:, 2]).mean(), 0.06)
        self.assertLess(abs(frames[1][:, 0].mean() - frames[0][:, 0].mean()), 0.06)

    def test_trot_and_spokes(self):
        # Two diagonal pairs share a phase. A planted hoof has fixed road coordinates.
        for front in (False, True):
            for side in (-1, 1):
                offset = 0.5 * ponies.STRIDE if front == (side == 1) else 0
                poses = []
                for x in np.linspace(offset + 0.01, offset + 0.38 * ponies.STRIDE, 11):
                    p, angle = ponies.hoof_pose(x, front, side)
                    poses.append(x - p[1])
                    self.assertAlmostEqual(angle, 0)
                self.assertLess(np.ptp(poses), 1e-6)
                hoisted, _ = ponies.hoof_pose(offset + 0.719 * ponies.STRIDE, front, side)
                self.assertGreater(hoisted[2], 0.2)
        for travel in (-5.377, 0, 0.917, 3.8):
            self.assertAlmostEqual(radians(wagons.wheel_angle(travel)) * wagons.RADIUS, travel)

    def test_mix_and_dialogue(self):
        with wave.open(str(film.AUDIO), "rb") as sound:
            self.assertEqual(sound.getparams()[:4], (2, 2, 48000, 1128000))

        def stamp(t):
            seconds, ms = divmod(round(1000 * t), 1000)
            return f"00:00:{seconds:02d},{ms:03d}"

        lines = []
        end = INTRO
        for i, (a, b, words) in enumerate(titles.CUES, 1):
            self.assertTrue(end <= a < b <= film.DURATION)
            lines.append(f"{i}\n{stamp(a)} --> {stamp(b)}\n{words}")
            end = b
        self.assertEqual(len(lines), 8)
        self.assertGreater(titles.CUES[-1][0], wagons.CONTACT)
        self.assertEqual(
            " ".join(t[-1] for t in titles.CUES[:5]),
            "I asked AI to make this bridge prettier. Which wagon won\N{RIGHT SINGLE QUOTATION MARK}t make it across?",
        )
        archive = film.AUDIO.with_name("The-Bridge-Upgrade.en.srt")
        self.assertEqual(archive.read_text(encoding="utf-8").strip(), "\n\n".join(lines))
