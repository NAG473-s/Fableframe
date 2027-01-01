# SPDX-License-Identifier: Apache-2.0
"""Geometry, time remapping and dialogue checks for The Sliding Boot."""

import unittest
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from examples import sliding_boot as film
from examples.sliding_boot import boots, motion, titles
from examples.sliding_boot.scene import BOTH, FIRST, FREEZE, HINT, OUT, SECOND, SLOW, moment
from fableframe.production import Production, Take


class Replays(unittest.TestCase):
    def test_same_input(self):
        for t in (0, 0.65, 1.0, motion.CONTACT, 1.57, motion.STOP, 1.95, 2.44, 2.99):
            a, b = [motion.strike(t, side) for side in (False, True)]
            for joint in ("pelvis", "head", "wrist.R", "wrist.L", "ankle.L"):
                np.testing.assert_array_equal(a.pose.matrix(joint), b.pose.matrix(joint))
            np.testing.assert_array_equal(a.weapon, b.weapon)
            if t <= motion.SLIDE:
                np.testing.assert_array_equal(a.pose.matrix("ankle.R"), b.pose.matrix("ankle.R"))

    def test_foot_plants_and_measured_travel(self):
        times = np.linspace(motion.CONTACT, motion.RELEASE, 24)
        for second in (False, True):
            sole = boots.base(second).vertices[:, :3]
            self.assertAlmostEqual(float(np.ptp(sole[:, 1])), motion.LENGTH, places=6)
            trace = []
            for t in times:
                actor = motion.strike(t, second)
                m = actor.pose.matrix("ankle.R")
                bottom = sole @ m[2, :3] + m[2, 3]
                self.assertAlmostEqual(float(bottom.min()), 0, places=6)
                self.assertAlmostEqual(actor.pose.point("ankle.L")[2], motion.BRIN.ankle, places=6)
                trace.append(motion.heel(actor))
            self.assertAlmostEqual(trace[0], motion.CHALK, places=6)
            self.assertGreaterEqual(float(np.diff(trace).min()), -1e-6)
            travel = motion.LENGTH / 2 if second else 0
            self.assertAlmostEqual(max(trace) - min(trace), travel, places=6)
            self.assertAlmostEqual(trace[-1] - trace[0], travel, places=6)

    def test_same_pose_different_cameras(self):
        for t in np.arange(72) / 24:
            for start in FIRST, SECOND, BOTH:
                self.assertAlmostEqual(moment(start + t), t)
        self.assertEqual(HINT - BOTH, 3)
        for t in np.arange(120) / 24:
            self.assertAlmostEqual(moment(SLOW + t), 0.95 + t / 5)

    def test_still_is_only_rendered_once(self):
        take = Take(film, film.SIZE, film.FPS)
        with TemporaryDirectory() as tmp:
            job = Production(take, Path(tmp))
            paths = [job.path(take.at(i)) for i in range(take.count)]
            start, end = round(FREEZE * film.FPS), round(OUT * film.FPS)
            self.assertEqual(len(set(paths[start:end])), 1)
            self.assertEqual(len(set(paths)), take.count - (end - start - 1))
            self.assertNotEqual(paths[start], paths[start - 1])
            self.assertNotEqual(paths[start], paths[end])

    def test_sound_and_captions(self):
        self.assertEqual(1.5 + 24, film.DURATION)
        self.assertEqual((film.FPS, film.SIZE), (24, (1080, 1920)))
        self.assertEqual(len(titles.CUES), 8)
        previous = 0
        for start, end, phrase in titles.CUES:
            self.assertTrue(previous <= start < end <= film.DURATION)
            self.assertTrue(phrase.strip())
            previous = end
        with wave.open(str(film.AUDIO), "rb") as wav:
            self.assertEqual(wav.getparams()[:4], (2, 2, 48000, 1_224_000))

    def test_subtitle_file_matches_screen_dialogue(self):
        def stamp(t):
            seconds, ms = divmod(round(t * 1000), 1000)
            return f"00:00:{seconds:02d},{ms:03d}"

        cues = [
            f"{i}\n{stamp(start)} --> {stamp(end)}\n{line}"
            for i, (start, end, line) in enumerate(titles.CUES, 1)
        ]
        subtitles = film.AUDIO.with_name("The-Sliding-Boot.en.srt")
        self.assertEqual(subtitles.read_text(encoding="utf-8").strip(), "\n\n".join(cues))

    def test_chalk_reveal_stays_in_the_replay(self):
        # Compare the heel against the same physical mark before and after the skid.
        def shift(t):
            return motion.heel(motion.strike(moment(t), True)) - motion.CHALK

        touchdown = SLOW + 5 * (motion.CONTACT - moment(SLOW))
        slip = SLOW + 5 * (motion.SLIDE - moment(SLOW))
        stop = SLOW + 5 * (motion.STOP - moment(SLOW))
        self.assertTrue(SLOW < touchdown < slip < stop < FREEZE)
        self.assertAlmostEqual(shift(touchdown), 0, places=6)
        self.assertAlmostEqual(shift(slip), 0, places=6)
        self.assertAlmostEqual(shift(stop), 0.15, places=6)
        for i in range(round(FREEZE * film.FPS), round(OUT * film.FPS)):
            self.assertAlmostEqual(shift(i / film.FPS), motion.SLIP, places=6)

    def test_portrait_covers(self):
        from PIL import Image

        root = Path(__file__).resolve().parents[1] / "films"
        for title in ("Test-663", "The-Sliding-Boot"):
            with self.subTest(title=title), Image.open(root / f"{title}-Cover.jpg") as cover:
                self.assertEqual(cover.size, film.SIZE)
                self.assertEqual(cover.format, "JPEG")
                self.assertEqual(cover.mode, "RGB")
                cover.load()
