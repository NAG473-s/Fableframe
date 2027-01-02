# SPDX-License-Identifier: Apache-2.0
"""Edit, dialogue, bridge and hand contact for The Dullahan."""

import unittest
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from examples import dullahan as film
from examples.dullahan import (
    beats,
    eamon,
    ford,
    guinea,
    mare,
    nora,
    rider,
    shots,
    speech,
    subtitles,
    titles,
)
from fableframe import Mouth, render
from fableframe.camera import project
from fableframe.lambda_frames import package, worker
from fableframe.media.peaks import measure
from fableframe.production import Production, Take


class DullahanTests(unittest.TestCase):
    def test_edit_and_all_shutter_intervals(self):
        take = Take(film, film.SIZE, film.FPS)
        self.assertEqual((take.size, take.fps, film.DURATION, take.count), ((1080, 1920), 24, 90, 2160))
        self.assertEqual((film.INTRO, len(film.REEL), len(take.cuts)), (1.5, 54, 53))
        self.assertEqual(take.cuts[2], film.INTRO)
        self.assertEqual(tuple(sorted(set(shots.STARTS))), shots.STARTS)
        self.assertEqual(len({v.name for v in film.REEL}), len(film.REEL))
        for t, mark in (
            (beats.INTRO, "riding"),
            (beats.NIGHT_TWO, "crossing"),
            (beats.NIGHT_THREE, "storm"),
            (beats.KNEEL, "reach"),
            (beats.SAFE, "hers"),
            (beats.DAWN, "departure"),
        ):
            self.assertIn(t, take.cuts)
            view, u = shots.shot_at(t)
            self.assertEqual((view.mark, u), (mark, 0))
        total = 0
        for i in range(take.count):
            t = take.at(i)
            f = take.exposure(t)
            total += f.samples
            points = list(f.instants(t, take.fps, film.DURATION, take.cuts))
            for moment, _ in (points[0], points[-1]):
                self.assertIs(shots.shot_at(moment)[0], shots.shot_at(t)[0])
        self.assertEqual(total, 24390)

    def test_actor_projection_at_both_ends_of_each_shot(self):
        for view, stop in zip(film.REEL, (*film.CUTS, film.DURATION), strict=True):
            for t in (view.start / film.FPS, stop - 1 / film.FPS):
                _, king, girl, camera = shots.staging(t)
                self.assertGreater(np.linalg.norm(np.subtract(camera.eye, camera.target)), 0)
                if view.mark in ("grip", "grasp"):
                    points = [king.rein, girl.right]
                elif view.mark in ("pair", "two", "crossing", "rescue"):
                    points = [king.eyes, girl.eyes]
                elif view.mark in ("hers", "flood", "splash"):
                    points = [girl.eyes]
                elif view.mark == "hand":
                    points = [girl.coin, girl.eyes]
                elif view.mark == "empty":
                    points = [girl.right, girl.eyes]
                elif view.mark in ("his", "reach", "recoil"):
                    points = [king.eyes]
                elif view.mark in ("coin", "fall"):
                    points = [girl.coin]
                else:
                    points = [camera.target]
                uv = project(camera, points, film.SIZE)[:, :2] / film.SIZE
                self.assertTrue(((uv > 0.09) & (uv < 0.91)).all(), (view.name, t, uv))

    def test_gait_halts_on_the_deck(self):
        for t in (11.76, 12.58, 34.55, 35.42):
            for side in (-1, 1):
                np.testing.assert_array_equal(mare.ride(t).foot(side), mare.ride(t + 0.14).foot(side))
        # The transition out of a planted pose must not happen mid-swing.
        rest = {}
        checks = 0
        for t in np.arange(beats.NIGHT_TWO, 34.95, 1 / 24):
            pose, root = nora.body(t)
            for s in ("R", "L"):
                foot = rider.point(root, pose.point("ankle." + s))
                if abs(foot[2] - 0.084) > 0.000002 or not 30.03 <= t < 34.61:
                    rest.pop(s, None)
                    continue
                if s in rest:
                    np.testing.assert_allclose(foot, rest[s], atol=1e-5)
                    checks += 1
                rest[s] = foot
        self.assertGreater(checks, 38)

    def test_twice_only_then_the_coin_is_gone(self):
        samples = np.array([guinea.pulse(t) for t in np.arange(film.INTRO, film.DURATION, 1 / 48)])
        self.assertEqual(np.count_nonzero(np.diff((samples > 0.87).astype(int)) == 1), 2)
        for t in (22.917, 36.119):
            self.assertAlmostEqual(guinea.pulse(t), 1)
            self.assertGreater(eamon.fright(t + 0.36), 0.88)
            self.assertGreater(mare.ride(t + 0.5).recoil, 0.89)
            self.assertLess(nora.PUPIL.at(t), nora.PUPIL.at(t + 0.37))
        self.assertEqual(guinea.pulse(44.65), 0)
        girl = nora.acting(59.36)
        prop, lamps = nora.token_at(girl, None)
        self.assertFalse(len(prop.faces) or lamps)

    def test_loss_of_the_coin_is_continuous_across_camera_cuts(self):
        start = nora.takeoff()
        np.testing.assert_allclose(nora.acting(guinea.SPIN - 1e-7).coin, start[:3, 3], atol=1e-6)
        np.testing.assert_allclose(guinea.release(start, guinea.SPIN), start)
        t = np.linspace(guinea.SPIN, ford.DROP, 80)
        path = np.array([guinea.release(start, q)[:3, 3] for q in t])
        self.assertLess(np.diff(path[:, 2], n=2).max(), 0)
        low = path[path[:, 2] < 0.76]
        self.assertGreater(np.min(low[:, 0]), 1.28 + guinea.RADIUS + 0.035)
        np.testing.assert_allclose(path[-1], (*ford.COIN_FALL, ford.LOW - 0.022))

    def test_flood_and_rescue(self):
        self.assertGreater(ford.level(61) - ford.level(51), 1)
        self.assertLess(nora.acting(60.34).eyes[2], ford.level(60.34))
        self.assertGreater(nora.acting(64.16).eyes[2], ford.level(64.16))
        rise = []
        for t in np.linspace(rider.HAND_OFF, beats.SAFE - 0.001, 45):
            king = rider.acting(t)
            girl = nora.acting(t, king.eyes)
            np.testing.assert_allclose(girl.right, king.rein, atol=1e-6)
            rise.append(girl.eyes[2])
        self.assertGreater(rise[-1] - rise[0], 0.85)
        self.assertGreater(nora.acting(beats.SAFE).root[1, 3], 3.5)

    def test_speakers_and_English_cues(self):
        self.assertEqual(len(subtitles.CUES), 42)
        previous = film.INTRO
        for start, end, text, _ in subtitles.CUES:
            self.assertLessEqual(previous, start)
            self.assertLess(start, end)
            self.assertEqual(titles.cue((start + end) / 2)[2], text)
            self.assertEqual(" ".join(titles.WRAP.get(text, (text,))), text)
            previous = end
        self.assertLess(previous, film.DURATION)
        self.assertIsNone(titles.cue(1.34))
        path = film.AUDIO.with_name("The-Dullahan.en.srt")
        self.assertEqual(path.read_text(encoding="utf-8"), subtitles.srt())
        for t in (1.84, 8.4, 16.3, 18.3, 19.87, 27.61, 33, 40, 44.9, 48, 57.6, 61.35, 89.1):
            self.assertEqual(speech.NORA.at(t), Mouth())
        for t in (37.38, 51.25, 63.31, 64.7):
            self.assertGreater(speech.NORA.at(t).opening, 0.1)
            self.assertEqual(speech.EAMON.at(t), Mouth())
        for t in (23.3, 35, 80.03):
            self.assertGreater(speech.EAMON.at(t).opening, 0.19)
            self.assertEqual(speech.NORA.at(t), Mouth())

    def test_mix_is_stereo_at_48_khz_and_does_not_clip(self):
        with wave.open(str(film.AUDIO)) as wav:
            self.assertEqual(
                (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()), (2, 2, 48000)
            )
            self.assertEqual(wav.getnframes(), 48000 * film.DURATION)
            for _ in range(film.DURATION):
                part = np.frombuffer(wav.readframes(48000), "<i2").astype("i4")
                self.assertEqual(len(part), 96000)
                self.assertLess(max(abs(part.min()), abs(part.max())), 32767)
                self.assertGreater(np.ptp(part), 128)
        self.assertLessEqual(measure(film.AUDIO).true_db, -2.0)

    def test_smoke_render_and_fade(self):
        scene = film.scene(64.21)
        picture = render(*scene, (144, 256), 1, False, indirect=0)
        self.assertGreater(np.ptp(np.array(picture)), 80)
        title = film.composite(picture, 64.21)
        self.assertEqual(title.size, picture.size)
        solid = Image.new("RGB", (144, 256), "white")
        self.assertEqual(film.composite(solid, 89.958).getextrema(), ((4, 4), (9, 9), (17, 17)))

    def test_portrait_landmarks_have_room_for_the_title(self):
        from examples.dullahan import cover

        camera, girl, front, king, back = cover.blocking()
        points = [
            rider.point(front, girl.eyes),
            rider.point(front, girl.coin),
            rider.point(back, king.collar),
            rider.point(back, king.eyes),
        ]
        gate = (project(camera, points, cover.SIZE)[:, :2] + 0.5) / cover.SIZE
        np.testing.assert_allclose(
            gate, ((0.65, 0.54), (0.20, 0.51), (0.33, 0.21), (0.69, 0.21)), atol=0.034
        )
        self.assertEqual(Take(cover, cover.SIZE, cover.FPS).count, 1)
        self.assertEqual(cover.exposure(0).shutter, 0)
        clean = Image.new("RGB", (270, 480))
        lettering = np.asarray(cover.composite(clean, 0))
        self.assertLessEqual(lettering[:288].max(), 5)
        for start, stop in ((323, 350), (357, 394), (420, 438)):
            self.assertGreater((lettering[start:stop, :, 0] > 170).sum(), 120)

    def test_portrait_delivery(self):
        root = Path(__file__).resolve().parents[1] / "films"
        path = root / "The-Dullahan-Cover.jpg"
        self.assertLess(path.stat().st_size, 2_000_000)
        with Image.open(path) as image:
            self.assertEqual((image.format, image.mode, image.size), ("JPEG", "RGB", film.SIZE))
            image.load()

    def test_take_tracks_art_and_excludes_sound_from_worker_request(self):
        self.assertIn(film.__name__, package.SCENES)
        for src in film.SOURCES:
            self.assertTrue((Path(film.__file__).parent / src).is_file())
        take = Take(film, film.SIZE, film.FPS)
        with TemporaryDirectory() as d:
            production = Production(take, Path(d))
            paths = {production.path(take.at(i)) for i in range(take.count)}
            self.assertEqual(len(paths), take.count)
            event = worker.request(production, 1052)
            self.assertEqual(event["take"], take.cache_key())
            self.assertEqual(event["frame"], 1052)
            self.assertNotIn(".wav", repr(event))
