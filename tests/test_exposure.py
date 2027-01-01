# SPDX-License-Identifier: Apache-2.0
"""Temporal sampling, film exposure, clean-plate cache and edit boundaries."""

import tempfile
import unittest
from bisect import bisect_right
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

import examples.test663 as film
from fableframe import Camera, Exposure, Lighting, Material, develop
from fableframe.geometry import surface
from fableframe.production import Production, Take


class Shutter(unittest.TestCase):
    def test_strata(self):
        for count in (1, 4, 6, 10, 14, 20, 32):
            profile = Exposure(count, 180)
            data = list(profile.instants(0.5, 24, 1))
            self.assertEqual(len(data), count)
            timestamps = np.array([t for t, _ in data])
            np.testing.assert_allclose(timestamps.mean(), 0.5)
            if count > 1:
                np.testing.assert_allclose(np.diff(timestamps), 1 / (48 * count))
            offsets = np.array([j for _, j in data])
            np.testing.assert_allclose(offsets.mean(axis=0), [0, 0], atol=1e-10)
            self.assertTrue((abs(offsets) < 0.5).all())
            np.testing.assert_allclose(np.diff(np.sort(offsets, axis=0), axis=0), 1 / count)

    def test_shots_are_never_mixed(self):
        for fps in (23, 24, 30, 60):
            take = Take(film, film.SIZE, fps)
            for i in range(take.count):
                t = take.at(i)
                shot = bisect_right(take.cuts, t)
                for subframe, _ in take.exposure(t).instants(t, fps, film.DURATION, take.cuts):
                    self.assertTrue(0 <= subframe < film.DURATION)
                    self.assertEqual(bisect_right(take.cuts, subframe), shot)
                    self.assertEqual(bisect_right(film.story.CUTS, take.render_time(subframe)), shot)

    def test_time_map_and_linear_light(self):
        history = []
        graphics = []

        def scene(t):
            history.append(t)
            c = (2, 1, 0) if t > 0 else (0, 0, 1)
            panel = surface([[(-2, 0, -2), (2, 0, -2)], [(-2, 0, 2), (2, 0, 2)]], c, Material.UNLIT)
            return panel, Camera((0, -2, 0), (0, 0, 0)), Lighting(bloom=0, exposure=1, vignette=0)

        def composite(image, t):
            graphics.append(t)
            return image

        spec = SimpleNamespace(scene=scene, scene_time=lambda t: t - 0.5, DURATION=1, __file__=__file__)
        take = Take(spec, (16, 24), 24, draft=True, samples=4)
        with tempfile.TemporaryDirectory() as tmp:
            production = Production(take, tmp, composite)
            pixels = production.frame(0.5)
            np.testing.assert_allclose(history, np.array([-3, -1, 1, 3]) / 384, atol=1e-12)
            self.assertEqual(graphics, [0.5])
            expected = develop(np.full((24, 16, 3), [1, 0.5, 0.5]))
            self.assertEqual(pixels.tobytes(), expected.tobytes())
            self.assertEqual(pixels.tobytes(), production.plate(0.5).tobytes())
            self.assertEqual(len(history), 4)
            stopped = Production(replace(take, shutter=0), tmp, composite)
            self.assertNotEqual(production.cache, stopped.cache)
            stopped.plate(0.5)
            self.assertEqual(len(history), 5)
            self.assertEqual(history[-1], 0)

    def test_overrides_and_cache(self):
        take = Take(film, film.SIZE, 24)
        self.assertGreater(take.exposure(10).samples, take.exposure(5).samples)
        self.assertEqual(replace(take, draft=True).exposure(5), Exposure())
        keys = {take.cache_key()}
        for settings in ({"shutter": 90}, {"indirect": 10}, {"samples": 3}, {"ss": 2}):
            keys.add(replace(take, **settings).cache_key())
        self.assertEqual(len(keys), 5)
        draft = replace(take, samples=3, shutter=115, indirect=6, draft=True)
        self.assertEqual(draft.exposure(10), Exposure(3, 115, 6))

    def test_reject_invalid_settings(self):
        for cuts in ((-1,), (2,), (0.2, 0.1), (0.5, 0.5), (np.nan,)):
            with self.assertRaises(ValueError):
                Take(SimpleNamespace(CUTS=cuts, DURATION=1), (64, 64), 24)
        for settings in (
            {"samples": 0},
            {"samples": 1.5},
            {"shutter": np.inf},
            {"shutter": 361},
            {"indirect": -1},
            {"indirect": 129},
        ):
            with self.assertRaises(ValueError):
                Take(film, (128, 128), 24, **settings)
