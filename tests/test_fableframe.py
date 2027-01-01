# SPDX-License-Identifier: Apache-2.0
"""Integration checks for the CPU renderer, time mapping and export."""

import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

import examples.test663 as film
from examples.test663 import card_art, cards, titles
from fableframe import Camera, Lighting, Material, Mesh, merge, render
from fableframe.animation import blink, ease, track
from fableframe.geometry import ball, surface
from fableframe.production import Production, Take


def square(y, color):
    return surface([[(-1, y, -1), (1, y, -1)], [(-1, y, 1), (1, y, 1)]], color, Material.UNLIT)


def frame(mesh):
    return render(mesh, Camera((0, -2, 0), (0, 0, 0), 35), Lighting(bloom=0), (80, 80), quality=False)


class Rasterizer(unittest.TestCase):
    def test_depth_order(self):
        front, back = square(0, "ff0000"), square(0.2, "0000ff")
        a = frame(merge([front, back]))
        b = frame(merge([back, front]))
        self.assertEqual(a.tobytes(), b.tobytes())
        self.assertGreater(a.getpixel((40, 40))[0], 200)

    def test_near_clipping(self):
        behind = square(-2.2, "ff0000")
        empty = frame(merge([]))
        self.assertEqual(frame(behind).tobytes(), empty.tobytes())
        crossing = square(0, "ff0000")
        crossing.vertices[0, 1] = -2.3
        self.assertNotEqual(frame(crossing).tobytes(), empty.tobytes())

    def test_invalid_inputs(self):
        mesh = Mesh(np.zeros((1, 12)), np.array([[1, 2, -1]]))
        with self.assertRaises(ValueError):
            frame(mesh)
        with self.assertRaises(ValueError):
            render(merge([]), Camera(lens=0), Lighting(), size=(80, 80))

    def test_normals_under_nonuniform_scale(self):
        source = ball((0, 0, 0), 1, "f6b319", n=20)
        result = source.place(scale=(1, 3, 2))
        expected = source.vertices[:, 3:6] / [1, 3, 2]
        np.testing.assert_allclose(result.vertices[:, 3:6], expected, atol=1e-6)


class Animation(unittest.TestCase):
    def test_interpolation(self):
        keys = ((0, (1, 1)), (2, (3, 5)))
        self.assertEqual(track(-1, *keys), (1, 1))
        self.assertEqual(track(1, *keys), (2, 3))
        self.assertEqual(track(9, *keys), (3, 5))
        self.assertEqual(blink(1, 1), 1)
        self.assertEqual(ease(6, 0, 5), 1)
        with self.assertRaises(ValueError):
            track(0, (2, 2), (1, 3))

    def test_cold_open(self):
        take = Take(film, film.SIZE, film.FPS)
        self.assertEqual(take.count, 612)
        for i in range(36):
            self.assertLess(take.render_time(take.at(i)), cards.CLICK)
        self.assertEqual(film.scene_time(1.5 + 10), 10)
        self.assertEqual(film.DURATION - 1.5, 24)

    def test_character_rigs_and_all_camera_cuts(self):
        for time in (0, 4.75, 8, 13, 16, 19.5, 23.75):
            with self.subTest(time=time):
                mesh, camera, light = film.scene(film.scene_time(time))
                image = render(mesh, camera, light, (90, 160), quality=False)
                self.assertGreater(float(np.asarray(image).std()), 15)
        from examples.test663.cast import knight

        self.assertTrue(np.isfinite(knight(0, armored=True).vertices).all())

    def test_soundtrack_length(self):
        with wave.open(str(film.AUDIO), "rb") as sound:
            self.assertEqual(sound.getframerate(), 48000)
            self.assertEqual(sound.getnchannels(), 2)
            self.assertEqual(sound.getnframes(), round(film.DURATION * sound.getframerate()))

    def test_enemy_is_covered_until_click(self):
        # The suffix, arrow and face must all disappear behind Block.
        markers = [
            ((248, 423, 480, 493), (255, 0, 255)),
            ((250, 186, 307, 236), (0, 255, 255)),
            ((305, 119, 477, 289), (223, 22, 111)),
        ]

        def marker(heal):
            image = Image.new("RGBA", (540, 602))
            draw = ImageDraw.Draw(image)
            draw.polygon(card_art.outline(0, 0, 540, 602, 38), "black")
            if heal:
                for region, color in markers:
                    draw.rectangle(region, color)
            return image

        with patch.object(cards, "card", marker):
            for t, teaser in [
                (9.5, True),
                (10.59, True),
                (6.2, False),
                (7.7, False),
                (9.41, False),
                (cards.CLICK, False),
                (11.8, False),
            ]:
                layer = Image.new("RGBA", (810, 1440))
                cards.deal(layer, t, teaser)
                pixels = np.asarray(layer)[:, :, :3]
                for _, color in markers:
                    with self.subTest(t=t, color=color):
                        visible = (pixels == color).all(axis=-1).any()
                        self.assertEqual(bool(visible), t > cards.CLICK)

    def test_all_checks_are_present_before_the_cut(self):
        counts = [titles.checks_passed(i / film.FPS) for i in range(55)]
        self.assertEqual(counts, sorted(counts))
        self.assertEqual((counts[0], counts[-1]), (0, 662))
        layer = Image.new("RGBA", (810, 1440))
        titles.suite(layer, 2.0)
        markers = 0
        for row in range(19):
            for col in range(35):
                x = 59 + 20 * col + (30 if row == 18 else 0)
                color = layer.getpixel((x + 5, 759 + 23 * row + 9))
                markers += color[1] > 220 and color[2] < 210
        self.assertEqual(markers, 662)


class Export(unittest.TestCase):
    def test_reuse_and_encode(self):
        calls = []

        def sample(t):
            calls.append(t)
            return square(0, "ff8822"), Camera((0, -2, 0), (0, 0, 0)), Lighting()

        fixture = SimpleNamespace(
            scene=sample, scene_time=lambda t: 0, DURATION=0.25, __file__=__file__
        )
        with tempfile.TemporaryDirectory() as tmp:
            take = Take(fixture, (64, 96), 12, draft=True)
            production = Production(take, tmp)
            out = Path(tmp) / "clip.mov"
            production.video(out)
            self.assertEqual(calls, [0])
            self.assertIn(b"png ", out.read_bytes()[:8192])


if __name__ == "__main__":
    unittest.main()
