# SPDX-License-Identifier: Apache-2.0
"""Local falloff, cones, spectral tint and finite-distance visibility."""

import unittest
from dataclasses import replace

import numpy as np

from fableframe import Camera, Lamp, Lighting, Material, blackbody, merge, render
from fableframe.geometry import ball, surface

CAMERA = Camera((0, -2, 0), (0, 0, 0), 35, fstop=32)
DARK = Lighting(
    bloom=0,
    exposure=1,
    fog=0,
    vignette=0,
    ambient=0,
    key_color=(0, 0, 0),
    sun_color=(0, 0, 0),
)


def panel():
    return surface([[(-2, 0, -2), (2, 0, -2)], [(-2, 0, 2), (2, 0, 2)]], "888888")


def expose(material, *lamps, indirect=0):
    return render(
        material,
        CAMERA,
        replace(DARK, lamps=lamps),
        (87, 87),
        quality=False,
        indirect=indirect,
        linear=True,
    )


class Lamps(unittest.TestCase):
    def test_tungsten_to_blue_hour(self):
        warm, neutral, blue = (blackbody(t) for t in (2200, 6500, 16000))
        self.assertGreater(warm[0], 3 * warm[1])
        self.assertGreater(warm[1], warm[2])
        self.assertLess(max(neutral) - min(neutral), 0.1)
        self.assertGreater(blue[2], blue[1])
        self.assertEqual(max(blackbody(2300, 3.2)), 3.2)
        for temp in (1650, np.nan, 30000):
            with self.assertRaises(ValueError):
                blackbody(temp)

    def test_color_addition_dimming_and_range(self):
        mesh = panel()
        red = Lamp((0, -0.5, 0), (1, 0, 0), radius=0.01, reach=50)
        blue = replace(red, color=(0, 0, 0.7))
        off = replace(red, color=(0, 0, 0), shadow_rays=3)
        base = expose(mesh)
        mixed = expose(mesh, red, blue)
        np.testing.assert_array_equal(expose(mesh, off), base)
        np.testing.assert_allclose(
            mixed - base, expose(mesh, red) + expose(mesh, blue) - 2 * base, atol=1e-6
        )
        np.testing.assert_array_equal(expose(mesh, replace(red, reach=0.45)), base)
        far = expose(mesh, replace(red, position=(0, -1, 0)))
        self.assertAlmostEqual(mixed[43, 43, 0] / far[43, 43, 0], 4, delta=0.01)

    def test_spotlight_core_and_soft_edge(self):
        mesh = panel()
        source = Lamp((0, -1, 0), (1, 1, 1), beam=60, target=(0, 0, 0), feather=0.5)
        spot = expose(mesh, source)
        plain = expose(mesh, replace(source, target=None))
        np.testing.assert_array_equal(spot[43, 43], plain[43, 43])
        self.assertLess(spot[43, 60, 0], plain[43, 60, 0])
        self.assertGreater(spot[43, 60, 0], 0)
        # Match the existing grazing reflection outside the light cone.
        np.testing.assert_array_equal(spot[43, 82], expose(mesh)[43, 82])
        reverse = expose(mesh, replace(source, target=(0, -3, 0)))
        np.testing.assert_array_equal(reverse, expose(mesh))
        hard = expose(mesh, replace(source, feather=0))
        np.testing.assert_array_equal(hard[43, 60], plain[43, 60])

    def test_contact_shadow_and_glow_exclusion(self):
        source = Lamp((0.72, -0.7, 0), (0.8, 0.75, 0.1), radius=0.12)
        blocker = ball((0.36, -0.35, 0), 0.14, "332222", n=24)
        mesh = merge([panel(), blocker])
        direct = expose(mesh, source)
        self.assertGreater(direct[43, 43, 0], 0.05)
        for samples in (1, 8, 16):
            light = replace(source, shadow_rays=samples)
            shadow = expose(mesh, light)
            self.assertLess(shadow[43, 43, 0], 1e-6)
            self.assertGreater(shadow[43, 13, 0], 0.01)
            self.assertTrue(np.all(np.isfinite(shadow)))
            np.testing.assert_array_equal(shadow, expose(mesh, light))
        far = merge([panel(), blocker.place((0.72, -0.7, 0))])
        self.assertGreater(expose(far, light)[43, 43, 0], 0.05)
        blocker.vertices[:, 11] = Material.GLOW
        emissive = merge([panel(), blocker])
        np.testing.assert_allclose(expose(emissive, light)[43, 43], direct[43, 43])
        np.testing.assert_array_equal(expose(mesh, light, indirect=6), expose(mesh, light, indirect=6))

    def test_shadow_range_does_not_depend_on_the_camera_focus_box(self):
        far = Lamp((12, -6, 0), (500, 300, 180), radius=0.4, reach=22, shadow_rays=5)
        mesh = merge([panel(), ball((6, -3, 0), 0.5, "939fbc")])
        self.assertGreater(expose(panel(), far)[43, 43, 0], 0.05)
        self.assertEqual(expose(mesh, far)[43, 43, 0], 0)

    def test_input_validation(self):
        light = Lamp([1, 2, 3], (1, 1, 1))
        self.assertIsInstance(light.position, tuple)
        for change in (
            {"target": (1, 2, 3)},
            {"position": (0, 1)},
            {"color": (1, 0, -1)},
            {"radius": 0},
            {"reach": np.inf},
            {"beam": 200},
            {"feather": 2},
            {"shadow_rays": 17},
            {"shadow_rays": 0.5},
        ):
            with self.assertRaises(ValueError):
                replace(light, **change)
        with self.assertRaises(ValueError):
            expose(panel(), *([light] * 9))
        with self.assertRaises(ValueError):
            expose(panel(), "spot")
