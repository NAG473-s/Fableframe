# SPDX-License-Identifier: Apache-2.0
"""Photometric, visibility and stability checks for the CPU lighting pipeline."""

import unittest
from dataclasses import replace

import numpy as np

from fableframe import Camera, Lighting, Material, develop, merge, render
from fableframe.geometry import ball, surface

CAMERA = Camera((0, -2, 0), (0, 0, 0), 35, fstop=32)
LIGHT = Lighting(bloom=0, exposure=1, fog=0, vignette=0)


def panel(y, color, mat=Material.UNLIT):
    return surface([[(-1, y, -1), (1, y, -1)], [(-1, y, 1), (1, y, 1)]], color, mat)


def expose(mesh, light=LIGHT, **kwargs):
    return render(mesh, CAMERA, light, (79, 79), quality=False, linear=True, **kwargs)


class LightingTests(unittest.TestCase):
    def test_river_reflects_local_color_when_rays_are_enabled(self):
        floor = surface(
            [[(-3, -4, -0.17), (3, -4, -0.17)], [(-3, 4, -0.17), (3, 4, -0.17)]],
            "00151b",
            Material.WATER,
        )
        camera = Camera((0, -2.36, 0.74), (0, 0.3, 0), 34, fstop=38)

        def reflection(tint, samples):
            scene = merge([floor, ball((0, 0.384, 0.427), 0.423, tint, Material.MATTE, 28)])
            image = render(scene, camera, LIGHT, (87, 99), quality=False, indirect=samples, linear=True)
            self.assertTrue(np.isfinite(image).all())
            # The patch is well below the object and beyond its contact shadow.
            return image[69:81, 41:46].mean(axis=(0, 1))

        np.testing.assert_array_equal(reflection("f0090b", 0), reflection("082bfb", 0))
        red = reflection("f0090b", 10)
        blue = reflection("082bfb", 10)
        self.assertGreater(red[0], blue[0] + 0.01)
        self.assertGreater(blue[2], red[2] + 0.01)

    def test_straw_fibers_follow_the_uv_chart(self):
        a = panel(0, "e6ad58", Material.STRAW)
        b = panel(0, "e6ad58", Material.STRAW)
        b.vertices[:, 9:11] = b.vertices[:, [10, 9]]
        first, second = expose(a), expose(b)
        self.assertTrue(np.isfinite(first).all())
        self.assertGreater(np.abs(first - second).mean(), 0.01)
        np.testing.assert_array_equal(first, expose(a))

    def test_linear_round_trip(self):
        mesh = ball((0, 0, 0), 0.65, "cc4466", Material.SKIN)
        image = render(mesh, CAMERA, LIGHT, (79, 79), quality=False)
        pixels = expose(mesh)
        self.assertEqual(pixels.dtype, np.float32)
        self.assertEqual(image.tobytes(), develop(pixels).tobytes())

    def test_additive_pass_obeys_depth_and_shared_edges(self):
        behind = panel(0.13, (1, 0, 0), Material.ENERGY)
        solid = panel(0, (0, 0.2, 0.4))
        front = panel(-0.2, (0.25, 0.125, 0), Material.ENERGY)
        expected = np.full((77, 77, 3), (0.25, 0.325, 0.4))
        for order in ([front, solid, behind], [behind, solid, front]):
            pixels = expose(merge(order))
            np.testing.assert_allclose(pixels[1:-1, 1:-1], expected, atol=1e-5)

    def test_light_and_scattering(self):
        mesh = merge([ball((0, 0, 0), 0.56, "ef8a64", Material.SKIN), panel(0.8, (0, 0, 0.6))])
        no_scatter = expose(mesh, replace(LIGHT, subsurface=0))
        diffused = expose(mesh, replace(LIGHT, subsurface=0.07))
        mask = no_scatter[..., 0] == 0
        np.testing.assert_array_equal(diffused[mask], no_scatter[mask])
        self.assertGreater(float(np.abs(diffused - no_scatter).max()), 0.02)
        lamp = expose(mesh, replace(LIGHT, point=(0, -0.83, 0), point_color=(0, 0.5, 0)))
        self.assertGreater(lamp[39, 39, 1], diffused[39, 39, 1] + 0.2)

    def test_indirect_reproducibility(self):
        # A nearby colored wall should bounce light onto a neutral surface.
        mesh = merge(
            [
                ball((0, 0, 0), 0.44, "fdfdfd", Material.METAL),
                panel(0.38, "fff9f9", Material.MATTE),
                ball((0.605, -0.165, 0), 0.35, "db1c10", Material.MATTE),
            ]
        )
        regular = expose(mesh)
        bounced = expose(mesh, indirect=8)
        np.testing.assert_array_equal(bounced, expose(mesh, indirect=8))
        self.assertTrue(np.isfinite(bounced).all())
        self.assertGreater(np.abs(bounced - regular).mean(), 0.004)
        self.assertGreater(
            np.abs(bounced - expose(mesh, indirect=8, jitter=(0.2, -0.25))).mean(), 0.001
        )

    def test_invalid_controls(self):
        mesh = merge([])
        for settings in ({"indirect": 129}, {"indirect": -1}, {"jitter": (0.51, 0)}, {"ss": 1.5}):
            with self.assertRaises(ValueError):
                expose(mesh, **settings)
        for settings in ({"point_radius": 0}, {"subsurface": -1}, {"mist": np.nan}):
            with self.assertRaises(ValueError):
                expose(mesh, replace(LIGHT, **settings))
        for pixels in ([0], np.zeros((0, 2, 3)), np.full((1, 1, 3), np.inf)):
            with self.assertRaises(ValueError):
                develop(pixels)
