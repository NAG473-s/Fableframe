# SPDX-License-Identifier: Apache-2.0
"""Corneal highlights follow visible light sources independently of iris UVs."""

import unittest
from dataclasses import replace

import numpy as np

from fableframe import Camera, Lamp, Lighting, Material, merge, render
from fableframe.geometry import ball, normalize, surface, xyz

CAM = Camera((0, -2, 0), (0, 0, 0), 35, fstop=32)
DARK = Lighting(
    bloom=0,
    exposure=1,
    fog=0,
    vignette=0,
    ambient=0,
    sky=(0, 0, 0),
    haze=(0, 0, 0),
    key_color=(0, 0, 0),
    sun_color=(0, 0, 0),
)


def lens():
    x = np.linspace(-0.88, 0.88, 71)
    u, v = np.meshgrid(x, x)
    return surface(
        xyz(u, 0, v),
        "319c95",
        Material.CORNEA,
        uv=np.stack((u, v), axis=-1),
        normals=normalize(xyz(u * 0.43, -1, v * 0.43)),
    )


def expose(mesh, light, cam=CAM):
    return render(mesh, cam, light, (129, 129), quality=False, linear=True)


class Cornea(unittest.TestCase):
    def test_reflection_follows_camera_and_coloured_lamp(self):
        iris = lens()
        dark = expose(iris, DARK)
        light = Lamp((0.52, -1, 0.12), (1, 0, 0), 0.13)
        red = expose(iris, replace(DARK, lamps=(light,))) - dark
        other = replace(light, position=(-0.52, -1, 0.12), color=(0, 0, 1))
        blue = expose(iris, replace(DARK, lamps=(other,))) - dark
        self.assertGreater(float(red[:, :, 0].max()), 1)
        self.assertLess(float(red[:, :, 1:].max()), 1e-6)
        self.assertLess(float(blue[:, :, :2].max()), 1e-6)
        self.assertGreater(red[:, :, 0].max(axis=0).argmax(), 73)
        self.assertLess(blue[:, :, 2].max(axis=0).argmax(), 55)
        self.assertLess(red[:, :, 0].max(axis=1).argmax(), 63)
        for x in (-0.56, 0.56):
            camera = replace(CAM, eye=(x, -2, 0))
            image = expose(iris, replace(DARK, key_color=(1, 1, 1), key=(0, -1, 0)), camera)
            self.assertGreater((image[:, :, 0].max(axis=0).argmax() - 64) * x, 2)

    def test_reflection_has_no_illustrated_light_in_the_dark(self):
        iris = lens()
        dark = expose(iris, DARK)
        self.assertLess(float(dark.max()), 0.62)
        iris.vertices[:, 11] = Material.EYE
        self.assertGreater(float(expose(iris, DARK).max()), 1)

    def test_radius_and_occlusion(self):
        iris = lens()
        source = Lamp((0, -1, 0), (1, 1, 1), radius=0.052)
        small = expose(iris, replace(DARK, lamps=(source,)))[:, :, 1]
        big = expose(iris, replace(DARK, lamps=(replace(source, radius=0.3),)))[:, :, 1]
        self.assertGreater(small.max(), big.max())
        self.assertLess(np.count_nonzero(small > 1), np.count_nonzero(big > 1))
        source = replace(source, position=(0.58, -1, 0), shadow_rays=1)
        direct = expose(iris, replace(DARK, lamps=(source,)))[:, :, 1]
        y, x = np.unravel_index(direct.argmax(), direct.shape)
        blocker = ball((0.462, -0.5, 0), 0.107, "111111", n=33)
        mesh = merge([iris, blocker])
        occluded = expose(mesh, replace(DARK, lamps=(source,)))
        np.testing.assert_allclose(occluded[y, x], expose(mesh, DARK)[y, x], atol=1e-6)
        self.assertGreater(direct[y, x], 1)
