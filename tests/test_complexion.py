# SPDX-License-Identifier: Apache-2.0
"""Facial reflectance, attenuation through thin features and edge-aware scattering."""

import unittest
from dataclasses import replace

import numpy as np

from fableframe import Camera, Lamp, Lighting, Material, merge, render
from fableframe.geometry import normalize, surface, xyz

CAM = Camera((0, -0.5, 0), (0, 0, 0), 40, fstop=32)
DARK = Lighting(
    exposure=1,
    fog=0,
    bloom=0,
    vignette=0,
    ambient=0,
    bounce=0,
    sky=(0, 0, 0),
    haze=(0, 0, 0),
    key_color=(0, 0, 0),
    sun_color=(0, 0, 0),
    key=(0, -1, 0),
    sun=(0, 1, 0),
    key_radius=0.07,
    subsurface=0,
)


def sheet(roughness=0.44, transmission=0, *, depth=0, curved=False):
    a = np.linspace(-0.253, 0.253, 21)
    x, z = np.meshgrid(a, a)
    k = 2.5 if curved else 0
    return surface(
        xyz(x, depth, z),
        (0.32, 0.195, 0.13),
        Material.COMPLEXION,
        uv=(roughness, transmission),
        normals=normalize(xyz(x * k, -1, z * k)),
    )


def expose(part, light):
    return render(part, CAM, light, (129, 129), quality=False, indirect=0, linear=True)


class Complexion(unittest.TestCase):
    def test_tighter_gloss_under_both_lamps_and_key(self):
        for light in (
            replace(DARK, key_color=(1, 1, 1)),
            replace(DARK, lamps=(Lamp((0, -0.37, 0), (0.12, 0.12, 0.12), 0.023),)),
        ):
            wet = expose(sheet(0.18, curved=True), light)
            dry = expose(sheet(0.53, curved=True), light)
            self.assertGreater(wet[64, 64, 1], dry[64, 64, 1] + 0.061)
            self.assertLess(wet[64, 104, 1], dry[64, 104, 1])
            self.assertTrue(np.all(np.isfinite(wet)))

    def test_backlight_fades_with_thickness_and_rejects_occluders(self):
        # The second parallel surface faces the backlight. A larger gap
        # places it beyond the transmitting depth of the material.
        light = replace(DARK, sun_color=(1, 1, 1))

        def back(depth, power=1):
            mesh = merge([sheet(transmission=power), sheet(depth=depth)])
            return expose(mesh, light)[64, 64]

        opaque = back(0.005, 0)
        thin = back(0.005) - opaque
        thick = back(0.035) - opaque
        self.assertGreater(thin[0], thin[1] * 4)
        self.assertGreater(thin[0], 4 * thick[0])
        self.assertGreater(thick[0], 0.001)
        np.testing.assert_allclose(back(0.1), opaque, atol=1e-6)
        np.testing.assert_allclose(back(0.005, 0.5) - opaque, thin * 0.5, atol=1e-6)
        self.assertTrue(np.isfinite(expose(sheet(-1, 2), light)).all())

    def test_diffusion_keeps_gloss_and_surface_detail(self):
        mesh = sheet(0.144, curved=True)
        light = replace(DARK, key_color=(1, 1, 1))
        mesh.vertices[mesh.vertices[:, 0] > 0, 6:9] *= 0.14
        direct = expose(mesh, light)
        filtered = expose(mesh, replace(light, subsurface=0.017))
        self.assertGreater(np.abs(filtered - direct).max(), 0.01)
        self.assertGreater(filtered[64, 64, 0], direct[64, 64, 0] * 0.85)
        self.assertGreater(filtered[64, 58, 0], filtered[64, 74, 0])
        np.testing.assert_array_equal(direct, expose(mesh, light))

    def test_parameters_are_clamped(self):
        light = replace(DARK, sun_color=(2, 1, 0.5), key_color=(1, 1, 1))
        for low, high in ((-1, 2), (-72, 131)):
            # A constant UV at the bound can round a few ulps inward
            # during perspective-correct interpolation before clamping.
            np.testing.assert_allclose(
                expose(sheet(low, high), light), expose(sheet(0.08, 1), light), atol=1e-6
            )
            np.testing.assert_allclose(
                expose(sheet(high, low), light), expose(sheet(0.85, 0), light), atol=1e-6
            )
