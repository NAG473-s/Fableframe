# SPDX-License-Identifier: Apache-2.0
"""Projection, blocking, focus and continuous camera moves."""

import unittest
from dataclasses import replace

import numpy as np

from fableframe import (
    Camera,
    CameraTrack,
    Lighting,
    Material,
    orbit,
    project,
    pull_focus,
    render,
    unproject,
)
from fableframe.geometry import ball


class Blocking(unittest.TestCase):
    def test_roundtrip_and_pole_views(self):
        for size in [(1080, 1920), (999, 559), (256, 256)]:
            for pitch in (-90, 0, 49, 90):
                camera = orbit((1.5, 1, 0.6), 3.4, -42, pitch, roll=37)
                expected = np.array([[[0, 3, 5], [-110, 31, 0.5]], [[61, 321, 12], [20, 600, 1]]])
                original = expected.copy()
                world = unproject(camera, expected, size)
                np.testing.assert_array_equal(expected, original)
                np.testing.assert_allclose(project(camera, world, size), original, atol=1e-10)

    def test_dolly_zoom_and_composition(self):
        for lens in [23, 45, 80]:
            for size in [(1080, 1920), (1279, 718)]:
                subject = (1, -3, 0.9)
                cam = orbit(subject, 2, 45, 12, roll=-31, lens=lens, size=size, screen=(0.2, 0.71))
                x, y, depth = project(cam, subject, size)
                self.assertAlmostEqual((x + 0.5) / size[0], 0.2)
                self.assertAlmostEqual((y + 0.5) / size[1], 0.71)
                self.assertAlmostEqual(depth, 2 * lens / 36)
                self.assertAlmostEqual(depth, cam.focus)
                start, end = unproject(cam, [(0, 0, depth), (*size, depth)], size)
                self.assertAlmostEqual(np.linalg.norm(end - start), 2 * np.hypot(*size) / max(size))

    def test_native_raster_agrees_with_pixel_centers(self):
        size = (112, 165)
        point = (1.1, -0.5, 0.25)
        camera = orbit(point, 2.6, -63, 24, roll=33, screen=(0.7, 0.34), size=size, fstop=32)
        mesh = ball(point, 0.044, "ff0000", Material.UNLIT, n=24)
        light = Lighting(sun_color=(0, 0, 0), sky=(0, 0, 0), haze=(0, 0, 0), bloom=0)
        rgb = render(mesh, camera, light, size, quality=False, linear=True)
        y, x = np.where(rgb[..., 0] > 0.3)
        self.assertGreater(len(y), 10)
        np.testing.assert_allclose([x.mean(), y.mean()], project(camera, point, size)[:2], atol=0.25)

    def test_axial_focus_changes_in_diopters(self):
        camera = Camera((0, -4, 1), (0, 0, 1))
        self.assertAlmostEqual(pull_focus(camera, (3, 0, 1)).focus, 4)
        self.assertAlmostEqual(pull_focus(camera, 1, (3, 0, 1), 0.5).focus, 1.6)
        self.assertIsNone(camera.focus)
        for bad in [0, -3, -np.inf, np.nan, (0, -5, 3)]:
            with self.assertRaises(ValueError):
                pull_focus(camera, bad)

    def test_track_endpoints_and_turn(self):
        a = Camera(roll=350, lens=25, focus=1, fstop=2)
        b = Camera(roll=10, lens=100, focus=4, fstop=8)
        move = CameraTrack((1, a), (3, b))
        a.eye = (0, 0, 0)
        self.assertEqual(move.at(-2).eye, (0, -4, 1))
        self.assertAlmostEqual(move.at(2).roll, 360)
        self.assertAlmostEqual(move.at(2).lens, 50)
        self.assertAlmostEqual(move.at(2).fstop, 4)
        self.assertAlmostEqual(move.at(2).focus, 1.6)
        self.assertAlmostEqual(move.at(4).focus, 4)
        # When all keys use autofocus the camera keeps following the target.
        c = Camera()
        follow = CameraTrack((0, c), (1, replace(c, eye=(1, -3, 1))), (3, replace(c, eye=(3, -3, 1))))
        self.assertIsNone(follow.at(0.5).focus)
        left = (follow.at(1).eye[0] - follow.at(1 - 1e-5).eye[0]) * 1e5
        right = (follow.at(1 + 1e-5).eye[0] - follow.at(1).eye[0]) * 1e5
        self.assertAlmostEqual(left, right, places=4)

    def test_invalid_moves(self):
        for camera in (Camera(lens=0), Camera(focus=0), Camera(roll=np.nan), Camera(eye=(0, 0, 1))):
            with self.assertRaises(ValueError):
                CameraTrack((0, camera))
        with self.assertRaises(ValueError):
            CameraTrack((1, Camera()), (1, Camera()))
        with self.assertRaises(ValueError):
            project(Camera(), (0, -4, 0), (12, 12))
        with self.assertRaises(ValueError):
            unproject(Camera(), (0, 2, 0), (12, 12))
        with self.assertRaises(ValueError):
            orbit((0, 0, 0), 0)
        with self.assertRaises(ValueError):
            orbit((0, 0, 0), 1, size=(0, 1))
        with self.assertRaises(ValueError):
            pull_focus(Camera(), 1, 2, 2)
        crossing = CameraTrack((0, Camera()), (2, Camera(eye=(0, 4, 1))))
        with self.assertRaises(ValueError):
            crossing.at(1)
