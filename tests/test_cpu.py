# SPDX-License-Identifier: Apache-2.0
"""Optimized traversal and multi-process frame preparation."""

import os
import tempfile
import unittest
from pathlib import Path
from threading import Barrier, get_ident
from types import ModuleType
from unittest.mock import patch

import numpy as np
from PIL import Image

from examples import pose_study
from fableframe import Camera, FrameRange, Lighting, Material, Mesh, merge, render
from fableframe.finish import thread_safe
from fableframe.geometry import ball, surface
from fableframe.production import Production, Take, atomic_png, worker_threads
from fableframe.renderer import _load


def stamp(image, t):
    image.putpixel((0, 0), (round(t * 20), 43, 61))
    return image


def fail_after_start(image, t):
    if t >= 1:
        raise ValueError("Invalid graphic")
    return image


class Processor(unittest.TestCase):
    def test_native_rgb_cache_and_other_png_modes(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "plate.png"
            rgb = Image.new("RGB", (37, 45), "#7bc578")
            with patch.object(Image.Image, "save", side_effect=AssertionError):
                atomic_png(path, rgb)
            with Image.open(path) as cached:
                self.assertEqual(cached.tobytes(), rgb.tobytes())
                self.assertEqual(cached.info["srgb"], 0)
            original = path.read_bytes()
            with patch("fableframe.production.pack_rgb", side_effect=RuntimeError):
                with self.assertRaises(RuntimeError):
                    atomic_png(path, rgb)
            self.assertEqual(path.read_bytes(), original)
            rgba = Image.new("RGBA", (37, 45), "#7bc57836")
            atomic_png(path, rgba)
            with Image.open(path) as cached:
                self.assertEqual(cached.tobytes(), rgba.tobytes())
            rgb.info["icc_profile"] = b"custom profile"
            atomic_png(path, rgb)
            with Image.open(path) as cached:
                self.assertEqual(cached.info["icc_profile"], rgb.info["icc_profile"])

    def test_ordered_composites_and_atomic_failure(self):
        take = Take(pose_study, (64, 96), 2, draft=True)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            scene = Production(take, root, stamp)
            for i in range(take.count):
                image = Image.new("RGB", take.size, (1, 150, i))
                atomic_png(scene.path(take.at(i)), image)
            expected = [image.tobytes() for image in scene.frames()]
            self.assertEqual([image.tobytes() for image in scene.frames(2)], expected)
            with self.assertRaises(ValueError):
                list(scene.frames(jobs=0))
            out = root / "render.mov"
            out.write_bytes(b"previous movie")
            scene.composite = fail_after_start
            with self.assertRaisesRegex(ValueError, "Invalid graphic"):
                scene.video(out, jobs=2)
            self.assertEqual(out.read_bytes(), b"previous movie")

    def test_cached_composites_use_the_loaded_revision_even_after_an_edit(self):
        with tempfile.TemporaryDirectory() as folder:
            script = Path(folder) / "show.py"
            script.write_text("DURATION = 4\n")
            show = ModuleType("show")
            show.__file__ = str(script)
            show.DURATION = 4
            take = Take(show, (32, 24), 1)
            latch = Barrier(2, timeout=5)
            span = FrameRange(1, 3)
            seen = set()

            @thread_safe
            def marked(frame, t):
                seen.add(get_ident())
                latch.wait()
                return stamp(frame, t)

            production = Production(take, folder, marked)
            for i in span.indices(take):
                atomic_png(production.path(i), Image.new("RGB", take.size, (1, 150, i)))
            script.write_text("DURATION = 4\n# next revision\n")
            # A new production must not discover plates from the old script.
            fresh = Production(take, folder, marked)
            self.assertNotEqual(production.cache, fresh.cache)
            self.assertFalse(fresh.path(1).exists())
            with patch.object(production, "_pool", side_effect=AssertionError):
                frames = list(production.frames(jobs=4, span=span))
                self.assertEqual(len(seen), 2)
                self.assertEqual([im.getpixel((0, 0))[0] for im in frames], [20, 40])
                production.composite = None
                clean = list(production.frames(jobs=2, span=span))
                self.assertEqual([im.getpixel((0, 0))[2] for im in clean], [1, 2])

    def test_reader_threads_never_render_a_plate_that_disappears(self):
        with tempfile.TemporaryDirectory() as folder:
            take = Take(pose_study, (32, 24), 1, draft=True)
            production = Production(take, folder)
            for i in range(take.count):
                atomic_png(production.path(i), Image.new("RGB", take.size))
            with (
                patch.object(production, "_read", side_effect=FileNotFoundError),
                patch.object(production, "plate", side_effect=AssertionError),
                self.assertRaises(FileNotFoundError),
            ):
                list(production.frames(jobs=2))

    def test_incomplete_cache_keeps_process_isolation(self):
        with tempfile.TemporaryDirectory() as folder:
            take = Take(pose_study, (32, 24), 1, draft=True)
            production = Production(take, folder, thread_safe(lambda image, t: image))
            with (
                patch.object(production, "_pool", side_effect=RuntimeError("new workers")),
                self.assertRaisesRegex(RuntimeError, "new workers"),
            ):
                list(production.frames(jobs=2))

    def test_thread_budget(self):
        for limit, workers, threads in [
            ("4", 1, 4),
            ("4", 2, 2),
            ("4", 4, 1),
            ("8,2", 3, 2),
            ("1", 4, 1),
        ]:
            with patch.dict(os.environ, OMP_NUM_THREADS=limit):
                self.assertEqual(worker_threads(workers), threads)

    def test_resume_and_random_access(self):
        take = Take(pose_study, (64, 96), 1, draft=True, samples=2, indirect=4)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            parallel = Production(take, root / "pool")
            reference = Production(take, root / "serial")
            parallel.plate(2)
            stat = parallel.path(2).stat()
            parallel.prepare(jobs=2, priority=(3, 1))
            self.assertEqual(stat.st_mtime_ns, parallel.path(2).stat().st_mtime_ns)
            self.assertEqual(len(list(parallel.cache.glob("*.png"))), take.count)
            for i in range(take.count):
                t = take.at(i)
                self.assertEqual(parallel.plate(t).tobytes(), reference.plate(t).tobytes())
            with patch.object(parallel, "_render_pending", side_effect=AssertionError):
                parallel.prepare(jobs=2)
            with self.assertRaises(ValueError):
                parallel.prepare(jobs=0)
            with self.assertRaises(ValueError):
                parallel.prepare(priority=(take.count,))

    def test_tile_rejection_preserves_edges_and_nearby_surfaces(self):
        # A partial foreground rectangle occludes the left half of a wider
        # background. Repeating a small face triggers depth tile snapshots.
        def panel(x0, x1, y, z, color, mat=Material.MATTE):
            return surface([[(x0, y, -z), (x1, y, -z)], [(x0, y, z), (x1, y, z)]], color, mat)

        front = panel(-1, 0.04, 0, 0.8, "273cbd")
        patchwork = panel(-0.02, 0.02, 0.01, 0.02, "ec4569")
        # A visible sliver, an entirely hidden panel, a near-coincident
        # closer panel and two particles, one behind the opaque surface.
        rest = [
            panel(-0.75, 0.85, 0.48, 0.6, "b95d29"),
            panel(-0.6, -0.3, 0.15, 0.3, "5ab764"),
            panel(-0.5, -0.2, -0.00001, 0.16, "e8b137"),
            panel(-0.6, -0.4, 0.41, 0.22, "aaff10", Material.ENERGY),
            panel(-0.3, 0.1, -0.21, 0.06, "44bbff", Material.ENERGY),
        ]
        cam = Camera((0, -2, 0), (0, 0, 0), 42)
        light = Lighting(key=(0, -1, 0), sun=(0.24, -1, 0.15))

        def evaluate(repeats):
            filler = Mesh(patchwork.vertices, np.tile(patchwork.faces, (repeats, 1)))
            return render(
                merge([front, filler, *rest]),
                cam,
                light,
                (113, 127),
                quality=False,
                jitter=(-0.375, 0.125),
                linear=True,
            )

        np.testing.assert_array_equal(evaluate(1), evaluate(65537))

    def test_portable_and_wide_paths(self):
        # Include single and uneven leaves, coincident triangle centroids,
        # rays in different octants, and a triangle crossing the near plane.
        floor = surface(
            [[(-3, -2.1, -0.64), (3, -1, -0.64)], [(-3, 3, -0.64), (3, 3, -0.64)]], "bd9b86"
        )
        gem = ball((-0.29, 0, 0), 0.33, "25c884", Material.METAL, n=19)
        patchwork = merge([floor, gem, ball((0.27, 0.1, 0.07), 0.38, "d42134", Material.SKIN, n=24)])
        # Exercise the last 8x8 and 24x24 tiles and the full hemisphere
        # table. The farther gem is just outside the reflection filter.
        layered = merge(
            [
                patchwork,
                ball((-0.41, 0, 0.405), 0.24, "60e6ad", Material.GEM, n=14),
                ball((0.69, 2.45, 0.83), 0.41, "c1b6ff", Material.GEM, n=17),
            ]
        )
        cam = Camera((0, -2, 0.12), (0, 0, 0), 45)

        def frames(portable):
            with patch.dict(os.environ, FABLEFRAME_PORTABLE=portable):
                _load.cache_clear()
                return [
                    render(
                        mesh,
                        cam,
                        Lighting(),
                        size,
                        quality=quality,
                        indirect=rays,
                        linear=True,
                        jitter=(0.3, -0.41),
                    )
                    for mesh, size, quality, rays in (
                        (floor, (1, 13), False, 15),
                        (merge([floor] * 11), (81, 84), False, 15),
                        (patchwork, (81, 84), False, 15),
                        (patchwork, (139, 103), True, 15),
                        (layered, (49, 73), True, 128),
                        (layered, (48, 47), False, 0),
                    )
                ]

        try:
            expected = frames("1")
            accelerated = frames("0")
            # Drop -march=native without disabling SIMD. On an AVX2 host
            # this loads an additional SSE2 tree into the same process.
            with patch("fableframe.renderer.platform.machine", return_value="generic"):
                baseline = frames("0")
        finally:
            _load.cache_clear()
        for variant in (accelerated, baseline):
            for a, b in zip(expected, variant, strict=True):
                np.testing.assert_array_equal(a, b)
