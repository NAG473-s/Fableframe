# SPDX-License-Identifier: Apache-2.0
"""Optimized traversal and multi-process frame preparation."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from examples import pose_study
from fableframe import Camera, Lighting, Material, merge, render
from fableframe.geometry import ball, surface
from fableframe.production import Production, Take, worker_threads
from fableframe.renderer import _load


class Processor(unittest.TestCase):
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

    def test_portable_and_wide_paths(self):
        # Include single and uneven leaves, coincident triangle centroids,
        # rays in different octants, and a triangle crossing the near plane.
        floor = surface(
            [[(-3, -2.1, -0.64), (3, -1, -0.64)], [(-3, 3, -0.64), (3, 3, -0.64)]], "bd9b86"
        )
        gem = ball((-0.29, 0, 0), 0.33, "25c884", Material.METAL, n=19)
        patchwork = merge([floor, gem, ball((0.27, 0.1, 0.07), 0.38, "d42134", Material.SKIN, n=24)])
        cam = Camera((0, -2, 0.12), (0, 0, 0), 45)

        def frames(portable):
            with patch.dict(os.environ, FABLEFRAME_PORTABLE=portable):
                _load.cache_clear()
                return [
                    render(mesh, cam, Lighting(), (81, 84), quality=False, indirect=15, linear=True)
                    for mesh in (floor, merge([floor] * 11), patchwork)
                ]

        try:
            expected = frames("1")
            accelerated = frames("0")
        finally:
            _load.cache_clear()
        for a, b in zip(expected, accelerated, strict=True):
            np.testing.assert_allclose(a, b, rtol=3e-6, atol=1e-6)
