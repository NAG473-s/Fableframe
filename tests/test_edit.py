# SPDX-License-Identifier: Apache-2.0
"""Timing, random access, and partial renders on the original shot clock."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from examples import hay_bridge
from fableframe import FrameRange, Shot, Timeline
from fableframe.production import Production, Take, atomic_png


class Editing(unittest.TestCase):
    def test_reverse_hold_and_slow_motion(self):
        edit = Timeline(
            Shot("detail", 1.5, 6, -0.5), Shot("pause", 2, 3, 0), Shot("approach", 3, 1, 1.25)
        )
        self.assertEqual(edit.cuts, (1.5, 3.5))
        self.assertEqual(edit.duration, 6.5)
        self.assertEqual(edit.at(5).source, 2.875)
        for t in (1.5, 2.75, 3.49999):
            self.assertEqual(edit.at(t).source, 3)
            self.assertEqual(edit.at(t).shot.name, "pause")
        self.assertEqual(edit.at(3.5).local, 0)
        self.assertEqual(edit.at(1.0).source, 5.5)
        for t in (-0.1, 6.5, float("nan")):
            with self.assertRaises(ValueError):
                edit.at(t)
        with self.assertRaises(ValueError):
            Timeline(Shot("a", 1), Shot("a", 3))
        with self.assertRaises(ValueError):
            Shot("bad", 2, 1, -1)

    def test_shot_edges_match_output_clock(self):
        take = Take(hay_bridge, (72, 128), 24)
        spans = [FrameRange.shot(take, n + 1) for n in range(len(take.cuts) + 1)]
        self.assertEqual([i for span in spans for i in span.indices(take)], list(range(take.count)))
        self.assertIn(FrameRange(276, 339), spans)
        other = Take(SimpleNamespace(DURATION=1, CUTS=(0, 0.101, 0.4, 1)), (16, 16), 10)
        self.assertEqual(FrameRange.shot(other, 2), FrameRange(2, 4))
        for number in (0, -1, 4, 0.5, True):
            with self.assertRaises(ValueError):
                FrameRange.shot(other, number)

    def test_selection_reuses_original_cache_and_overlay_time(self):
        take = Take(hay_bridge, (32, 64), 24, draft=True)
        span = FrameRange(461, 465)
        with tempfile.TemporaryDirectory() as tmp:
            clock = []

            def composite(image, t):
                clock.append(t)
                return image

            prod = Production(take, Path(tmp), composite)

            def queue(order, jobs):
                self.assertEqual(order, [464, 461, 462, 463])
                for n in order:
                    atomic_png(prod.path(take.at(n)), Image.new("RGB", take.size, (n - 400, 0, 0)))
                    yield n

            with patch.object(prod, "_render_pending", side_effect=queue) as draw:
                prod.prepare(jobs=2, priority=(464,), span=span)
                prod.prepare(jobs=2, span=span)
                self.assertEqual(draw.call_count, 1)
            self.assertEqual(
                [im.getpixel((0, 0))[0] for im in prod.frames(span=span)], [61, 62, 63, 64]
            )
            self.assertEqual(clock, [n / 24 for n in range(461, 465)])
            self.assertFalse(prod.path(take.at(460)).exists())
            with self.assertRaises(ValueError):
                prod.prepare(priority=(0,), span=span)
            with self.assertRaises(ValueError):
                prod.prepare(span=FrameRange(5, take.count + 1))
            for bad in ((1, 1), (3, 2), (-1, 4), (1.2, 3)):
                with self.assertRaises(ValueError):
                    FrameRange(*bad)
