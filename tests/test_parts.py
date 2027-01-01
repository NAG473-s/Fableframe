# SPDX-License-Identifier: Apache-2.0
"""Exercise offline, deterministic sharing of 3D work between independent hosts."""

import argparse
import json
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image

from examples import pose_study, test663
from fableframe import Exposure
from fableframe.__main__ import part
from fableframe.parts import MANIFEST, assignments, receive_parts, write_part
from fableframe.production import Production, Take


class Parts(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.scene = SimpleNamespace(
            __file__=__file__, DURATION=2, exposure=lambda t: Exposure([1, 2, 1, 4][int(t * 2)])
        )
        self.take = Take(self.scene, (24, 32), 2)
        self.files = [self.root / name for name in ("left.zip", "right.zip")]

    def host(self, name):
        return Production(self.take, self.root / name)

    def publish(self):
        def draw(take, t):
            return Image.new("RGB", take.size, (int(t * 100), 0, 0))

        with patch.object(Exposure, "integrate", side_effect=draw) as render:
            for i, path in enumerate(self.files, start=1):
                write_part(self.host(f"host_{i}"), path, i, 2)
        self.assertEqual(render.call_count, self.take.count)

    def test_exact_balance_and_stable_assignment(self):
        p = self.host("one")
        self.assertEqual(assignments(p, 2), [[3], [1, 0, 2]])
        self.publish()
        for other in ("host_1", "host_2", "empty"):
            self.assertEqual(assignments(self.host(other), 2), assignments(p, 2))
        data = self.files[0].read_bytes()
        with patch.object(Exposure, "integrate", side_effect=AssertionError):
            write_part(self.host("host_1"), self.files[0], 1, 2)
        self.assertEqual(data, self.files[0].read_bytes())
        with ZipFile(self.files[0]) as z:
            self.assertEqual(set(z.namelist()), {MANIFEST, p.path(1.5).name})
            self.assertNotIn(str(self.root).encode(), z.read(MANIFEST))
            self.assertEqual(z.getinfo(MANIFEST).date_time, (1980, 1, 1, 0, 0, 0))

    def test_arbitrary_order_no_rerender_and_no_duplicate_stills(self):
        self.publish()
        p = self.host("output")
        with patch.object(Exposure, "integrate", side_effect=AssertionError):
            receive_parts(p, reversed(self.files))
            receive_parts(p, self.files)
            self.assertEqual([im.getpixel((0, 0))[0] for im in p.frames()], [0, 50, 100, 150])
        self.scene.scene_time = lambda t: int(t)
        self.scene.exposure = lambda t: Exposure(1)
        self.assertEqual(assignments(self.host("still"), 2), [[0], [2]])
        with self.assertRaises(ValueError):
            assignments(p, 3)

    def test_invalid_requests(self):
        self.assertEqual(part("1/4"), (1, 4))
        for value in ("0/2", "3/2", "2", "x/y", "1/2/3", "2/-3"):
            with self.subTest(value=value), self.assertRaises(argparse.ArgumentTypeError):
                part(value)
        p = self.host("inputs")
        for args in [(self.files[0], 0, 1), (self.files[0], 1, 2, 0), ("bad.mp4", 1, 2)]:
            with self.assertRaises(ValueError):
                write_part(p, *args)
        for sources in [[], ["unused.zip"] * 5]:
            with self.assertRaises(ValueError):
                receive_parts(p, sources)

    def test_failure_does_not_replace_part_or_import_partial_results(self):
        self.publish()
        p = self.host("output")
        prior = self.files[1].read_bytes()
        with patch.object(Exposure, "integrate", side_effect=RuntimeError("aborted")):
            with self.assertRaisesRegex(RuntimeError, "aborted"):
                write_part(p, self.files[1], 2, 2)
        self.assertEqual(prior, self.files[1].read_bytes())
        for sources in (self.files[:1], [self.files[0]] * 2):
            with self.assertRaises(ValueError):
                receive_parts(p, sources)
            self.assertFalse(list(p.cache.iterdir()))
        self.files[1].write_bytes(prior[:-32])
        with self.assertRaises(ValueError):
            receive_parts(p, self.files)
        self.assertFalse(list(p.cache.iterdir()))

    def test_reject_foreign_frames_before_publication(self):
        self.publish()
        p = self.host("output")
        before = self.files[1]
        with ZipFile(before) as archive:
            entries = {name: archive.read(name) for name in archive.namelist()}
        key = p.path(0).name
        for label in ("checksum", "png", "path", "version", "size"):
            with self.subTest(label=label):
                files = entries.copy()
                info = json.loads(files[MANIFEST])
                if label == "checksum":
                    info["sha256"][key] = "0" * 64
                if label == "png":
                    files[key] = b"invalid"
                    info["sha256"][key] = sha256(files[key]).hexdigest()
                if label == "path":
                    files["../unwanted.txt"] = b"no"
                if label == "version":
                    info["take"] = "different"
                if label == "size":
                    files[key] = bytes(90_000)
                files[MANIFEST] = json.dumps(info).encode()
                with ZipFile(before, "w") as archive:
                    for name, value in files.items():
                        archive.writestr(name, value)
                with self.assertRaises(ValueError):
                    receive_parts(p, self.files)
                self.assertFalse(list(p.cache.iterdir()))
                self.assertFalse((self.root / "unwanted.txt").exists())
        write_part(self.host("host_2"), self.files[1], 2, 2)
        p.path(0).write_bytes(b"existing")
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            receive_parts(p, self.files)
        self.assertEqual(p.path(0).read_bytes(), b"existing")
        self.assertEqual(len(list(p.cache.iterdir())), 1)

    def test_two_real_renderers_match_a_single_master(self):
        take = Take(pose_study, (80, 112), 1, draft=True)
        for i, path in enumerate(self.files, 1):
            write_part(Production(take, self.root / str(i)), path, i, 2, jobs=i)
        result = Production(take, self.root / "assembler")
        receive_parts(result, self.files)
        single = self.root / "single.mov"
        combined = self.root / "combined.mov"
        Production(take, self.root / "solo").video(single)
        with patch.object(Exposure, "integrate", side_effect=AssertionError):
            result.video(combined)
        self.assertEqual(single.read_bytes(), combined.read_bytes())

    def test_all_film_frames_are_assigned_once(self):
        take = Take(test663, test663.SIZE, 24)
        p = Production(take, self.root)
        for n in (2, 4, 8, 16, 32):
            groups = assignments(p, n)
            self.assertEqual(sorted(i for group in groups for i in group), list(range(612)))
            costs = [sum(take.exposure(take.at(i)).samples for i in g) for g in groups]
            self.assertEqual(sum(costs), 8298)
            self.assertLessEqual(max(costs) - min(costs), 10)
