# SPDX-License-Identifier: Apache-2.0
"""Incremental re-rendering across edits and hard camera cuts."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from examples import test663
from fableframe import Exposure
from fableframe.production import Production, Take, atomic_png, start_worker


class ShotCache(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        for name in ("main.py", "lighting.py", "close.py", "wide.py"):
            (self.root / name).write_text(name)
        self.scene = SimpleNamespace(
            __file__=self.root / "main.py",
            DURATION=3,
            CUTS=(1, 2),
            SOURCES=("lighting.py",),
            SHOT_SOURCES=(("close.py",), (Path("wide.py"),), ("close.py",)),
        )

    def production(self):
        return Production(Take(self.scene, (16, 16), 2, samples=4), self.root)

    def test_change_only_renders_affected_shots(self):
        before = self.production()
        times = [before.take.at(i) for i in range(before.take.count)]
        image = Image.new("RGB", before.take.size)
        for t in times:
            atomic_png(before.path(t), image)
        (self.root / "close.py").write_text("new performance")
        edited = self.production()
        self.assertEqual(before.cache, edited.cache)
        self.assertEqual(before.path(1), edited.path(1))
        self.assertNotEqual(before.path(2), edited.path(2))
        with patch.object(Exposure, "integrate", return_value=image) as render:
            edited.prepare()
            self.assertEqual([c.args[-1] for c in render.call_args_list], [0, 0.5, 2, 2.5])
            edited.prepare()
            self.assertEqual(render.call_count, 4)
        (self.root / "lighting.py").write_text("new lighting")
        relit = self.production()
        self.assertTrue(all(edited.path(t) != relit.path(t) for t in times))

    def test_shot_dependencies_follow_output_time(self):
        # Even two stills mapping to the same scene time can have separate inputs.
        self.scene.scene_time = lambda _: 0
        take = Take(self.scene, (16, 16), 2)
        prod = Production(take, self.root)
        self.assertEqual(prod.path(0), prod.path(2))
        self.assertNotEqual(prod.path(0), prod.path(1))

    def test_parallel_queue_priorities_and_repeated_stills(self):
        # Both entries in each shot refer to the same frozen scene. The
        # first and third shots also share the same source files.
        self.scene.scene_time = lambda _: 0
        take = Take(self.scene, (16, 16), 2)
        prod = Production(take, self.root)
        with patch.object(prod, "_render_pending", side_effect=lambda order, jobs: order) as work:
            prod.prepare(jobs=8, priority=(4, 3, 5))
            work.assert_called_once_with([4, 3], 2)

        # Moving shutter exposures remain distinct. Honor explicit priorities
        # and start the remaining work from the longest exposure.
        samples = [1, 23, 7, 7, 2, 14]
        self.scene.exposure = lambda t: Exposure(samples[int(t * 2)])
        with patch.object(prod, "_render_pending", side_effect=lambda order, jobs: order) as work:
            prod.prepare(jobs=2, priority=(4, 0, 4))
            work.assert_called_once_with([4, 0, 1, 5, 2, 3], 2)
            work.reset_mock()
            prod.prepare()
            work.assert_called_once_with([0, 1, 2, 3, 4, 5], 1)

    def test_precise_clocks_distinguish_neighboring_exposures(self):
        self.scene.SHOT_SOURCES = None
        production = self.production()
        self.assertNotEqual(production.path(0.9999999999), production.path(1.0))
        self.scene.scene_time = lambda t: 1 + (t - 1) * 0.1
        slow = production.path(1.0)
        self.scene.scene_time = lambda t: 1 + (t - 1) * 0.2
        self.assertNotEqual(slow, production.path(1.0))
        self.scene.scene_time = lambda t: float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            production.path(1.0)

    def test_validate_sources_at_startup(self):
        for invalid in [(), "shots.py", ((), (), "wide.py"), ((), (3,), ())]:
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "SHOT_SOURCES"):
                self.scene.SHOT_SOURCES = invalid
                self.production()
        self.scene.SHOT_SOURCES = ((), ("missing.py",), ())
        with self.assertRaises(FileNotFoundError):
            self.production()

    def test_worker_rejects_mixed_revisions(self):
        p = self.production()
        (self.root / "close.py").write_text("changed during startup")
        opts = {"size": (16, 16), "fps": 2, "samples": 4}
        with (
            patch("fableframe.production.import_module", return_value=self.scene),
            patch("fableframe.production._worker", None),
            patch.dict("os.environ"),
            self.assertRaisesRegex(RuntimeError, "changed"),
        ):
            start_worker("main", opts, p.cache, p.shots, 1, None)

    def test_production_edits(self):
        take = Take(test663, test663.SIZE, test663.FPS)
        original = Production(take, self.root)
        read = Path.read_bytes

        def affected(filename):
            def modified(path):
                return read(path) + (b"# edited" if path.name == filename else b"")

            with patch.object(Path, "read_bytes", modified):
                edited = Production(take, self.root)
            return [
                i for i in range(take.count) if original.path(take.at(i)) != edited.path(take.at(i))
            ]

        changed = affected("reaction.py")
        self.assertEqual(changed, list(range(514, 612)))
        self.assertEqual(sum(take.exposure(take.at(i)).samples for i in changed), 1070)
        self.assertEqual(affected("duel.py"), [*range(36, 90), *range(172, 264)])
        self.assertEqual(affected("reward.py"), list(range(354, 514)))
        self.assertEqual(affected("props.py"), list(range(612)))
        self.assertEqual(affected("contact.py"), list(range(612)))
        self.assertEqual(affected("finish.py"), [])
        self.assertEqual(affected("titles.py"), [])
