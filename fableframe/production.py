# SPDX-License-Identifier: Apache-2.0
"""Resumable frame production, still extraction and deterministic video export."""

import math
import os
import tempfile
from bisect import bisect_right
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from contextlib import closing
from dataclasses import dataclass, field, fields, replace
from hashlib import sha256
from importlib import import_module
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
from types import ModuleType

from PIL import Image

from .edit import FrameRange
from .exposure import Exposure, shot_boundaries
from .media import export
from .media.encoders import native, pack_rgb
from .renderer import _load

ROOT = Path(__file__).parent


@dataclass(frozen=True)
class Take:
    scene: object
    size: tuple[int, int]
    fps: int
    ss: int = 1
    draft: bool = False
    samples: int | None = None
    shutter: float | None = None
    indirect: int | None = None
    cuts: tuple[float, ...] = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, "cuts", shot_boundaries(self.scene))
        if not isinstance(self.ss, int) or not 1 <= self.ss <= 4:
            raise ValueError("Use 1 to 4 spatial samples per axis")
        if not (
            isinstance(self.fps, int)
            and 1 <= self.fps <= 240
            and self.scene.DURATION > 0
            and math.isfinite(self.scene.DURATION)
        ):
            raise ValueError("Invalid frame rate or duration")
        if min(self.size) <= 0 or any(i % 2 for i in self.size):
            raise ValueError("Frame dimensions must be positive and even")
        if self.count < 1:
            raise ValueError("The scene must contain at least one frame")
        self.exposure(0)

    def exposure(self, t):
        # A shot can specify its own sampling for close-ups and rapid action.
        # Explicit command-line overrides always take precedence.
        fn = getattr(self.scene, "exposure", None)
        base = Exposure() if self.draft or fn is None else fn(t)
        overrides = {
            name: getattr(self, name)
            for name in ("samples", "shutter", "indirect")
            if getattr(self, name) is not None
        }
        return replace(base, **overrides) if overrides else base

    @property
    def count(self):
        return round(self.scene.DURATION * self.fps)

    def at(self, index):
        return index / self.fps

    def render_time(self, t):
        remap = getattr(self.scene, "scene_time", None)
        moment = t if remap is None else remap(t)
        if not math.isfinite(moment):
            raise ValueError("The scene clock must return a finite time")
        return moment

    def shot_keys(self):
        """Hash optional per-shot dependencies once per production, in edit order."""
        sources = getattr(self.scene, "SHOT_SOURCES", None)
        if sources is None:
            return ()
        if not isinstance(sources, (list, tuple)) or len(sources) != len(self.cuts) + 1:
            raise ValueError("Provide one SHOT_SOURCES entry per shot, including the first")
        root = Path(self.scene.__file__).parent
        files = {}
        keys = []
        for paths in sources:
            if not isinstance(paths, (tuple, list)):
                raise ValueError("Each SHOT_SOURCES entry must be a list or tuple of paths")
            key = sha256()
            for name in paths:
                if not isinstance(name, (str, Path)):
                    raise ValueError("SHOT_SOURCES must contain file paths")
                path = Path(name)
                if path not in files:
                    files[path] = sha256((root / path).read_bytes()).digest()
                key.update(os.fsencode(path))
                key.update(b"\0")
                key.update(files[path])
            keys.append(key.hexdigest()[:16])
        return tuple(keys)

    def cache_key(self):
        key = sha256(
            repr(
                (
                    self.size,
                    self.ss,
                    self.draft,
                    self.fps,
                    self.samples,
                    self.shutter,
                    self.indirect,
                    self.cuts,
                    self.scene.DURATION,
                )
            ).encode()
        )
        script = Path(self.scene.__file__)
        files = [
            ROOT / f
            for f in (
                "acting.py",
                "animation.py",
                "camera.py",
                "contact.py",
                "drape.py",
                "lamps.py",
                "edit.py",
                "production.py",
                "exposure.py",
                "renderer.py",
                "geometry.py",
                "biped.py",
                "walk.py",
                "skeleton.py",
                "groom.py",
                "effects.py",
            )
        ]
        files += sorted((ROOT / "native").glob("*.?pp"))
        files.append(script)
        files += [script.parent / f for f in getattr(self.scene, "SOURCES", ())]
        for f in files:
            key.update(f.name.encode())
            key.update(f.read_bytes())
        return key.hexdigest()[:16]


class Production:
    def __init__(self, take, cache, composite=None):
        self.take = take
        self.composite = composite
        self.shots = take.shot_keys()
        self.cache = Path(cache) / take.cache_key()
        self.cache.mkdir(exist_ok=True, parents=True)

    def path(self, t):
        # Time-remapped stills can share a plate. Motion exposures also depend
        # on the values of the time map on both sides of the output instant.
        profile = self.take.exposure(t)
        moment = self.take.render_time(t)
        # Keep a readable time but distinguish adjacent instants down to
        # floating point precision, even on opposite sides of a hard cut.
        stamp = f"{moment:.17g}"
        if profile.samples > 1 and profile.shutter > 0:
            stamp += f"_{t:.17g}"
            if hasattr(self.take.scene, "scene_time"):
                clock = tuple(
                    float(self.take.render_time(at))
                    for at, _ in profile.instants(
                        t, self.take.fps, self.take.scene.DURATION, self.take.cuts
                    )
                )
                stamp += "_" + sha256(repr(clock).encode()).hexdigest()[:16]
        if self.shots:
            # The shutter never sees the previous shot at a cut.
            stamp += "_" + self.shots[bisect_right(self.take.cuts, t)]
        return self.cache / f"{stamp}_{profile.samples}_{profile.shutter:.17g}_{profile.indirect}.png"

    @staticmethod
    def _read(path):
        with Image.open(path) as image:
            image.load()
            return image

    def plate(self, t):
        if not math.isfinite(t) or t < 0 or t >= self.take.scene.DURATION:
            raise ValueError("Time is outside the film")
        path = self.path(t)
        if path.is_file():
            return self._read(path)
        image = self.take.exposure(t).integrate(self.take, t)
        atomic_png(path, image)
        return image

    def frame(self, t):
        image = self.plate(t)
        return self.composite(image, t) if self.composite else image

    def _pool(self, jobs, composite=None):
        if not isinstance(self.take.scene, ModuleType):
            raise ValueError("Parallel rendering requires an importable scene module")
        # Compile once. Each worker loads this shared library into a clean
        # interpreter, avoiding OpenMP state inherited across fork().
        _load()
        native("master")
        options = {
            f.name: getattr(self.take, f.name)
            for f in fields(self.take)
            if f.init and f.name != "scene"
        }
        threads = worker_threads(jobs)
        return ProcessPoolExecutor(
            max_workers=jobs,
            mp_context=get_context("spawn"),
            initializer=start_worker,
            initargs=(self.take.scene.__name__, options, self.cache, self.shots, threads, composite),
        )

    def _render_pending(self, pending, jobs):
        if jobs == 1:
            for i in pending:
                self.plate(self.take.at(i))
                yield i
            return
        with self._pool(jobs) as pool:
            submitted = [pool.submit(prepare_one, i) for i in pending]
            try:
                for future in as_completed(submitted):
                    yield future.result()
            finally:
                for future in submitted:
                    future.cancel()

    def _indices(self, span):
        if span is None:
            span = FrameRange(0, self.take.count)
        if not isinstance(span, FrameRange):
            raise ValueError("Choose a FrameRange inside the take")
        return span.indices(self.take)

    def prepare(self, jobs=1, *, priority=(), span=None):
        """Cache frames independently. Only the final encode needs timeline order."""
        if not isinstance(jobs, int) or jobs < 1:
            raise ValueError("Use a positive number of parallel jobs")
        indices = self._indices(span)
        count = len(indices)
        first = dict.fromkeys(priority)
        if any(type(i) is not int or i not in indices for i in first):
            raise ValueError("Priority frame outside the selected range")

        # A time-remapped hold may have many output frames but only one
        # clean plate. Assign its first occurrence to exactly one worker.
        owners = {}
        repeats = {}
        pending = {}
        for i in dict.fromkeys((*first, *indices)):
            t = self.take.at(i)
            path = self.path(t)
            if path in owners:
                repeats[owners[path]] += 1
            elif not path.is_file():
                owners[path] = i
                repeats[i] = 1
                pending[i] = self.take.exposure(t).samples
        cached = count - sum(repeats.values())
        print(f"Frame cache: {self.cache} ({cached}/{count} ready)", flush=True)
        if not pending:
            return
        jobs = min(jobs, len(pending))
        if jobs > 1:
            print(f"Using {jobs} workers with {worker_threads(jobs)} OpenMP thread(s) each", flush=True)
        # Kick off longer exposures first to reduce the tail on many-core
        # machines. The stable sort keeps priority frames in caller order.
        order = list(pending)
        if jobs > 1:
            order.sort(key=lambda i: -math.inf if i in first else -pending[i])
        total = sum(pending.values())
        sampled = 0
        ready = cached
        start = last = perf_counter()
        for n, i in enumerate(self._render_pending(order, jobs)):
            ready += repeats[i]
            sampled += pending[i]
            now = perf_counter()
            if now - last >= 30 or ready == count or n == 0 or ready % 12 == 0:
                remaining = (total - sampled) * (now - start) / sampled
                minutes = round(remaining / 60)
                print(
                    f"Prepared {ready}/{count} (frame {i}, {sampled}/{total} new samples, "
                    f"estimated {minutes // 60}h {minutes % 60:02d}m left)",
                    flush=True,
                )
                last = now

    def _finish(self, i):
        # Never render from a reader thread. A cache entry removed during
        # export is an error, even if a different scene could rebuild it.
        t = self.take.at(i)
        image = self._read(self.path(t))
        return self.composite(image, t) if self.composite else image

    def frames(self, jobs=1, *, span=None):
        """Yield final RGB frames in edit order with bounded lookahead.

        Fully cached frames can share this interpreter for plain reads and
        explicitly thread-safe overlays. All other parallel compositors must
        be importable, independent functions.
        """
        if not isinstance(jobs, int) or jobs < 1:
            raise ValueError("Use a positive number of parallel jobs")
        indices = self._indices(span)
        jobs = min(jobs, len(indices))
        share = (
            self.composite is None
            or getattr(self.composite, "__fableframe_thread_safe__", False) is True
        )
        if jobs > 1 and share and all(self.path(self.take.at(i)).is_file() for i in indices):
            # Keep the loaded scene and compositor together. Avoid importing
            # edited sources and serializing entire RGB frames a second time.
            executor = ThreadPoolExecutor(max_workers=jobs)
            finish = self._finish
        elif jobs > 1 and self.composite is not None:
            executor = self._pool(jobs, self.composite)
            finish = composite_one
        else:
            for i in indices:
                yield self.frame(self.take.at(i))
            return
        with executor as pool:
            # One frame on deck per worker, plus the next one to be encoded.
            # Waiting in submission order keeps slow frames in their place.
            pending = deque()
            for i in indices:
                pending.append(pool.submit(finish, i))
                if len(pending) > jobs:
                    yield pending.popleft().result()
            while pending:
                yield pending.popleft().result()

    def video(self, path, audio=None, *, master=None, qp=18, jobs=1, span=None, copies=()):
        self._indices(span)
        with closing(self.frames(jobs, span=span)) as frames:
            export(self.take, frames, path, audio, master=master, qp=qp, span=span, copies=copies)


def worker_threads(jobs):
    """Split the OpenMP thread budget across independent frame workers."""
    limit = os.environ.get("OMP_NUM_THREADS", "").split(",", 1)[0].strip()
    if limit.isdecimal() and int(limit) > 0:
        cores = int(limit)
    elif hasattr(os, "sched_getaffinity"):
        cores = len(os.sched_getaffinity(0))
    else:
        cores = os.cpu_count() or 1
    return max(1, cores // jobs)


_worker = None


def start_worker(module, options, cache, shots, threads, composite):
    global _worker
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    _worker = Production(Take(import_module(module), **options), cache.parent, composite)
    if _worker.cache != cache or _worker.shots != shots:
        raise RuntimeError("Scene or renderer changed while starting frame workers")


def prepare_one(i):
    # Return only a frame number. Workers atomically publish their own PNGs.
    _worker.plate(_worker.take.at(i))
    return i


def composite_one(i):
    return _worker.frame(_worker.take.at(i))


def atomic_png(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "frame.png"
        # Reuse the lossless MOV encoder for ordinary sRGB plates. Let
        # Pillow preserve alpha channels and custom profiles on other stills.
        if (
            image.mode == "RGB"
            and image.info in ({}, {"srgb": 0})
            and image.width * image.height <= 36_000_000
        ):
            staged.write_bytes(pack_rgb(image.tobytes(), image.size))
        else:
            image.save(staged, compress_level=2)
        os.replace(staged, path)
