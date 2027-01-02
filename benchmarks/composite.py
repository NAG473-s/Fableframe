# SPDX-License-Identifier: Apache-2.0
"""Compare serializable and shared compositors with cold application caches."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from importlib import import_module
from multiprocessing import get_context
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from PIL import Image

from fableframe.media.encoders import native
from fableframe.production import Production, Take
from fableframe.renderer import _load

FILMS = ("firefly", "sliding_boot", "hay_bridge", "test663")


def measure(name, source, fps, jobs, shared):
    scene = import_module("examples." + name)
    with Image.open(source) as image:
        take = Take(scene, image.size, fps)
    if not shared:
        # Simulate the original behavior without changing scene content.
        del scene.composite.__fableframe_thread_safe__
    _load()
    native("master")
    with TemporaryDirectory(dir=source.parent) as root:
        production = Production(take, root, scene.composite)
        for i in range(take.count):
            plate = production.path(take.at(i))
            if not plate.exists():
                plate.hardlink_to(source)
        started = perf_counter()
        digest = sha256()
        for frame in production.frames(jobs=jobs):
            digest.update(frame.tobytes())
        return take.count, perf_counter() - started, digest.hexdigest()


def compare(scene, source, args):
    times = {"spawn": [], "share": []}
    reference = None
    for i in range(args.rounds):
        for label in reversed(times) if i % 2 else times:
            # One fresh Python interpreter per measurement. Otherwise memoized
            # 3D card artwork would carry over to subsequent threaded trials.
            with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as executor:
                n, elapsed, digest = executor.submit(
                    measure, scene, source, args.fps, args.jobs, label == "share"
                ).result()
            if reference is None:
                reference = digest
            if digest != reference:
                raise RuntimeError(f"Different RGB stream for {scene} in {label} mode")
            print(scene, n, label, f"{elapsed:.3f}s", digest, flush=True)
            times[label].append(elapsed)
    print(scene, "medians", {k: round(median(v), 3) for k, v in times.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", default=3, type=int)
    parser.add_argument("--jobs", default=4, type=int)
    parser.add_argument("--fps", default=2, type=int)
    parser.add_argument("--film", choices=FILMS, action="append")
    parser.add_argument("--plate", type=Path, help="Reuse a local RGB still for all overlays")
    args = parser.parse_args()
    if args.rounds < 1 or args.jobs < 2 or not 1 <= args.fps <= 240:
        parser.error("Use positive rounds, two or more jobs and 1 to 240 fps")
    with TemporaryDirectory() as folder:
        source = Path(folder) / "plate.png"
        if args.plate:
            with Image.open(args.plate) as frame:
                frame.convert("RGB").save(source, compress_level=2)
        else:
            rng = np.random.default_rng(763)
            field = rng.integers(108, 132, (1920, 1080), dtype=np.uint8)
            Image.fromarray(field).convert("RGB").save(source, compress_level=2)
        for scene in args.film or FILMS:
            compare(scene, source, args)


if __name__ == "__main__":
    main()
