# SPDX-License-Identifier: Apache-2.0
"""Time the frozen boot comparison and check every accumulated channel against separate calls."""

import argparse
from hashlib import sha256
from statistics import median
from time import perf_counter

import numpy as np

from examples import sliding_boot
from examples.sliding_boot.scene import FREEZE
from fableframe import StackedViews
from fableframe.exposure import pixel_pattern
from fableframe.renderer import _load


def compare(size, samples, rounds, indirect):
    view = sliding_boot.scene(FREEZE)
    if not isinstance(view, StackedViews):
        raise ValueError("The test expects the two comparison cameras")
    pattern = pixel_pattern(samples)
    _load()

    def separate():
        total = None
        for jitter in pattern:
            frame = view.sample(size, 1, True, indirect=indirect, jitter=jitter, linear=True)
            if total is None:
                total = frame
            else:
                total += frame
        return total

    def shared():
        return view.hold(size, 1, True, indirect, pattern)

    timings = {separate: [], shared: []}
    reference = None
    for i in range(rounds):
        for fn in reversed(timings) if i % 2 else timings:
            start = perf_counter()
            frame = fn()
            elapsed = perf_counter() - start
            if reference is None:
                reference = frame
            np.testing.assert_array_equal(reference, frame)
            timings[fn].append(elapsed)
            print(f"{fn.__name__} {elapsed:.3f} s  SHA-256 {sha256(frame).hexdigest()}", flush=True)
    for fn, times in timings.items():
        print(f"{fn.__name__} median {median(times):.3f} s")
    return timings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", default=4, type=int)
    parser.add_argument("--samples", default=6, type=int)
    parser.add_argument("--scale", default=3, type=int, choices=(1, 2, 3, 4))
    args = parser.parse_args()
    if args.rounds < 1 or not 2 <= args.samples <= 256:
        parser.error("Use positive rounds and 2 through 256 samples")
    size = tuple(i // args.scale for i in sliding_boot.SIZE)
    print(f"{size[0]} x {size[1]} pixels, {args.samples} samples")
    compare(size, args.samples, args.rounds, sliding_boot.exposure(FREEZE).indirect)


if __name__ == "__main__":
    main()
