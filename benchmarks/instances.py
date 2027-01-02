# SPDX-License-Identifier: Apache-2.0
"""Time the construction of repeated meshes. No rendering, H.264 or disk I/O."""

from statistics import median
from time import perf_counter

import numpy as np

from fableframe.geometry import ball, merge


def measure(sides, count, repeats=10):
    rng = np.random.default_rng(42)
    model = ball((0, 0, 0.4), (0.85, 0.49, 0.5), "773ba9", n=sides)
    at = rng.uniform(-4, 4, (count, 3))
    rot = rng.uniform(-180, 180, (count, 3))
    scale = rng.uniform(0.012, 0.28, (count, 3))

    def loop():
        return merge(model.place(*k) for k in zip(at, rot, scale, strict=True))

    def batch():
        return model.instances(at, rot, scale)

    a, b = loop(), batch()
    np.testing.assert_array_equal(a.vertices, b.vertices)
    np.testing.assert_array_equal(a.faces, b.faces)
    del a, b
    times = {loop: [], batch: []}
    for j in range(repeats):
        for method in (loop, batch) if j % 2 == 0 else (batch, loop):
            start = perf_counter()
            result = method()
            times[method].append((perf_counter() - start) * 1000)
            del result
    print(
        f"{count:>4} copies, {sides:>2} sides | loop {median(times[loop]):7.2f} ms "
        f"| batch {median(times[batch]):6.2f} ms | identical geometry"
    )


if __name__ == "__main__":
    for sides, count in ((7, 3600), (12, 768), (24, 128), (40, 32)):
        measure(sides, count)
