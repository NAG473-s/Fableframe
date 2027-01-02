# SPDX-License-Identifier: Apache-2.0
"""Time the attachment of one eyebrow guide on a posed, dense skin."""

from statistics import median
from time import process_time

import numpy as np

from examples.firefly.portrait import facial_motion, shapes
from examples.sliding_boot.rehearsal import cast
from fableframe import SurfacePin


def measure():
    skin = shapes(42).deform()
    facial_motion(skin, cast(0.35)[0].expression, 1)
    x = np.linspace(0.12, 0.56, 61)
    origins = np.column_stack((x, np.full_like(x, -1.02), 0.195 - 1.04 * (x - 0.36) ** 2))
    direction = (0, 1, 0)

    def separate():
        return tuple(SurfacePin.cast(skin, p, direction, reach=0.6) for p in origins)

    def together():
        return SurfacePin.cast_many(skin, origins, direction, reach=0.6)

    reference = separate()
    assert None not in reference and together() == reference
    timings = {separate: [], together: []}
    for i in range(6):
        for run in (separate, together)[:: 1 - (i % 2) * 2]:
            start = process_time()
            result = run()
            timings[run].append(1000 * (process_time() - start))
            assert result == reference

    first, second = (median(values) for values in timings.values())
    print(f"{len(origins)} roots, {len(skin.faces)} faces, identical pins")
    print(f"Median CPU time {first:.3f} ms separate, {second:.3f} ms together, {first / second:.2f}x")


if __name__ == "__main__":
    measure()
