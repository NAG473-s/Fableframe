# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Layered chestnut locks and a handful of loose rim-lit strands."""

from functools import lru_cache

import numpy as np

from fableframe.geometry import Material as M
from fableframe.geometry import ball, merge, spline, tube


@lru_cache
def hair():
    rnd = np.random.default_rng(16)
    parts = [
        ball((0, 0.213, 0.749), (1.06, 0.935, 0.655), "66211b", M.HAIR, n=52),
        ball((0, 0.498, 0.017), (1.04, 0.625, 0.961), "4b1a1c", M.HAIR, n=40),
    ]

    def lock(p, width, tint=None, extra=True):
        color = tint or rnd.choice(["6d2518", "772719", "842c16", "8f311b", "5f1915"])
        profile = [0.35, 1, 0.91, 0.56, 0.012]
        p = np.array(p)
        parts.append(tube(p, width * np.array(profile), color, M.HAIR, steps=23, n=18, flat=0.78))
        if not extra:
            return
        # Trace fine wisps along the lit surface of the main lock.
        center = spline(p, 20)
        thickness = spline(profile, 20)
        for k in range(7):
            off = np.array(
                [rnd.uniform(-0.68, 0.68), rnd.uniform(-0.98, -0.84), rnd.uniform(-0.63, 0.65)]
            )
            strand = center + width * thickness[:, None] * off
            strand[:, 2] += np.linspace(0, rnd.uniform(-0.09, 0.12), 20)
            strand[:, 0] += np.linspace(0, rnd.uniform(-0.14, 0.11), 20) ** 3 * 42
            w = rnd.uniform(0.004, 0.016) * thickness
            parts.append(tube(strand, w, color, M.HAIR, n=5))

    # Side curls behind the ears and at the temples.
    for s in (-1, 1):
        for j in range(7):
            y = 0.76 - j * 0.203
            z = -0.47 + 0.32 * np.sin(j * 0.68) - 0.036 * j
            if j > 3:
                z = -0.13 + 0.041 * (j - 4)
            lock(
                [
                    (s * 0.67, y, 0.625),
                    (s * 0.961, y, 0.46),
                    (s * 1.069, y, 0.237),
                    (s * 1.061, y - 0.045, z + 0.14),
                    (s * 0.931, y - 0.053, z),
                ],
                0.138,
                extra=j > 2,
            )
        for j in range(3):
            y = 0.18 + j * 0.24
            lock(
                [
                    (s * 0.882, y, 0.07),
                    (s * 1.003, y, -0.149),
                    (s * 0.98, y, -0.362),
                    (s * 1.026, y, -0.465),
                    (s * 1.122, y, -0.476 - j * 0.061),
                ],
                0.118,
                extra=False,
            )
    # Large asymmetrical fringe. Keep the brows and eye whites unobstructed.
    lock(
        [
            (0.35, -0.32, 1),
            (0.03, -0.866, 0.824),
            (-0.132, -0.993, 0.585),
            (-0.305, -0.977, 0.444),
            (-0.511, -0.848, 0.521),
        ],
        0.194,
    )
    lock(
        [
            (0.443, -0.377, 1.075),
            (0.067, -0.792, 1.002),
            (-0.37, -0.935, 0.721),
            (-0.709, -0.808, 0.522),
            (-0.879, -0.608, 0.254),
        ],
        0.22,
        "852b16",
    )
    lock(
        [
            (0.42, -0.57, 0.936),
            (0.151, -0.91, 1.046),
            (-0.178, -0.991, 0.915),
            (-0.59, -0.932, 0.703),
            (-0.763, -0.774, 0.577),
        ],
        0.154,
    )
    lock(
        [
            (0.24, -0.381, 1.058),
            (-0.268, -0.637, 1.145),
            (-0.739, -0.65, 0.886),
            (-0.961, -0.517, 0.526),
            (-1.159, -0.53, 0.404),
        ],
        0.221,
    )
    lock(
        [
            (0.289, -0.417, 0.97),
            (0.487, -0.836, 0.841),
            (0.662, -0.819, 0.647),
            (0.907, -0.583, 0.534),
            (1.107, -0.368, 0.572),
        ],
        0.204,
    )
    lock(
        [
            (0.495, -0.369, 0.998),
            (0.649, -0.69, 0.815),
            (0.762, -0.744, 0.674),
            (0.842, -0.639, 0.473),
            (0.98, -0.482, 0.303),
        ],
        0.14,
        "963116",
    )
    lock(
        [
            (0.388, -0.441, 0.985),
            (0.56, -0.758, 0.782),
            (0.604, -0.892, 0.531),
            (0.758, -0.794, 0.421),
            (0.893, -0.579, 0.469),
        ],
        0.117,
    )
    for j in range(9):
        x = -0.96 + 0.24 * j
        z = np.sqrt(1 - x * x)
        s = 1 if x > 0.28 else -1
        lock(
            [
                (x * 0.66, 0.405, 0.54),
                (x * 0.89, 0.21, 0.6 + 0.46 * z),
                (x, -0.16, 0.625 + 0.555 * z),
                (x + s * 0.21, -0.348, 0.52 + 0.6 * z),
                (x + s * 0.335, -0.377, 0.648 + 0.548 * z),
            ],
            rnd.uniform(0.157, 0.247),
        )
    lock(
        [
            (0.536, 0.117, 0.966),
            (0.21, -0.234, 1.248),
            (-0.21, -0.373, 1.311),
            (-0.623, -0.439, 1.116),
            (-0.966, -0.406, 1.194),
        ],
        0.164,
    )
    lock(
        [
            (0.181, 0.251, 1.13),
            (-0.143, 0.085, 1.326),
            (-0.428, -0.02, 1.425),
            (-0.574, -0.084, 1.419),
            (-0.734, -0.132, 1.508),
        ],
        0.063,
    )
    return merge(parts)
