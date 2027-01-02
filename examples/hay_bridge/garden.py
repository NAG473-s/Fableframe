# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Perennial beds, grass blades and birds on the approach to the mill."""

from functools import lru_cache

import numpy as np

from fableframe import Material as M
from fableframe import Mesh, merge
from fableframe.geometry import normalize, tubes, xyz

from .joinery import bunch, strand_color


def leaves(points, tip, width, tint):
    """Fold a pair of facets around the vein of each blade."""
    count = len(points)
    bend = (tip - points) * [0.31, 0.31, 0.671] + points
    across = normalize(xyz((tip - points)[:, 1], -(tip - points)[:, 0], 0)) * width[:, None]
    p = np.stack([points, bend + across, bend + np.array([0, 0, 0.029]), bend - across, tip], axis=1)
    n = normalize((tip - points) * [-1, -1, 0.91])
    v = np.zeros((count, 5, 12), np.float32)
    v[:, :, :3] = p
    v[:, :, 3:6] = n[:, None, :] + across[:, None, :] * np.array([0, 5, 0, -5, 0])[None, :, None]
    v[:, :, 6:9] = tint[:, None, :] * np.array([0.56, 0.958, 1, 0.959, 1.076])[None, :, None]
    v[:, :, 11] = M.LEAF
    faces = [[0, 1, 2], [0, 2, 3], [2, 1, 4], [2, 4, 3]]
    idx = np.array(faces, np.int32) + 5 * np.arange(count, dtype=np.int32)[:, None, None]
    return Mesh(v.reshape(-1, 12), idx.reshape(-1, 3))


def bed(rng, x0, y0, area, n):
    x = rng.uniform(-1, 1, n) * area[0] + x0
    y = rng.uniform(-1, 1, n) * area[1] + y0
    base = xyz(x, y, rng.uniform(-0.119, -0.043, n))
    height = rng.uniform(0.14, 0.418, n) * (0.92 + 0.26 * np.sin(x * 1.984))
    tip = base + xyz(rng.uniform(-0.181, 0.181, n), rng.uniform(-0.19, 0.19, n), height)
    widths = rng.uniform(0.011, 0.072, n)
    tint = strand_color(rng.choice(["157945", "459c36", "76b81d", "a1c626", "849932", "64a51e"], n))
    parts = [leaves(base, tip, widths, tint)]
    nflowers = n // 17
    top = tip[:nflowers] + np.array([0, 0, 0.165])
    stems = np.stack((base[:nflowers], top), axis=1)
    parts.append(tubes(stems, 0.009, "42882a", M.LEAF, 4))
    radius = rng.uniform(0.038, 0.082, (nflowers, 1))
    phi = np.linspace(0, np.pi * 2, 5, endpoint=False)[None, :] + rng.uniform(0, 6, (nflowers, 1))
    colors = rng.choice(["ff4c53", "f76527", "ffeccb", "ff8fa5", "fff7ce", "fff7eb"], nflowers)
    offsets = xyz(np.sin(phi) * radius * 0.62, np.cos(phi) * radius * 0.62, radius * 0.057)
    petals = top[:, None, :] + offsets
    scales = radius[:, None, :] * np.array([0.473, 0.451, 0.325])
    parts.append(
        bunch(
            petals.reshape(-1, 3),
            np.repeat(scales[:, 0, :], 5, axis=0),
            np.repeat(colors, 5),
            M.LEAF,
            6,
        )
    )
    parts.append(
        bunch(
            top + radius * [0, 0, 0.174],
            radius * [0.457, 0.473, 0.346],
            ["ffa12a"] * nflowers,
            M.LEAF,
            6,
        )
    )
    return merge(parts)


@lru_cache(maxsize=1)
def gardens():
    rng = np.random.default_rng(180)
    parts = []
    for s in (-1, 1):
        for d in (-1, 1):
            parts.extend(
                [
                    bed(rng, s * 10.54, d * 2.821, (4.751, 0.628), 899),
                    bed(rng, s * 7.384, d * 4.632, (1.49, 1.16), 412),
                    bed(rng, s * 16.928, d * 2.986, (2.274, 0.712), 389),
                ]
            )
    return merge(parts)


def flock(t):
    path = []
    for i in range(7):
        a, b = i % 4, i // 4
        x = -9.56 + 2.38 * t - 1.42 * a
        y = 21.4 - 1.829 * a + 7.13 * b
        z = 7.981 + 0.489 * np.cos(i * 13.171 + 2.44 * t) + 1.146 * b
        wing = 0.316 * np.sin(10.47 * t + 3.474 * i)
        path.append(
            [
                (x - 0.21, y - 0.56, z + wing),
                (x - 0.039, y - 0.276, z + 0.16 + wing * 0.41),
                (x, y, z),
                (x - 0.039, y + 0.276, z + 0.16 + wing * 0.41),
                (x - 0.21, y + 0.56, z + wing),
            ]
        )
    return tubes(path, [0.001, 0.062, 0.047, 0.061, 0.001], "222240", M.MATTE, 5, steps=9)
