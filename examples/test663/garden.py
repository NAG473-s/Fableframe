# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""A sunlit palace ruin above a wooded valley."""

from functools import lru_cache
from itertools import pairwise
from math import cos, pi, sin, tau

import numpy as np

from fableframe.geometry import Material as M
from fableframe.geometry import ball, hoop, merge, normalize, rgb, rings, surface, tube, xyz

STONE = "918187"


def pillar(x, y, h):
    base = [
        (0, 0.69),
        (0.2, 0.69),
        (0.26, 0.64),
        (0.33, 0.56),
        (0.51, 0.52),
        (0.56, 0.56),
        (0.67, 0.52),
        (0.76, 0.43),
        (h - 0.79, 0.406),
        (h - 0.61, 0.5),
        (h - 0.51, 0.49),
        (h - 0.33, 0.64),
        (h - 0.25, 0.64),
        (h - 0.19, 0.72),
        (h - 0.04, 0.72),
        (h, 0.68),
    ]
    parts = [rings([(z, r, r) for z, r in base], STONE, M.STONE, n=16)]
    for z in (0.58, h - 0.56):
        parts.append(hoop((0, 0, z), 0.515, 0.056, "b98252", M.METAL, n=24, sides=6))
    for j in range(10):
        a = j * 0.6283
        parts.append(
            ball(
                (0.37 * np.sin(a), 0.37 * np.cos(a), h * 0.5),
                (0.104, 0.104, h * 0.5 - 0.53),
                "a69591",
                M.STONE,
                n=8,
                power=0.46,
            )
        )
    return merge(parts).place((x, y, -0.02))


def tile(inner, outer, a0, a1, color):
    """A single arc of paving with a rolled edge down to the grout."""
    phi = np.linspace(a0, a1, 12)
    radial = np.linspace(outer, inner, 6)
    points = np.concatenate(
        (
            xyz(outer * np.sin(phi), outer * np.cos(phi), 0)[:-1],
            xyz(radial * sin(a1), radial * cos(a1), 0)[:-1],
            xyz(inner * np.sin(phi), inner * np.cos(phi), 0)[:0:-1],
            xyz(radial * sin(a0), radial * cos(a0), 0)[::-1],
        )
    )
    a = (a0 + a1) * 0.5
    center = np.array([sin(a), cos(a), 0]) * (outer + inner) * 0.5
    inside = normalize(center - points)
    r = np.array([0.002, 0.003, 0.009, 0.021, 0.022])[:, None, None]
    z = np.array([-0.073, -0.015, -0.004, -0.001, 0])[:, None, None]
    p = points + inside * r + z * [0, 0, 1]
    c = rgb(color)
    rim = surface(p, c * np.array([0.43, 0.69, 0.97, 1.079, 1])[:, None, None], M.STONE, closed=True)
    full = center + (p[-1] - center) * np.linspace(0.002, 1, 6)[:, None, None]
    top = surface(full, c, M.STONE, uv=full[:, :, :2] * 0.08, normals=(0, 0, 1), closed=True)
    return merge([rim, top])


@lru_cache
def arena(seed):
    rng = np.random.default_rng(seed)
    floor = ball((0, 0, -0.335), (10, 10, 0.299), "473d4c", M.STONE, n=40, power=0.2)
    parts = [floor]
    radii = [0.429, 1.205, 1.979, 2.139, 2.976, 3.951, 5.307, 7.011, 9.026]
    for j, (inner, outer) in enumerate(pairwise(radii)):
        count = [8, 13, 16, 19, 21, 24, 27, 30][j]
        phi = tau / count
        for i in range(count):
            angle = phi * (i + 0.524 * (j % 2))
            tint = rng.choice(["847984", "736f7a", "837e86", "978789", "847e8b"])
            if j == 2:
                tint = "3a485e"
            parts.append(
                tile(inner, outer, angle, angle + phi, tint).place((0, 0, rng.uniform(-0.0021, 0.0006)))
            )
    parts.append(
        rings(
            [(-0.06, 0.431, 0.431), (-0.003, 0.431, 0.431), (0, 0.393, 0.393), (0, 0.001, 0.001)],
            "504d63",
            M.STONE,
        )
    )
    for r in [0.43, 1.985, 2.137, 2.959, 3.96]:
        parts.append(hoop((0, 0, -0.006), r, 0.013, "c19a5e", M.METAL, n=156, sides=7))
    for j in range(32):
        a = tau * j / 32
        # Inlaid kite shapes link the narrow band of slate to the royal crest.
        u = np.array([0, 0.058, 0, -0.058, 0])
        r = np.array([2.118, 2.063, 1.996, 2.063, 2.118])
        p = xyz(r * sin(a) + u * cos(a), r * cos(a) - u * sin(a), 0.002)
        parts.append(
            surface(np.stack([p, p.mean(axis=0) + 0.002 * (p - p.mean(axis=0))]), "be8d52", M.METAL)
        )
    # A few windblown petals from the orchard, clear of the main duel.
    for j in range(144):
        a = rng.uniform(0, tau)
        r = rng.uniform(1.86, 5.5)
        points = xyz(
            np.array([-0.047, -0.019, 0.026, 0.067]),
            np.array([[-0.006, -0.03, -0.022, 0], [0.003, 0.028, 0.021, 0.001]]),
            np.array([0.014, 0.003, 0.007, 0.029]),
        )
        parts.append(
            surface(points, rng.choice(["daab48", "a36431", "779846"]), M.LEAF).place(
                (sin(a) * r, cos(a) * r, 0), rot=(0, 0, a * 116), scale=rng.uniform(0.49, 0.95)
            )
        )
    return merge(parts)


@lru_cache(maxsize=8)
def flag_weave(length, color):
    """The emblem and trim are fixed in the flag's local UV space."""
    x = np.linspace(-1, 1, 57)
    u = np.linspace(0, 1, 91)[:, None]
    c = np.broadcast_to(rgb(color), (len(u), len(x), 3)).copy()
    stitch = (abs(x) > 0.859) & (abs(x) < 0.964)
    t0 = u - 0.108 * u**11 * abs(x)
    c *= 1 - (0.134 + 0.069 * np.sin(22 * u + 9 * x) * np.cos(8 * x))[..., None]
    c[(t0 > 0.77) & (t0 < 0.81) | stitch] = rgb("dc873e")
    c[:, 1] = c[:, -2] = rgb("ffe096")
    # Gold sun and rays in the weave. The emblem deforms with the fabric.
    theta = np.arctan2(x, (u - 0.358) * length * 2)
    r = np.hypot(x, (u - 0.358) * length * 2)
    star = 0.42 + 0.245 * np.cos(theta * 4) ** 5
    c[(r < star) & (r > star - 0.074)] = rgb("e4b46c")
    c[(r < 0.142) | ((r > 0.201) & (r < 0.234))] = rgb("ffeaaa")
    return x, u, c


@lru_cache(maxsize=1)
def finials():
    parts = []
    parts.append(tube([(-0.705, 0, 0), (0.705, 0, 0)], 0.034, "efad43", M.METAL, n=9))
    for k in (-1, 1):
        parts.append(ball((0.685 * k, 0, 0), 0.067, "e9b668", M.METAL, n=12))
    return merge(parts)


def flag(at, length, color, t, phase):
    x, u, c = flag_weave(length, color)
    gust = t * 1.98 + phase - u * 7.378 + x * 0.519
    y = (
        0.063 * np.cos(7 * x + u * 1.17)
        + 0.031 * np.sin(14 * x + u * 6)
        + 0.14 * u * (1 + np.sin(gust))
    )
    side = 0.17 * np.sin(0.696 * gust + u * 3.1)
    z = -length * u + 0.479 * u**11 * abs(x) + 0.063 * np.sin(gust * 0.84) * u**2
    points = xyz(0.474 * x + side * u**1.91, y, z)
    parts = [surface(points, c, M.FABRIC)]
    for k in (-1, 1):
        a, b = points[-1, 0 if k < 0 else -1], points[-1, 28]
        parts.append(
            tube([a, (a + b) * 0.5 + [0, -0.05, -0.16], b], 0.01, "dfa749", M.FABRIC, n=5, steps=17)
        )
    parts.append(finials())
    return merge(parts).place(at)


@lru_cache(maxsize=8)
def torch_base(h):
    body = rings(
        [
            (0, 0.209, 0.209),
            (0.167, 0.223, 0.223),
            (0.259, 0.177, 0.177),
            (0.336, 0.081, 0.081),
            (h, 0.081, 0.081),
            (h + 0.051, 0.157, 0.157),
            (h + 0.104, 0.196, 0.196),
            (h + 0.243, 0.234, 0.234),
            (h + 0.275, 0.239, 0.239),
        ],
        "865241",
        M.METAL,
        n=19,
    )
    parts = [
        body,
        hoop((0, 0, h + 0.269), 0.235, 0.024, "ffc466", M.METAL, n=24, sides=7),
        hoop((0, 0, h + 0.089), 0.19, 0.027, "cd8548", M.METAL, n=22, sides=6),
    ]
    return merge(parts)


def torch(x, y, h, t):
    parts = [torch_base(h)]
    for j in range(3):
        v = np.linspace(0, 1, 22)[:, None]
        u = np.linspace(-pi, pi, 15)
        phi = t * 8.14 + u * 0.026 + x * 2.7 + j * 3
        r = (0.17 - 0.037 * j) * np.sin(0.426 + 2.712 * v) ** 1.17
        r *= 1 + 0.117 * np.cos(v * 10 + 5.23 * t + x * j)
        sway = 0.068 * np.sin(phi - 3 * v) * v + 0.034 * np.cos(phi * 1.97 + v * 5) * v
        p = xyz(
            (j - 1) * 0.047 + r * np.sin(u) + sway,
            -j * 0.053 - r * np.cos(u),
            h + 0.216 + (0.543 - j * 0.086 + 0.074 * np.cos(t * 7.488 + j * 3 + x)) * v,
        )
        glow = rgb(["ff8d20", "ffc62c", "fff590"][j]) * (1.63 - 0.77 * v**2)[..., None]
        parts.append(surface(p, glow, M.GLOW, closed=True))
    return merge(parts).place((x, y, 0))


def spire(at, r, h):
    parts = [
        rings(
            [
                (0, r, r),
                (h - 0.74, r, r),
                (h - 0.65, 1.15 * r, 1.15 * r),
                (h - 0.496, 1.15 * r, 1.15 * r),
                (h - 0.451, r, r),
                (h + 0.101, 0.966 * r, 0.966 * r),
            ],
            "d9c8ac",
            M.STONE,
            n=21,
        )
    ]
    for j in range(3):
        w = r * (1.23 - 0.276 * j)
        z = h + 0.681 * j * r
        parts.append(
            rings(
                [(z, w, w), (z + 0.18 * r, w, w), (z + r * 1.85, 0.034, 0.034)], "536b8a", M.METAL, n=20
            )
        )
        parts.append(hoop((0, 0, z), w, 0.063, "d19446", M.METAL, n=19, sides=5))
    for j in range(10):
        a = j * tau / 10
        parts.append(
            ball(
                (r * sin(a), r * cos(a), h - 1.42),
                (0.18, 0.18, 0.587),
                "525974",
                M.STONE,
                n=9,
                power=0.57,
            )
        )
    return merge(parts).place(at)


@lru_cache
def courtyard(seed=663):
    rng = np.random.default_rng(seed)
    parts = [arena(seed)]
    for side in (-1, 1):
        for j in range(3):
            x = side * (3.832 + j * 0.94)
            y = (0.598, 4.413, 6.871)[j]
            parts.append(pillar(x, y, 7.21))
            parts.append(ball((x, y, 7.169), (1.198, 1.682, 0.331), STONE, M.STONE, n=10, power=0.21))
        for j in range(6):
            parts.append(
                ball(
                    (side * (0.481 + j * 0.925), 5.429, 0.349),
                    (0.467, 0.372, 0.472),
                    rng.choice(["8e8881", "a39b85", "746e74"]),
                    M.STONE,
                    n=14,
                    power=0.32,
                )
            )
        parts.append(pillar(side * 2.954, 4.841, 5.379))
        parts.append(
            tube([(side * 1.677, 4.556, 4.11), (side * 3.061, 4.556, 4.11)], 0.041, "b97847", M.METAL)
        )
    for i in range(25):
        x, y = rng.uniform(-23, 23), rng.uniform(23, 43)
        h = rng.uniform(2.5, 9)
        parts.append(ball((x, y, -3), (8, 7, h + 2), "668aa0", n=18))
    for x, y, r, h in [
        (-6, 31, 1.64, 9.51),
        (-4.2, 28, 0.834, 8.94),
        (-8.6, 34, 1.36, 8.67),
        (7.5, 30, 1.27, 8.5),
        (9.82, 32, 1.68, 9.128),
    ]:
        parts.append(spire((x, y, 0), r, h))
    return merge(parts)


def decorations(t):
    parts = []
    for side in (-1, 1):
        for j in range(3):
            x = side * (3.832 + j * 0.94)
            y = (0.598, 4.413, 6.871)[j]
            parts.append(
                flag((x - 0.57 * side, y - 0.6, 5.8), 4.97, "9b183d" if side == 1 else "323b92", t, x)
            )
        parts.append(flag((side * 2.388, 4.481, 4.11), 3.38, "a1203c", t, side * 3.7))
        for j in range(3):
            x, y = side * ((3.179 if side < 0 else 2.147) + j * 0.769), 2.833 + j * 1.437
            parts.append(torch(x, y, 1.095 + j * 0.482, t))
    return merge(parts)
