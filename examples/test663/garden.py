# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""A sunlit palace ruin above a wooded valley."""

from functools import lru_cache

import numpy as np

from fableframe.geometry import Material as M
from fableframe.geometry import ball, hoop, merge, rgb, rings, surface, tube, xyz

STONE = "63587d"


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
                "756785",
                M.STONE,
                n=8,
                power=0.46,
            )
        )
    return merge(parts).place((x, y, -0.02))


def pine(at, size, tint):
    parts = []
    for j in range(4):
        t = 1 - 0.17 * j
        p = rings(
            [(0, 0.1, 0.1), (0.025, t, t), (0.17, 0.95 * t, 0.95 * t), (1.78 * t, 0.005, 0.005)],
            tint,
            n=11,
        )
        parts.append(p.place((0, 0, 0.52 * j), rot=(0, j * 4, j * 38)))
    return merge(parts).place(at, scale=size)


def flag(at, length, color):
    x = np.linspace(-1, 1, 25)
    t = np.linspace(0, 1, 17)[:, None]
    points = xyz(
        0.56 * x, 0.072 * np.cos(6 * x + t * 2) + 0.18 * t * t, -length * t + 0.52 * t**6 * abs(x)
    )
    c = np.broadcast_to(rgb(color), points.shape).copy()
    c[:, -2] = c[:, 1] = c[-2, :] = rgb("ed9c51")
    c[(abs(x) + abs(t - 0.46) * 4.3 < 0.45) & (abs(x) + abs(t - 0.46) * 4.3 > 0.25)] = rgb("ffcb73")
    return merge(
        [surface(points, c, M.FABRIC), tube([(-0.73, 0, 0), (0.73, 0, 0)], 0.048, "f6a553", M.METAL)]
    ).place(at)


@lru_cache
def courtyard(seed=663):
    rng = np.random.default_rng(seed)
    parts = [ball((0, 0, -0.349), (10, 10, 0.311), "373258", M.STONE, n=40, power=0.24)]
    # Staggered rows of individual paving stones with recessed grout.
    for j in range(-5, 9):
        for i in range(-5, 6):
            pos = ((i + 0.5 * (j % 2)) * 1.36, j * 1.04, -0.104 + rng.uniform(-0.003, 0.003))
            parts.append(
                ball(
                    pos,
                    (0.675, 0.516, 0.105),
                    rng.choice(["665c85", "5c587d", "574b70"]),
                    M.STONE,
                    n=12,
                    power=0.20,
                )
            )
    for r in (2.51, 2.7, 4.27):
        parts.append(hoop((0, 0.4, -0.014), r, 0.022, "c78545", M.METAL, n=130, sides=6))
    for side in (-1, 1):
        for j in range(3):
            x = side * (3.34 + j * 0.94)
            y = 1.26 + 2.55 * j
            parts.extend(
                [
                    pillar(x, y, 7.2),
                    flag((x - 0.64 * side, y - 0.6, 5.8), 4.97, "ab1c52" if side == 1 else "273991"),
                ]
            )
            parts.append(ball((x, y, 7.14), (1.6, 1.79, 0.32), STONE, M.STONE, n=10, power=0.21))
        for j in range(4):
            x = side * (1.60 + j * 0.89)
            parts.append(ball((x, 5.1, 0.36), (0.48, 0.43, 0.45), STONE, M.STONE, n=10, power=0.33))
        parts.append(flag((side * 2.39, 4.48, 4.09), 3.38, "ab2844"))
        parts.append(pillar(side * 2.94, 4.81, 5.38))
        parts.append(
            tube([(side * 1.67, 4.56, 4.11), (side * 3.06, 4.56, 4.11)], 0.043, "ad6732", M.METAL)
        )
        for j in range(3):
            x, y = side * (1.99 + j * 0.69), 2.82 + j * 1.46
            h = 1.11 + j * 0.48
            parts.append(
                rings(
                    [
                        (0, 0.24, 0.24),
                        (0.2, 0.21, 0.21),
                        (0.31, 0.09, 0.09),
                        (h, 0.09, 0.09),
                        (h + 0.23, 0.27, 0.27),
                    ],
                    "ae6638",
                    M.METAL,
                    n=12,
                ).place((x, y, 0))
            )
            parts.append(ball((x, y, h + 0.38), (0.142, 0.141, 0.233), "ff9d20", M.GLOW, n=14))
            parts.append(ball((x, y - 0.101, h + 0.365), (0.08, 0.069, 0.156), "fff1a7", M.GLOW, n=12))
    for i in range(35):
        x, y = rng.uniform(-18, 18), rng.uniform(14, 32)
        h = rng.uniform(2, 7)
        parts.append(ball((x, y, -3), (7, 6, h + 2), "5066a8", n=9))
    for i in range(40):
        x, y = rng.uniform(-11, 11), rng.uniform(6, 14)
        parts.append(
            pine((x, y, -0.86), rng.uniform(0.65, 1.45), rng.choice(["184861", "14555d", "133c49"]))
        )
    for i in range(110):
        x, y = rng.uniform(-5, 5), rng.uniform(3.43, 6.85)
        if abs(x) < 1.76:
            x *= 1.18
        parts.append(
            ball(
                (x, y, rng.uniform(0, 1.18)),
                rng.uniform(0.24, 0.78),
                rng.choice(["31725a", "316a51", "428447", "176258", "2d5542"]),
                n=10,
            )
        )
    for i in range(380):
        x, y = rng.uniform(-5, 5), rng.uniform(2.42, 5.9)
        z = rng.uniform(0.06, 1.62)
        tint = rng.choice(["b2c944", "6fa342", "7bb733", "fbd947", "ec8d58"])
        parts.append(
            ball((x, y, z), (0.054, 0.092, 0.146), tint, n=6, rot=(0, rng.uniform(-72, 72), 0))
        )
    # Crown of leaves catches the backlight.
    for i in range(19):
        x, y = rng.uniform(-7, 7), rng.uniform(6, 11.3)
        z = rng.uniform(3.2, 6.6) if abs(x) > 2 else rng.uniform(1.7, 3.8)
        parts.append(
            tube(
                [(x + 0.4, y, 0), (x - 0.08, y + 0.02, z * 0.64), (x, y, z)],
                [0.26, 0.167, 0.041],
                "392542",
                n=8,
            )
        )
        for j in range(29):
            axis = rng.normal(size=3) * [0.79, 0.49, 0.5] + [x, y, z]
            parts.append(
                ball(
                    axis,
                    rng.uniform(0.29, 0.83),
                    rng.choice(["1c5744", "3d7128", "529129", "336645"]),
                    n=8,
                )
            )
        for j in range(54):
            axis = rng.uniform(-1, 1, 3) * [1.17, 0.73, 0.60] + [x, y - 0.45, z]
            parts.append(
                ball(
                    axis,
                    (0.069, 0.102, 0.127),
                    rng.choice(["5d9c38", "89a83a", "95be49", "fceb75"]),
                    n=5,
                    rot=(0, rng.uniform(-74, 74), 0),
                )
            )
    return merge(parts)
