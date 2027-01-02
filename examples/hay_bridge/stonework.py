# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""The grey blockout and the AI's exuberant replacement in the same footprint."""

from functools import lru_cache
from math import cos, exp, pi, sin

import numpy as np

from fableframe import Material as M
from fableframe import merge
from fableframe.animation import ease
from fableframe.geometry import ball, gem, hoop, rgb, rings, surface, transform, tube, tubes, xyz

from .joinery import BRASS, GOLD, block, bunch, crest, panel, spin
from .wagons import CROWN_FACE, EAVE, GATE_FACE, OPENING

HALF = 5.57
SHORE = -1.636
WIDTH = 2.273
DECK = 8.29
APEX = 10.447
TOWER = 2.205
ROCK = ("b4715c", "c4826c", "d69276", "cd886c", "d99877", "d8916c")
FACED = ("ead0a5", "f2d5a4", "efc295", "dfae7b", "fed9a7")
TILES = ("284874", "315798", "275378", "34649e", "34648e", "376ba4")
WINE = "a61f41"
PINK = "e7334b"
LEAVES = ("4b8040", "288059", "408d4e", "619238", "96ae2a")
COUNT = 15


@lru_cache(maxsize=1)
def blockout():
    return block((0, 0, -0.243), (2 * HALF, 2 * WIDTH, 0.486), "93939e", M.MATTE, 0.036)


@lru_cache(maxsize=1)
def paved():
    parts = [block((0, 0, -0.279), (2 * HALF - 0.014, 2 * WIDTH - 0.124, 0.438), "a6604d", M.STONE)]
    rng = np.random.default_rng(1284)
    for i, y in enumerate(np.linspace(-1.921, 1.921, 9)):
        for j in range(13):
            x = (j - 6) * 0.897 + (i % 2 - 0.5) * 0.394
            if abs(x) > HALF - 0.451:
                continue
            parts.append(
                block(
                    (x, y, -0.054 - rng.uniform(0.0005, 0.006)),
                    (0.894, 0.475, 0.107),
                    rng.choice(["eab493", "e6b28a", "f2c393", "ecb483", "ecb68e"]).item(),
                    M.STONE,
                    0.016,
                )
            )
    for s in (-1, 1):
        for j in range(23):
            x = (j - 11) * 0.483
            parts += [
                block(
                    (x, s * (WIDTH - 0.108), -0.153), (0.475, 0.23, 0.425), FACED[j % 4], M.STONE, 0.023
                ),
                block(
                    (x, s * (WIDTH + 0.011), -0.425), (0.48, 0.211, 0.134), ROCK[j % 5], M.STONE, 0.016
                ),
            ]
        for j in (-1, 1):
            parts.append(
                block(
                    (j * (HALF - 0.41), s * 0.847, -0.06),
                    (0.82, 2.528, 0.086),
                    FACED[3],
                    M.STONE,
                    0.016,
                )
            )
            for z in (-0.72, -1.207, -1.681):
                parts.append(
                    block(
                        (s * 3.764, j * 1.155, z),
                        (1.136, 2.381, 0.499),
                        ROCK[(int(z * 8) + s + j) % 6],
                        M.STONE,
                        0.047,
                    )
                )
        for x in (-5.146, -3.22, -1.296, 1.296, 3.22, 5.146):
            parts += [
                block((x, s * (WIDTH - 0.121), 0.169), (0.248, 0.256, 0.396), FACED[2], M.STONE, 0.027),
                block((x, s * (WIDTH - 0.121), 0.379), (0.293, 0.304, 0.094), FACED[1], M.STONE, 0.02),
                ball((x, s * (WIDTH - 0.121), 0.463), (0.088, 0.088, 0.106), BRASS, M.METAL, 12),
            ]
        for j in (-1, 1):
            parts.append(
                tube(
                    [(1.285 * j, s * (WIDTH - 0.117), 0.258), (5.15 * j, s * (WIDTH - 0.117), 0.258)],
                    0.036,
                    BRASS,
                    M.METAL,
                    9,
                )
            )
    return merge(parts)


def voussoir(j, radius, depth, width, tint, mat=M.STONE, offset=0, spacing=0.0042):
    """Make one bevelled wedge in a semicircular barrel vault, including the soffit."""
    step = pi / COUNT
    a0 = j * step + spacing
    a1 = (j + 1) * step - spacing
    b = (a0 + a1) * 0.5
    piece = panel(
        (2 * depth, radius * step - 2 * spacing * radius, width), tint, mat, min(0.017, width * 0.128)
    )
    v = piece.vertices.copy()
    # Map the cross section into radial coordinates with a single rigid tangent frame.
    r = radius + 0.5 * width + v[:, 2]
    angle = b + v[:, 1] / radius
    v[:, 1] = r * np.sin(angle - pi * 0.5)
    v[:, 2] = EAVE + r * np.cos(angle - pi * 0.5)
    v[:, 0] += offset
    n, m = piece.vertices[:, 4], piece.vertices[:, 5]
    v[:, 4] = n * np.sin(angle) - m * np.cos(angle)
    v[:, 5] = n * np.cos(angle) + m * np.sin(angle)
    return type(piece)(v, piece.faces)


@lru_cache(maxsize=COUNT)
def archstone(j):
    crown = j == COUNT // 2
    parts = [
        voussoir(j, OPENING, -GATE_FACE, 0.518, FACED[(7 * j + 4) % 5]),
        voussoir(j, OPENING + 0.503, 0.513, 0.218, ROCK[(j + 3) % 6]),
    ]
    for s in (-1, 1):
        parts.extend(
            [
                voussoir(
                    j, OPENING + 0.026, 0.046, 0.069, "ffda91", M.STONE, s * (-GATE_FACE + 0.02), 0.0014
                ),
                voussoir(
                    j, OPENING + 0.394, 0.076, 0.139, FACED[1], M.STONE, s * (-GATE_FACE + 0.021), 0.002
                ),
                voussoir(
                    j, OPENING + 0.415, 0.024, 0.044, BRASS, M.METAL, s * (-GATE_FACE + 0.101), 0.0004
                ),
            ]
        )
        if crown:
            h = EAVE + OPENING + 0.331
            parts.extend(
                [
                    block((s * 0.715, 0, h), (0.195, 0.558, 0.623), FACED[0], M.STONE, 0.047),
                    block((s * 0.759, 0, h + 0.317), (0.214, 0.708, 0.111), FACED[4], M.STONE, 0.019),
                    hoop((s * 0.825, 0, h), 0.227, 0.038, BRASS, M.METAL, (0, 90, 0), 37, 10),
                    ball((s * 0.812, 0, h), (0.073, 0.22, 0.221), "174373", M.GEM, 24),
                    crest((-s * CROWN_FACE, 0, h), 0.186, 0.071, GOLD, M.METAL, 4, (0, 0, s * 90)),
                    crest(
                        (-s * (CROWN_FACE + 0.012), 0, h),
                        0.158,
                        0.048,
                        BRASS,
                        M.METAL,
                        4,
                        (45, 0, s * 90),
                    ),
                ]
            )
    return merge(parts)


@lru_cache(maxsize=16)
def drum(side, index):
    rng = np.random.default_rng(768 + side * 7 + index)
    z = (index + 0.5) * 0.428
    parts = []
    r = 0.541 if index < 5 else 0.503
    for i in range(8):
        a, b = i * 45 + index * 22.5, (i + 1) * 45 + index * 22.5
        p = [
            (-0.213, 0.004, 0.004),
            (-0.213, r - 0.03, r - 0.03),
            (-0.191, r, r),
            (0.185, r, r),
            (0.211, r - 0.032, r - 0.032),
            (0.211, 0.001, 0.001),
        ]
        parts.append(
            rings(
                p,
                rng.choice(ROCK if index not in (0, 3) else FACED).item(),
                M.STONE,
                4,
                (a + 0.43, b - 0.43),
            ).place((0, side * TOWER, z))
        )
    parts.append(
        rings(
            [(-0.218, r - 0.043, r - 0.043), (0.218, r - 0.043, r - 0.043)], "75484a", M.STONE, 24
        ).place((0, side * TOWER, z))
    )
    if index < 4:
        parts.append(
            block(
                (0, side * (OPENING + 0.213), z),
                (1.246, 0.427, 0.423),
                FACED[(index + side * 2) % 5],
                M.STONE,
                0.021,
            )
        )
        if index in (0, 3):
            parts.append(
                block(
                    (0, side * (OPENING + 0.248), z + 0.155),
                    (1.401, 0.531, 0.114),
                    FACED[4],
                    M.STONE,
                    0.02,
                )
            )
    if index in (0, 3, 7):
        parts.extend(
            [
                hoop((0, side * TOWER, z + 0.142), r, 0.068, FACED[1], M.STONE, n=32, sides=8),
                hoop((0, side * TOWER, z + 0.057), r, 0.028, BRASS, M.METAL, n=32, sides=6),
            ]
        )
    return merge(parts)


@lru_cache(maxsize=2)
def lancets(s):
    parts = []
    for i in range(5):
        h = 2.637
        local = [
            block((0, -0.482, h - 0.041), (0.197, 0.068, 0.578), "2a1c37", M.LEATHER, 0.028),
            ball((0, -0.484, h + 0.221), (0.105, 0.054, 0.143), "43263b", M.LEATHER, 15),
            block((0, -0.513, h - 0.036), (0.051, 0.014, 0.366), "ffb341", M.GLOW, 0.01),
            block((0, -0.519, h - 0.282), (0.292, 0.099, 0.098), FACED[0], M.STONE, 0.016),
            tube(
                [
                    (-0.117, -0.502, h - 0.218),
                    (-0.118, -0.502, h + 0.095),
                    (-0.096, -0.502, h + 0.261),
                    (0, -0.502, h + 0.351),
                    (0.096, -0.502, h + 0.261),
                    (0.118, -0.502, h + 0.095),
                    (0.117, -0.502, h - 0.218),
                ],
                0.035,
                FACED[1],
                M.STONE,
                8,
                17,
            ),
        ]
        parts.append(merge(local).place((0, s * TOWER, 0), (0, 0, 90 * i * 0.8 + 18)))
    return merge(parts)


@lru_cache(maxsize=2)
def turret(s):
    z = 3.424
    parts = [
        rings(
            [
                (z - 0.112, 0.428, 0.428),
                (z - 0.091, 0.602, 0.602),
                (z, 0.704, 0.704),
                (z + 0.023, 0.716, 0.716),
                (z + 0.086, 0.577, 0.577),
            ],
            FACED[1],
            M.STONE,
            36,
        )
    ]
    for j in range(10):
        h = z + j * 0.138
        r = 0.682 * ((10 - j) / 10) ** 1.25 + 0.041
        parts.extend(
            [
                rings(
                    [
                        (h - 0.02, r * 0.718, r * 0.718),
                        (h, r * 1.04, r * 1.04),
                        (h + 0.053, r * 1.046, r * 1.046),
                        (h + 0.175, r * 0.74, r * 0.74),
                    ],
                    TILES[(j + 2) % 6],
                    M.GEM,
                    32,
                ),
                hoop(
                    (0, 0, h + 0.036),
                    r * 1.019,
                    0.024,
                    BRASS if j in (0, 7) else TILES[(j + 1) % 6],
                    M.METAL,
                    n=32,
                    sides=6,
                ),
            ]
        )
    parts.extend(
        [
            tube([(0, 0, 4.573), (0, 0, 5.694)], [0.044, 0.021], BRASS, M.METAL, 10),
            ball((0, 0, 4.784), 0.099, BRASS, M.METAL, 19),
            gem((0, 0, 5.711), (0.067, 0.067, 0.107), GOLD, M.METAL),
        ]
    )
    return merge(parts).place((0, s * TOWER, 0))


def pennant(t, s):
    u = np.linspace(0, 1, 24)[None, :]
    v = np.linspace(-1, 1, 6)[:, None]
    x = -u * 0.824 + 0.046 * np.sin(9 * u + 3 * t) * u
    y = s * TOWER + 0.152 * u * np.sin(7 * u + 4 * t + s)
    z = 5.341 + 0.194 * v * (1 - u) + 0.073 * np.sin(5.2 * u + 4.35 * t + s) * u - 0.057 * u
    c = np.broadcast_to(rgb(PINK if s < 0 else WINE), (len(v), u.shape[1], 3)).copy()
    c[[0, -1]] = rgb(GOLD)
    c[:, 2] = rgb(GOLD)
    return surface(xyz(x, y, z), c, M.FABRIC)


@lru_cache(maxsize=2)
def ivy(s):
    rng = np.random.default_rng(41478 + s)
    buds, colors, sizes = [], [], []
    vines = []
    for d in (-1, 1):
        for j in range(6):
            a = s * (0.47 + 0.086 * j)
            h = rng.uniform(0.37, 0.739)
            y = (OPENING + 0.64) * sin(a)
            z = EAVE + (OPENING + 0.64) * cos(a)
            x = d * (0.55 + rng.uniform(-0.041, 0.051))
            paths = []
            for i in range(12):
                u = i / 11
                p = (x + d * 0.117 * sin(2.79 * u), y + 0.08 * sin(u * 6 + j), z - u * h)
                paths.append(p)
                for k in (-1, 1):
                    buds.append((p[0] + rng.uniform(-0.068, 0.068), p[1] + 0.057 * k, p[2] + 0.051))
                    sizes.append(np.array([0.043, 0.081, 0.067]) * rng.uniform(0.537, 1.29))
                    colors.append(LEAVES[rng.integers(5)])
                if rng.random() < 0.174:
                    buds.append((p[0] + d * 0.093, p[1], p[2]))
                    sizes.append((0.054, 0.063, 0.071))
                    colors.append("fc537d" if j % 2 else "ffbb39")
            vines.append(paths)
    return merge([tubes(vines, 0.016, LEAVES[0], M.LEAF, n=5), bunch(buds, sizes, colors, M.LEAF, 7)])


def blocks():
    """Order the build from piers through impost and arch to the last keystone."""
    for s in (-1, 1):
        for i in range(8):
            yield DECK + 0.056 * i + 0.068, drum(s, i), (0, s * TOWER, (i + 0.5) * 0.428)
        yield DECK + 0.532, lancets(s), (0, s * TOWER, 2.7)
        yield DECK + 0.912, turret(s), (0, s * TOWER, 3.686)
        yield DECK + 1.251, ivy(s), (0, s * 1.36, 3.087)
    for j in range(COUNT):
        f = abs(j - COUNT // 2)
        a = (j + 0.5) * pi / COUNT
        yield (
            (APEX - 0.39 if f == 0 else DECK + 0.661 + (7 - f) * 0.122),
            archstone(j),
            (0, -1.911 * cos(a), EAVE + 1.911 * sin(a)),
        )


@lru_cache(maxsize=1)
def arch():
    return merge(item[1] for item in blocks())


def bridge(t):
    if t < DECK:
        return [blockout()]
    blend = ease(t, DECK, DECK + 0.264)
    if blend < 1:
        parts = [
            blockout(),
            paved().place((0, 0, -0.653 * (1 - blend)), scale=(1, 1, max(0.02, blend))),
        ]
    else:
        parts = [paved()]
    if t > APEX + 0.324:
        parts.append(arch())
    else:
        for start, mesh, pivot in blocks():
            if t <= start:
                continue
            u = ease(t, start, start + 0.389)
            residual = max(0, t - start - 0.389)
            rebound = sin(residual * 28) * exp(-16 * residual)
            motion = spin(
                pivot,
                (6 * (1 - u), -22 * (1 - u), -17 * (1 - u)),
                (
                    (-0.86 if pivot[1] < 0 else 0.86) * (1 - u),
                    0.5 * pivot[1] * (1 - u),
                    (1 - u) * (0.823 if start >= DECK + 0.661 else -0.822) + 0.117 * rebound,
                ),
            )
            morph = transform(pivot, scale=max(0.017, u)) @ transform(-np.array(pivot))
            parts.append(mesh.moved(motion @ morph))
    for s in (-1, 1):
        if t >= DECK + 1.298:
            parts.append(pennant(t, s))
    return parts
