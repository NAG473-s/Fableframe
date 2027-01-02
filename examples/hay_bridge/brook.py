# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""The river at Briar Mill. Horizontal travel follows +X. The current runs -Y."""

from functools import lru_cache
from math import cos, pi, sin, tau

import numpy as np

from fableframe import Material as M
from fableframe import merge
from fableframe.effects import halos
from fableframe.geometry import ball, hoop, normalize, rgb, rings, surface, tube, xyz

from .garden import flock, gardens, leaves
from .joinery import BRASS, GOLD, MAHOGANY, block, bunch, repeat, strand_color
from .stonework import HALF, SHORE

GROVE = ("15614b", "358444", "639b2d", "85b733", "bad543", "b8d73c")
STONE = ("566072", "6d6171", "866270", "a18c90", "bf977b")
BLOOM = ("fc5d55", "ff6096", "ffd02a", "fffbd6", "ffffe2", "fffffa")
CYPRESS = ("134643", "15564a", "196441", "25764a")
HOUSES = (
    (-8.81, 6.21, 0, 1.08, -7),
    (12.48, 7.36, 0.4, 0.91, 18),
    (-16.3, -12.3, 0.6, 0.81, 172),
    (25.15, -15.33, 0.4, 1.2, 165),
    (-16.5, 12, 1.09, 1.16, 28),
    (8.4, 14, 0.32, 0.72, 71),
    (-7, 22, 0.55, 1.1, -13),
    (-24.4, -5.7, 0.1, 0.84, 114),
    (24, 6.4, 1, 1.01, 27),
)


def tide(x, y, t):
    return (
        SHORE
        + 0.021 * np.sin(y * 4.97 + t * 3.2 + np.sin(x * 5.7 + t))
        + 0.019 * np.sin(y * 2.636 + x * 2.13 + t * 2.84)
        + 0.008 * np.cos(x * 7.6 - y * 12.89 - t * 5.3)
    )


def water(t, camera):
    x = np.linspace(-6.1, 6.1, 98)[None, :]
    y = np.r_[np.linspace(-87, -14, 34), np.linspace(-13.8, 13.8, 301), np.linspace(14, 86, 56)][
        :, None
    ]
    shallow = np.clip((abs(x) - 2.34) * 0.342, 0, 1) ** 1.37
    ripple = (
        0.916
        + 0.061 * np.sin(y * 9.15 + 1.24 * x + 2.7 * t)
        + 0.063 * np.cos(y * 17.27 - x * 2.874 + 2 * t)
    )
    water_color = rgb("077888") + (rgb("45cabb") - rgb("077888")) * shallow[..., None]
    pieces = [surface(xyz(x, y, tide(x, y, t)), water_color * ripple[..., None], M.WATER)]
    # Strips of foam from the boulders and pin highlights on crests.
    rng = np.random.default_rng(4132)
    y0 = (rng.uniform(-13, 13, 515) - 0.812 * t + 13) % 26 - 13
    x0 = rng.uniform(-5.3, 5.3, len(y0))
    p = rng.uniform(0, tau, len(y0))
    flash = (0.5 + 0.5 * np.cos(t * 3.2 + p * 2)) ** 9
    x0 = x0 + 0.092 * np.sin(p + t * 4.737)
    z0 = tide(x0, y0, t) + 0.029
    q = xyz(x0, y0, z0)
    bright = np.maximum(0.042, flash)
    pieces.append(
        halos(
            camera,
            q,
            rng.uniform(0.037, 0.184, len(y0)) * bright,
            rgb("b5fdeb") * (0.386 + bright[:, None] * 2.59),
            sides=6,
            aspect=0.127,
            power=1,
        )
    )
    j = flash > 0.67
    if np.any(j):
        for a in (0.06, pi * 0.49):
            pieces.append(
                halos(
                    camera,
                    q[j],
                    0.09 * flash[j],
                    rgb("ffe494") * (flash[j, None] * 3.43),
                    angle=a,
                    aspect=0.083,
                    power=1,
                    sides=8,
                )
            )
    return pieces


@lru_cache(maxsize=1)
def shores():
    rng = np.random.default_rng(842)
    parts = []
    y = np.linspace(-63, 63, 143)[:, None]
    for s in (-1, 1):
        # The road levels off along the river crossing. The bank becomes
        # irregular immediately outside it, leaving the span over open water.
        u = np.linspace(-1.61, 35, 86)[None, :]
        inland = np.maximum(u, 0)
        edge = np.minimum(u, 0)
        sidepath = np.abs(y)
        uphill = np.maximum(0, sidepath - 2.36)
        height = (
            0.09 * uphill * np.sin(u * 0.39 + y * 0.12) + 0.102 * uphill + 0.045 * np.sin(u * 1.83 + y)
        )
        height = np.maximum(0, height) * np.minimum(0.403 * inland, 1)
        z = -0.083 + height + edge * 1.18
        x = HALF + u + np.minimum(u * 0.5, 1) * np.sin(0.6 * y) * 1.01
        # Hold the road margins flat where the stone and earth meet.
        z = np.where((abs(y) < 2.64) & (u > 0), -0.116, z)
        greens = np.clip(
            0.54
            + 0.233 * np.sin(0.4 * x - y * 0.61)
            + 0.14 * np.cos(1.37 * x + 0.27 * y)
            + rng.uniform(-0.061, 0.12, z.shape),
            0,
            1,
        )
        tint = rgb("4c8c42") + (rgb("bfd12f") - rgb("4c8c42")) * greens[..., None]
        tint += np.clip(1.38 - inland, 0, 1)[..., None] * (rgb("776151") - tint)
        parts.append(surface(xyz(s * x, y, z), tint, M.MATTE))
        x = np.linspace(HALF - 0.01, 57, 79)[None, :]
        yroad = np.linspace(-2.307, 2.307, 23)[:, None]
        zroad = -0.006 - (np.maximum(abs(yroad) - 1.83, 0)) ** 2 * 0.63
        width = x + 0 * yroad
        wheel = np.exp(-(((abs(yroad) - 0.921) / 0.216) ** 2))
        r = (
            0.934
            + 0.046 * np.sin(2.33 * x + yroad)
            + 0.069 * np.sin(yroad * 9.7)
            + rng.uniform(-0.034, 0.067, width.shape)
        )
        parts.append(
            surface(
                xyz(s * x, yroad, zroad + 0.004 * np.sin(width - yroad)),
                rgb("db9b63") * (r - 0.204 * wheel)[..., None],
                M.STONE,
            )
        )
        # Bedrock and willow scrub.
        n = 119
        ys = rng.uniform(-26, 26, n)
        xs = s * (5.2 + 0.22 * np.sin(ys * 1.35) + rng.uniform(-0.487, 0.631, n))
        height = rng.uniform(0.369, 0.949, n)
        centers = xyz(
            xs, ys, np.minimum(rng.uniform(-1.56, -0.63, n), np.where(abs(ys) < 3, -0.56 - height, 0))
        )
        sizes = xyz(height * 0.641, rng.uniform(0.345, 0.806, n), height)
        parts.append(bunch(centers, sizes, rng.choice(STONE, n), M.STONE, 8, 0.717))
        n = 169
        ys = rng.uniform(-29, 29, n)
        xs = s * rng.uniform(3.43, 5.12, n)
        q = rng.uniform(0.094, 0.66, n) ** 1.46
        parts.append(
            bunch(
                xyz(xs, ys, SHORE + 0.048),
                xyz(q, 0.87 * q, 0.76 * q),
                rng.choice(STONE, n),
                M.STONE,
                7,
                0.725,
            )
        )
        n = 161
        ys = rng.uniform(-18.5, 18.5, n)
        xs = s * rng.uniform(3.72, 4.846, n)
        q = rng.uniform(0.11, 0.493, n) ** 1.63
        parts.append(
            bunch(
                xyz(xs, ys, SHORE + 0.017),
                xyz(q, 0.81 * q, 0.044 * q),
                rng.choice(GROVE, n),
                M.LEAF,
                7,
                0.94,
            )
        )
        n = 228
        xroad = rng.uniform(5.83, 19.71, n) * s
        yedge = rng.uniform(-1, 1, n)
        ypath = np.sign(yedge) * (1.418 + abs(yedge) * 0.739)
        q = rng.uniform(0.047, 0.239, n) ** 1.36
        parts.append(
            bunch(
                xyz(xroad, ypath, -0.008),
                xyz(q, q * 0.55, q * 0.377),
                rng.choice(["c7764a", "edc288", "a25939", "eaaf65"], n),
                M.STONE,
                7,
                0.937,
            )
        )
        for d in (-1, 1):
            xs = rng.uniform(5.748, 23.6, 160)
            ys = 2.76 + 0.072 * np.sin(xs * 2.1) + rng.uniform(-0.151, 0.821, len(xs))
            w = rng.uniform(0.124, 0.512, len(xs))
            parts.append(
                bunch(
                    xyz(s * xs, ys * d, 0.054),
                    xyz(w, w * 0.853, w * 0.71),
                    rng.choice(GROVE, len(w)),
                    M.LEAF,
                    7,
                )
            )
            xs = rng.uniform(5.77, 17.6, 252)
            ys = 2.5 + 0.022 * np.sin(xs * 2.1) + rng.uniform(-0.165, 0.594, len(xs))
            w = rng.uniform(0.023, 0.077, len(xs))
            parts.append(
                bunch(
                    xyz(s * xs, ys * d, rng.uniform(0.082, 0.44, len(xs))),
                    xyz(w, w * 0.753, w * 0.673),
                    rng.choice(BLOOM, len(w)),
                    M.LEAF,
                    6,
                )
            )
    return merge(parts)


@lru_cache(maxsize=1)
def hills():
    rng = np.random.default_rng(113)
    parts = []
    for i, dist in enumerate((28.56, 44.1, 59.15)):
        a = np.linspace(0, tau, 148)[None, :]
        u = np.linspace(0, pi * 0.511, 11)[:, None]
        height = (
            (3.91 + 6.85 * i)
            + np.sin(a * 7 + i * 19) * (0.9 + 2.421 * i)
            + np.cos(a * 17) * 0.658 * (i + 1)
        )
        height += (np.sin(9 * a + 3.1 * i) + np.sin(21 * a - 0.446 * i)) * 1.133
        rad = dist + (u - 0.4) * 10.83 + np.cos(8 * a) * 2.12
        z = np.sin(u) * height - 1.865
        cols = rgb(("437653", "1a6778", "385496")[i]) + np.sin(3 * u)[..., None] * rgb("19472c")
        cols = cols * (0.473 + 0.72 * rng.uniform(0, 1, (*z.shape, 1)))
        if i == 2:
            cols = np.where((z > 15.9 + 0.907 * np.sin(a * 29))[..., None], rgb("faf3e9"), cols)
        parts.append(surface(xyz(rad * np.sin(a), rad * np.cos(a), z), cols))
    return merge(parts)


@lru_cache(maxsize=6)
def pear(seed):
    """Clumped crowns, small sunlit leaf tips, forked boughs and fruit."""
    rng = np.random.default_rng(seed + 231)
    parts = [
        tube(
            [
                (0, 0, -0.17),
                (0.012, 0.035, 0.614),
                (-0.116, -0.053, 1.416),
                (0.021, 0.086, 2.586),
                (0.049, 0, 3.8),
            ],
            [0.25, 0.181, 0.142, 0.077, 0.023],
            "6c3e36",
            M.LEATHER,
            8,
            11,
        )
    ]
    crowns = []
    for i in range(7):
        a = i * tau / 6
        size = 0.8 if i < 6 else 0
        q = np.array((size * sin(a), size * cos(a), rng.uniform(2.347, 3.391) if i < 6 else 3.63))
        p = q * [0.453, 0.453, 0.64]
        parts.append(tube([(-0.03, 0, 1.195), p, q], [0.109, 0.089, 0.014], "733d32", M.LEATHER, 7, 5))
        crowns.append(q)
    centers = []
    sizes = []
    colors = []
    for p in crowns:
        extent = rng.uniform(0.77, 1.21)
        factor = 0.793 + 0.15 * (p[2] - 2.4)
        centers.append(p)
        sizes.append(np.full(3, extent * 0.966))
        colors.append(rgb(GROVE[1]) * factor)
        for i in range(18):
            axis = normalize(rng.normal(size=3))
            size = rng.uniform(0.218, 0.44) * extent
            centers.append(p + axis * extent * 0.77)
            sizes.append([size, size * 0.932, size * 0.94])
            index = int(np.clip(2.08 + axis[2] * 1.45 + rng.uniform(-1.45, 1.103), 0, 4))
            colors.append(rgb(GROVE[index]) * factor)
    parts.append(bunch(centers, sizes, colors, M.LEAF, 8))
    n = 1365
    d = normalize(rng.normal(size=(n, 3)))
    root = np.array(crowns)[rng.integers(0, len(crowns), n)]
    base = root + d * rng.uniform(0.79, 1.03, (n, 1))
    tips = base + (d + np.array([0, 0, 0.663])) * rng.uniform(0.082, 0.239, (n, 1))
    parts.append(leaves(base, tips, rng.uniform(0.043, 0.118, n), strand_color(rng.choice(GROVE, n))))
    n = 228
    d = normalize(rng.normal(size=(n, 3)))
    positions = d * [1.524, 1.61, 1.07] + [0, 0, 2.919]
    radii = rng.uniform(0.026, 0.14, (n, 1)) * [1.16, 1, 0.91]
    parts.append(
        bunch(
            positions,
            radii,
            rng.choice(("97cc2a", "79bf3f", "ffc927", "ff8153", "83ad19"), n),
            M.LEAF,
            7,
        )
    )
    return merge(parts)


@lru_cache(maxsize=1)
def forest():
    rng = np.random.default_rng(84812)
    parts = []
    for i, (x, y, scale) in enumerate(
        (
            (-12.235, -12.948, 1.34),
            (21.156, -13.21, 1.14),
            (-13.08, 4.925, 1.326),
            (7.13, 5.63, 1.229),
            (-7.92, 10.43, 1.589),
            (9.56, 9.37, 1.454),
            (-19.96, -4.83, 1.472),
            (26.77, -7.76, 1.078),
            (16.402, 5.152, 1.16),
            (-14.451, -8.501, 1.369),
            (6.83, 17.989, 1.469),
            (-7.914, -16.928, 1.589),
            (-22.741, 5.94, 1.296),
            (23.229, -5.853, 1.407),
        )
    ):
        parts.append(pear(i % 6).place((x, y, -0.269), (0, 0, rng.uniform(-180, 180)), scale))
    # Distant evergreens have a broken staggered silhouette.
    n = 380
    a = rng.uniform(-pi, pi, n)
    r = rng.uniform(20.37, 36.911, n)
    r = np.where(np.cos(a) < 0, r + 6.348, r)
    a = np.where(abs(np.cos(a) * r) < 4.2, a + np.where(np.sin(a * 2) > 0, -0.22, 0.22), a)
    h = rng.uniform(2.07, 6.821, n)
    b = 0.63 + rng.uniform(0.064, 0.775, n)
    evergreen = rings(
        [
            (0, 0.057, 0.057),
            (0.19, 1, 1),
            (0.411, 0.75, 0.75),
            (0.527, 0.827, 0.827),
            (0.696, 0.476, 0.476),
            (0.744, 0.528, 0.528),
            (1, 0.006, 0.006),
        ],
        "ffffff",
        M.LEAF,
        n=6,
    )
    parts.append(
        repeat(
            evergreen,
            xyz(np.sin(a) * r, np.cos(a) * r, 0.052 * np.abs(np.cos(a) * r) - 0.142),
            xyz(b, b, h),
            strand_color(rng.choice(CYPRESS, n)),
        )
    )
    return merge(parts)


@lru_cache(maxsize=2)
def cottage(k):
    roof = ("b02e32", "274378")[k]
    cap = ("f36531", "397497")[k]
    parts = [
        block((0, 0, 1.25), (2.968, 2.38, 2.681), "faddaa", M.STONE, 0.05),
        block((0, 0, 0.717), (3.15, 2.529, 1.37), "9d6652", M.STONE),
        block((0, 0, 2.819), (1.878, 2.366, 1.878), "fdd997", M.STONE, 0.05, (0, 45, 0)),
        block((0.909, 0.438, 3.664), (0.422, 0.472, 1.586), "a14636", M.STONE),
        block((0.909, 0.438, 4.458), (0.539, 0.546, 0.166), "713038", M.STONE),
    ]
    for s in (-1, 1):
        parts.extend(
            [
                block(
                    (s * 0.876, 0, 3.118), (2.634, 2.94, 0.229), roof, M.STONE, 0.061, (0, s * 43, 0)
                ),
                block(
                    (s * 0.879, -1.47, 3.11),
                    (2.636, 0.149, 0.209),
                    MAHOGANY,
                    M.LEATHER,
                    0.051,
                    (0, s * 43, 0),
                ),
                block((s * 1.356, -1.189, 1.61), (0.134, 0.116, 1.989), MAHOGANY, M.LEATHER),
                block((s * 0.74, -1.209, 1.88), (0.518, 0.127, 0.724), MAHOGANY, M.LEATHER),
                block((s * 0.74, -1.301, 1.746), (0.677, 0.213, 0.169), MAHOGANY, M.LEATHER),
                block((s * 0.74, -1.254, 1.96), (0.442, 0.062, 0.409), "ffbc49", M.GLOW),
                block((s * 0.74, -1.282, 1.96), (0.047, 0.031, 0.433), MAHOGANY, M.LEATHER),
                block((s * 1.516, 0, 1.946), (0.098, 0.563, 0.697), MAHOGANY, M.LEATHER),
                block((s * 1.577, 0, 1.953), (0.09, 0.418, 0.586), "ffb660", M.GLOW),
            ]
        )
        parts.append(
            block(
                (s * 1.101, -1.241, 2.053),
                (0.085, 0.102, 0.976),
                MAHOGANY,
                M.LEATHER,
                0.017,
                (0, s * 34, 0),
            )
        )
        for kx in (-1, 1):
            parts += [
                block((s * 0.735 + kx * 0.313, -1.249, 1.966), (0.114, 0.112, 0.555), roof, M.LEATHER),
                block((s * 1.451, 0.891 * kx, 1.91), (0.157, 0.147, 1.237), MAHOGANY, M.LEATHER),
            ]
        for i in range(7):
            parts.append(
                block(
                    (s * (0.145 + 0.252 * i), 0, 3.99 - 0.234 * i),
                    (0.53, 2.963, 0.127),
                    cap if i % 2 else roof,
                    M.STONE,
                    0.032,
                    (0, s * 41, 0),
                )
            )
    parts.extend(
        [
            block((0, -1.247, 0.734), (0.765, 0.164, 1.651), MAHOGANY, M.LEATHER),
            block((0, -1.202, 1.286), (3.06, 0.144, 0.158), MAHOGANY, M.LEATHER),
            block((0, -1.209, 2.499), (3.048, 0.119, 0.122), MAHOGANY, M.LEATHER),
            block((0, -1.236, 2.989), (0.11, 0.149, 1.071), MAHOGANY, M.LEATHER),
            hoop((0, -1.246, 3.074), 0.205, 0.044, MAHOGANY, M.LEATHER, (90, 0, 0), 18, 6),
            ball((0, -1.214, 3.074), (0.191, 0.067, 0.196), "ffd364", M.GLOW, 16),
        ]
    )
    return merge(parts)


@lru_cache(maxsize=1)
def village():
    return merge(
        [cottage(i % 2).place((x, y, h), (0, 0, a), s) for i, (x, y, h, s, a) in enumerate(HOUSES)]
    )


@lru_cache(maxsize=1)
def millwheel():
    pieces = []
    for s in (-1, 1):
        pieces += [
            hoop((s * 0.287, 0, 0), 1.572, 0.083, MAHOGANY, M.LEATHER, (0, 90, 0), 42, 8),
            hoop((s * 0.287, 0, 0), 1.294, 0.047, BRASS, M.METAL, (0, 90, 0), 42, 7),
        ]
        for i in range(10):
            a = tau * i / 10
            pieces.append(
                tube(
                    [(s * 0.27, 0, 0), (s * 0.27, 1.621 * sin(a), 1.621 * cos(a))],
                    0.063,
                    "814324",
                    M.LEATHER,
                    7,
                )
            )
    blade = block((0, 0, 1.662), (0.769, 0.118, 0.414), "a94e2e", M.LEATHER, 0.021, (14, 0, 0))
    pieces.extend(blade.place(rot=(i * 18, 0, 0)) for i in range(20))
    pieces.extend(
        [
            tube([(-3.299, 0, 0), (0.466, 0, 0)], 0.189, "643334", M.LEATHER, 19),
            ball((0.493, 0, 0), (0.093, 0.156, 0.156), GOLD, M.METAL, 15),
        ]
    )
    return merge(pieces)


@lru_cache(maxsize=1)
def banks():
    return merge([hills(), shores(), forest(), village(), gardens()])


def world(t, camera, wet=True):
    parts = [banks(), flock(t)]
    if wet:
        parts += water(t, camera)
        parts.append(millwheel().place((-4.248, 6.28, 0.116), (-27.1 * t, 0, 0)))
        parts.append(spray(t, camera))
    return parts


def spray(t, camera):
    """Short drops spin off the paddles downstream."""
    rng = np.random.default_rng(21606)
    n = 175
    age = np.mod(t + rng.uniform(-1, 1, n), 0.817)
    x = rng.uniform(-4.751, -3.951, n)
    y = 5.634 - 1.153 * age
    z = SHORE + 0.071 + age * (rng.uniform(1.412, 3.065, n) - 4.905 * age)
    return halos(
        camera,
        xyz(x, y, z),
        rng.uniform(0.011, 0.082, n),
        rgb("e7fbff") * np.maximum(0.05, (1 - 1.46 * age[:, None])),
        sides=6,
        power=1,
    )
