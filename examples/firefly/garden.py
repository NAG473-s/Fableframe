# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Twilight in an orchard above the village. Distances are in metres."""

from functools import lru_cache
from math import cos, sin, tau

import numpy as np

from fableframe import Lamp, blackbody, merge
from fableframe.effects import halos
from fableframe.geometry import Material as M
from fableframe.geometry import (
    ball,
    hoop,
    normalize,
    rgb,
    rings,
    sphere_grid,
    surface,
    tube,
    tubes,
    xyz,
)

OAK = "482631"
BARK = "381b2b"
AQUA = "237b76"
WINDOW = (0.52, 0.143, 0.049)
LIGHTS = [(-0.98, 0.812, 1.04), (1.72, 1.68, 0.714), (-1.27, 3.8, 1.03), (1.74, 4.81, 1.14)]


def palette(rng, n, *colors):
    return np.array([rgb(c) for c in colors])[rng.integers(len(colors), size=n)]


@lru_cache(maxsize=32)
def cube(tint, mat):
    # A trimmed cube with independent UVs on each bevel.
    pieces = []
    for i in range(3):
        for s in (-1, 1):
            u, v = np.meshgrid([-0.5, -0.443, 0.443, 0.5], [-0.5, -0.443, 0.443, 0.5])
            p = np.roll(xyz(s * 0.5, s * u, v), i, axis=-1)
            inner = np.clip(p, -0.443, 0.443)
            n = normalize(p - inner)
            pieces.append(surface(inner + n * 0.057, tint, mat, normals=n))
    return merge(pieces)


def block(at, size, tint, mat=M.MATTE, rot=(0, 0, 0)):
    return cube(tint, mat).place(at, rot, size)


def path(rng):
    parts = [
        surface(
            [[(-14, -4, -0.085), (14, -4, -0.085)], [(-14, 14, -0.085), (14, 14, -0.085)]],
            "274e37",
            M.LEAF,
        )
    ]
    # Stagger the paving stones, with several lines of charcoal bricks along
    # either edge. A thin mortar bed fills cracks under the actor's boots.
    parts.append(block((0, 2.4, -0.047), (1.78, 10, 0.072), "534957", M.STONE))
    x, y = np.meshgrid(np.arange(-2, 3), np.arange(-6, 25))
    p = xyz(0.289 * x + 0.044 * np.cos(y * 3.14), 0.291 * y, -0.059).reshape(-1, 3)
    n = len(p)
    p[:, 2] -= rng.uniform(0, 0.002, n)
    size = rng.uniform((0.274, 0.278, 0.117), (0.287, 0.289, 0.118), (n, 3))
    parts.append(
        cube("eeeeee", M.STONE).instances(
            p,
            xyz(0, 0, rng.uniform(-1.5, 1.5, n)),
            size,
            colors=palette(rng, n, "86746b", "897578", "746573", "87736a", "736063", "7b6866"),
        )
    )
    for s in (-1, 1):
        p = xyz(
            0.847 * s + rng.uniform(-0.041, 0.041, 31),
            0.29 * np.arange(-6, 25),
            rng.uniform(-0.083, -0.044, 31),
        )
        parts.append(
            ball((0, 0, 0), (1, 1, 1), "ffffff", M.STONE, n=10, power=0.47).instances(
                p,
                rng.uniform(-12, 12, p.shape),
                rng.uniform((0.106, 0.151, 0.093), (0.164, 0.184, 0.146), p.shape),
                colors=palette(rng, len(p), "455067", "55516a", "57536a", "605d69"),
            )
        )
    # A scattering of fallen petals.
    n = 195
    x = rng.choice((-1, 1), n) * rng.uniform(0.32, 0.68, n)
    p = xyz(x, rng.uniform(-1.5, 4.1, n), 0.002)
    parts.append(
        ball((0, 0, 0), (0.012, 0.025, 0.002), "ffc391", M.LEAF, n=6).instances(
            p,
            xyz(0, 0, rng.uniform(0, 180, n)),
            rng.uniform(0.5, 1.3, (n, 1)),
            colors=palette(rng, n, "ed8650", "f7be66", "a6443d", "f6c784", "f9d5a5"),
        )
    )
    return merge(parts)


def cottage():
    parts = [
        block((0, 0.54, 1.08), (3.24, 2.56, 2.31), "cc9574", M.STONE),
        block((0, 0.54, 0.12), (3.36, 2.66, 0.47), "584353", M.STONE),
        block((0, -0.806, 1.29), (3.33, 0.142, 0.135), OAK),
        block((0, -0.81, 2.149), (3.53, 0.168, 0.184), OAK),
        block((0.956, 0.946, 2.96), (0.342, 0.535, 1.787), "893e36", M.STONE, (3, 5, 0)),
        block((1.023, 0.94, 3.79), (0.446, 0.612, 0.16), OAK),
    ]
    for x in (-1.47, -0.51, 0.51, 1.47):
        parts.append(block((x, -0.806, 1.18), (0.147, 0.164, 2.12), OAK))
    for x in (-1.01, 0, 1.01):
        for z in (0.817, 1.734):
            parts.extend(
                [
                    block((x, -0.875, z), (0.672, 0.091, 0.77), OAK),
                    block((x, -0.926, z), (0.553, 0.069, 0.655), WINDOW, M.GLOW),
                    block((x, -0.983, z), (0.053, 0.081, 0.701), OAK),
                    block((x, -0.983, z + 0.046), (0.553, 0.065, 0.044), OAK),
                    block((x, -1.0, z - 0.379), (0.803, 0.293, 0.074), "763837"),
                ]
            )
    gable = surface(
        [
            [(-1.64, -0.786, 2.16), (1.64, -0.786, 2.16)],
            [(-0.008, -0.786, 3.79), (0.008, -0.786, 3.79)],
        ],
        "9b633e",
        M.STONE,
    )
    parts.extend(
        [
            gable,
            ball((0, -0.801, 2.79), (0.327, 0.045, 0.327), WINDOW, M.GLOW, n=20),
            hoop((0, -0.862, 2.79), 0.326, 0.056, OAK, rot=(90, 0, 0), n=28),
            block((0, -0.891, 2.79), (0.045, 0.054, 0.649), OAK),
            block((0, -0.891, 2.79), (0.649, 0.055, 0.049), OAK),
        ]
    )
    for side in (-1, 1):
        u = np.linspace(0, 1, 22)[None]
        v = np.linspace(-1.12, 2.16, 7)[:, None]
        roof = xyz(side * u * 2.08, v, 3.897 - 2.67 * u + 1.12 * u**2 + 0.023 * (v - 0.5) ** 2)
        parts.append(surface(roof, "172845", M.STONE))
        parts.append(tube(roof[0], 0.115, OAK, n=9))
        # Scalloped shingles sit along the sagging roof lines.
        u, v = np.meshgrid(np.arange(1, 11) / 10, np.arange(-4, 9) * 0.254)
        p = xyz(side * u * 2.08, v, 3.926 - 2.67 * u + 1.12 * u**2 + 0.025 * (v - 0.5) ** 2).reshape(
            -1, 3
        )
        rot = xyz(0, side * np.rad2deg(np.arctan((2.67 - 2.24 * u) / 2.08)), 0).reshape(-1, 3)
        parts.append(
            ball((0, 0, 0), (0.207, 0.146, 0.039), "235775", M.STONE, n=7, power=0.68).instances(
                p,
                rot,
                colors=np.array([rgb("1b4051"), rgb("205069"), rgb("28455a")])[np.arange(len(p)) % 3],
            )
        )
    return merge(parts)


def fences():
    parts = []
    for s in (-1, 1):
        for i in range(9):
            y = 1.38 * i - 1.6
            x = s * (1.71 + 0.133 * sin(i))
            parts.append(block((x, y, 0.388), (0.13, 0.129, 0.962), OAK, rot=(0, 3 * sin(i), 7)))
            parts.append(
                ball((x, y, 0.904), (0.121, 0.12, 0.105), "985d37", M.LEATHER, n=9, power=0.69)
            )
        y = np.linspace(-2, 9, 37)
        for h in (0.291, 0.678):
            parts.append(
                tube(
                    xyz(s * (1.72 + 0.122 * np.sin((y + 1.5) / 1.38)), y, h + 0.03 * np.cos(y * 1.98)),
                    0.065,
                    "73352b",
                    M.LEATHER,
                    n=8,
                )
            )
    return merge(parts)


def lanterns():
    parts = []
    centers = []
    glass = rings(
        [(-0.145, 0.01, 0.01), (-0.114, 0.10, 0.10), (0.081, 0.109, 0.109), (0.129, 0.058, 0.058)],
        (0.854, 0.291, 0.05),
        M.GLOW,
        n=8,
    )
    shade = rings(
        [(0.09, 0.166, 0.166), (0.14, 0.099, 0.099), (0.213, 0.043, 0.043), (0.225, 0.005, 0.005)],
        "216260",
        M.METAL,
        n=8,
    )
    for x, y, z in LIGHTS:
        parts.append(tube([(x, y, -0.09), (x, y, z - 0.126)], 0.044, OAK, n=9))
        parts.append(ball((x, y, z - 0.184), (0.098, 0.098, 0.049), "bc7735", M.METAL, n=13))
        parts.extend([glass.place((x, y, z)), shade.place((x, y, z))])
        for h in (-0.11, 0.107):
            parts.append(hoop((x, y, z + h), 0.108, 0.019, "72371f", M.METAL, n=8, sides=7))
        for i in range(4):
            phi = 0.25 * i * tau + 0.4
            parts.append(
                tube(
                    [(x + 0.107 * sin(phi), y + 0.107 * cos(phi), z + t) for t in (-0.112, 0.116)],
                    0.008,
                    OAK,
                    n=5,
                )
            )
        centers.append((x, y, z))
    for z0, y0, tilt in [(2.64, 4.3, 0.174), (2.81, 6.1, -0.216)]:

        def line(x, z0=z0, y0=y0, tilt=tilt):
            return xyz(x, y0 + 0.247 * x, z0 + 0.062 * x * x + tilt * x + 0.156 * np.sin(x * 1.9))

        parts.append(tube(line(np.linspace(-4.3, 4.3, 47)), 0.0092, OAK, n=5))
        p = line(np.linspace(-4.08, 4.08, 23))
        p[:, 2] -= 0.061
        parts.append(
            ball((0, 0, 0), (0.033, 0.033, 0.051), (1.21, 0.47, 0.12), M.GLOW, n=9).instances(p)
        )
        centers.extend(p)
    return merge(parts), np.array(centers)


def bough(n):
    # Break up the silhouette without introducing hard edges in the normals.
    x, y, z = sphere_grid(n).transpose(2, 0, 1)
    r = 1 + 0.046 * np.sin(5 * x + 6 * y + 4 * z) + 0.043 * np.cos(7 * x - 3 * y + 6 * z)
    return surface(
        xyz(x * r, y * r, z * r),
        "ffffff",
        M.LEAF,
        normals=normalize(xyz(x + 0.08 * y, y - 0.04 * x, z)),
    )


def trees(rng):
    # Arching boughs and uneven outer crowns leave an opening in the canopy.
    twigs, thickness, crowns = [], [], []
    pieces = []
    for x, y, r in [
        (-2.37, 1.35, 0.39),
        (2.62, 1.94, 0.326),
        (-1.92, 4.13, 0.37),
        (3.24, 4.44, 0.376),
        (-4.52, 5.43, 0.44),
        (2.81, 8.33, 0.44),
        (-4.3, 9.42, 0.62),
        (6.1, 7.83, 0.63),
        (5.46, 2.38, 0.46),
    ]:
        lean = -0.152 * np.sign(x) + rng.uniform(-0.135, 0.121)
        z = np.array([-0.14, 0.13, 0.79, 1.63, 2.04, 2.62, 3.55, 4.23])
        trunk = xyz(x + lean * z + 0.077 * np.sin(z * 1.52), y + 0.115 * np.sin(z * 2.35), z)
        pieces.append(
            tube(
                trunk,
                r * np.array([1.51, 1.113, 0.899, 0.812, 0.674, 0.563, 0.41, 0.19]),
                BARK,
                M.LEATHER,
                n=13,
                steps=23,
            )
        )
        for k in range(10):
            a = tau * k * 0.382
            span = rng.uniform(0.72, 2.17)
            p = trunk[4 + k % 3]
            q = p + np.array([span * sin(a), span * cos(a), rng.uniform(1, 2.07)])
            twigs.append(
                [
                    p,
                    0.6 * p + 0.4 * q + [0.11, -0.016, 0.345],
                    0.3 * p + 0.7 * q + [-0.124, 0.059, 0.116],
                    q,
                ]
            )
            thickness.append(r * np.array([0.462, 0.327, 0.16, 0.04]))
            crowns.append(q)
    pieces.append(tubes(twigs, thickness, BARK, M.LEATHER, n=7, steps=9))
    crowns = np.asarray(crowns)
    pieces.append(
        bough(13).instances(
            crowns,
            rng.uniform(-15, 15, crowns.shape),
            rng.uniform((0.54, 0.59, 0.427), (1.18, 1.22, 0.92), crowns.shape),
            colors=palette(rng, len(crowns), "103936", "154e4b", "20594a", "18354f", "154e49"),
        )
    )
    # Clusters have a dark core with differently lit sprigs around the rim.
    q = np.repeat(crowns, 10, axis=0)
    q += rng.uniform((-1.02, -1.016, -0.728), (1.03, 1.016, 0.51), q.shape)
    pieces.append(
        bough(9).instances(
            q,
            rng.uniform(-32, 32, q.shape),
            rng.uniform((0.226, 0.218, 0.206), (0.547, 0.591, 0.478), q.shape),
            colors=palette(rng, len(q), "295739", "31704a", "155153", "27575a", "628330", "487638"),
        )
    )
    # A fringe of small, individually tilted leaves catches the last sunlight.
    # Limit the dense sprigs to clusters close to the camera.
    p = q[(q[:, 1] < 5) & (np.abs(q[:, 0]) < 2.66)]
    p = np.repeat(p, 29, axis=0)
    directions = normalize(rng.normal(size=p.shape))
    p += directions * [0.435, 0.455, 0.39]
    p[:, 2] -= 0.112
    pieces.append(
        leaf().instances(
            p,
            rng.uniform((-164, -66, -180), (46, 66, 180), p.shape),
            rng.uniform(0.097, 0.321, (len(p), 1)),
            colors=palette(rng, len(p), "3b7351", "6ca043", "73924d", "295944", "84a834"),
        )
    )
    return merge(pieces)


def leaf():
    u = np.array([0, 0.27, 0.69, 0.97, 1])[:, None]
    v = np.linspace(-1, 1, 3)
    p = xyz(
        v * np.sin(u**0.87 * 3.14) * 0.202,
        u**1.36 * 0.521 - 0.09 * abs(v) * np.sin(u * 3.14),
        u - 0.186 * u**5,
    )
    return surface(p, "ffffff", M.LEAF)


def foliage(rng):
    parts = []
    size = 1220
    radii = rng.uniform(0.145, 0.416, size)
    x = rng.choice((-1, 1), size) * (rng.uniform(0.93, 4.6, size) + 0.57 * radii)
    y = rng.uniform(-2.31, 9.9, size)
    q = xyz(x, y, radii * 0.58)
    parts.append(
        ball((0, 0, 0), 1, AQUA, M.LEAF, n=7).instances(
            q,
            scale=radii[:, None] * [1.0, 1, 0.86],
            colors=palette(rng, size, "12645b", "164442", "2c6340", "417942", "235341", "184850"),
        )
    )
    size = 5103
    x = rng.choice((-1, 1), size) * rng.uniform(0.747, 1.64, size)
    y = rng.uniform(-1.34, 6.115, size)
    q = xyz(x, y, -0.04)
    z = rng.uniform(0.134, 0.698, size) * (np.abs(x) - 0.476)
    angles = rng.uniform((-14, -51, -180), (33, 51, 180), q.shape)
    parts.append(
        leaf().instances(
            q,
            angles,
            z[:, None],
            colors=palette(rng, size, "83b442", "3c8041", "267b5b", "277050", "36775b", "68a643"),
        )
    )
    # Bluebells and amber flowers frame the path without crossing the action.
    n = 188
    x = rng.choice((-1, 1), n) * rng.uniform(0.87, 1.742, n)
    foot = xyz(x, rng.uniform(-1.41, 4.71, n), -0.042)
    top = foot + rng.uniform((-0.132, -0.105, 0.223), (0.147, 0.098, 0.78), foot.shape)
    parts.append(
        tubes(
            np.stack((foot, 0.57 * foot + 0.43 * top + [0.037, -0.067, 0], top), axis=1),
            [0.007, 0.005, 0.004],
            "296f50",
            M.LEAF,
            n=4,
        )
    )
    petal = ball((0, 0.027, 0.014), (0.021, 0.036, 0.009), "fff3bc", M.LEAF, n=6, rot=(27, 0, 0))
    petals = petal.instances(np.zeros((5, 3)), xyz(0, 0, np.arange(5) * 72))
    parts.append(
        petals.instances(
            top,
            rng.uniform((16, -42, -58), (72, 54, 94), top.shape),
            rng.uniform(0.52, 1.61, (n, 1)),
            colors=palette(rng, n, "f79861", "fcdd88", "868aff", "fff9e2", "d44f73", "974ead"),
        )
    )
    parts.append(ball((0, 0, 0.006), (0.018, 0.018, 0.02), "ffc452", M.LEAF, n=7).instances(top))
    return merge(parts)


def hillside():
    """Continue the path to the left and frame the last view between two hedges."""
    rng = np.random.default_rng(864)
    u = np.linspace(0, 1, 23)
    center = xyz(-1.83 * u**2, 7.08 + 2.26 * np.sin(u * 1.37), -0.035 - 0.029 * u)
    turn = np.arctan2(-np.gradient(center[:, 0]), np.gradient(center[:, 1]))
    normal = xyz(np.cos(turn), np.sin(turn), 0)
    strip = np.linspace(-0.74, 0.74, 6)[None, :, None]
    road = center[:, None, :] + normal[:, None, :] * strip
    parts = [surface(road, "66505a", M.STONE)]
    steps = center[1::2]
    off = normal[1::2]
    pavers = steps[:, None, :] + off[:, None, :] * np.linspace(-0.501, 0.501, 4)[None, :, None]
    positions = pavers.reshape(-1, 3)
    parts.append(
        cube("eeeeee", M.STONE).instances(
            positions,
            xyz(0, 0, np.rad2deg(turn[1::2]).repeat(4)),
            (0.328, 0.297, 0.054),
            colors=palette(rng, len(positions), "635863", "6f5c5b", "855f61", "796261"),
        )
    )
    n = 218
    p = xyz(rng.uniform(-1.9, 6.1, n), rng.uniform(8.81, 14, n), rng.uniform(0.047, 0.666, n))
    p[:, 2] += 0.221 * (p[:, 1] - 9)
    p = p[(p[:, 0] > 0.081) | (p[:, 1] > 11.5)]
    # Clustered evergreen silhouettes against the cool sky.
    parts.append(
        bough(9).instances(
            p,
            rng.uniform(-17, 17, p.shape),
            rng.uniform((0.349, 0.371, 0.58), (1.389, 1.187, 1.816), p.shape),
            colors=palette(rng, len(p), "103545", "124042", "163748", "254a4c", "223b57"),
        )
    )
    fringe = np.repeat(p, 3, axis=0) + rng.uniform(
        (-0.613, -1.099, -0.278), (0.68, 0.021, 0.633), (3 * len(p), 3)
    )
    parts.append(
        bough(7).instances(
            fringe,
            rng.uniform(-47, 47, fringe.shape),
            rng.uniform(0.147, 0.683, (len(fringe), 1)),
            colors=palette(rng, len(fringe), "154942", "235640", "295345", "214955", "33493b"),
        )
    )
    return merge(parts)


@lru_cache(maxsize=1)
def orchard():
    rng = np.random.default_rng(312)
    fixtures, centers = lanterns()
    house = cottage()
    parts = [
        path(rng),
        hillside(),
        fences(),
        fixtures,
        house.place((-2.01, 9.79, 0), (0, 0, 21), 1.174),
        house.place((8.88, 6.95, -0.29), (0, 0, -24)),
        trees(rng),
        foliage(np.random.default_rng(978)),
    ]
    return merge(parts), centers


@lru_cache(maxsize=1)
def canopy():
    rng = np.random.default_rng(114)
    n = 38
    ends = xyz(rng.uniform(-2.6, 3.1, n), rng.uniform(0.59, 4.87, n), rng.uniform(2.784, 3.82, n))
    roots = ends + np.array([-0.247, 0.455, 1.33])
    stalks = tubes(
        np.stack((roots, (roots + ends) * 0.5 + [0.113, -0.04, 0], ends), axis=1),
        [0.017, 0.009, 0.005],
        OAK,
        n=5,
    )
    p = np.repeat(ends, 14, axis=0)
    p += rng.uniform((-0.186, -0.233, -0.115), (0.186, 0.251, 0.407), p.shape)
    rot = rng.uniform((-114, -87, 0), (90, 72, 360), p.shape)
    size = rng.uniform(0.083, 0.249, (len(p), 1))
    colors = palette(rng, len(p), "469f56", "638f4c", "215841", "3b824c", "6ca35a", "9caf4a")
    return stalks, p, rot, size, colors


def garden(t, camera):
    fixed, centers = orchard()
    stalks, p, rot, size, colors = canopy()
    wind = 1.86 * t + p[:, 0] * 3.11 + p[:, 1] + p[:, 2] * 0.74
    rotation = rot + xyz(8 * np.sin(wind), 5 * np.cos(wind), 7 * np.sin(0.64 * wind))
    moving = leaf().instances(p, rotation, size, colors=colors)
    warm = blackbody(2290, 0.252)
    lamps = tuple(Lamp(p, warm, 0.188, reach=2.57) for p in LIGHTS)
    glints = halos(camera, centers, 0.435, (0.527, 0.156, 0.045), power=3.41, sides=12)
    return merge([fixed, stalks, moving, glints]), lamps
