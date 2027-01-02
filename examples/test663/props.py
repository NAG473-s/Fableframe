# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Weapons, cloisonne badges and engraved metalwork. Grips are at the origin."""

from functools import lru_cache
from math import cos, pi, sin, tau

import numpy as np

from fableframe.geometry import Material as M
from fableframe.geometry import ball, gem, hoop, merge, normalize, rgb, rings, surface, tube, xyz

GOLD = "e9a546"
GILT = "ffda84"
BRONZE = "975331"
STEEL = "5984ad"
NAVY = "163452"
LEATHER = "733427"
RED = "c71936"
ROSE = "fa3252"
AQUA = "06cfef"
PLUM = "4f275d"
IRON = "30213f"

# The centers of the striking faces and the shield boss in tool coordinates.
MAUL_FACE = (0, -0.371, 0.78)
SHIELD_FACE = (0, -0.168, 0)
SWORD_TIP = (0, 0, 0.863)


def point(matrix, local):
    return matrix[:3, 3] + matrix[:3, :3] @ local


def button(at, size, color=GOLD):
    return ball(at, size, color, M.METAL, n=14)


def barrel(profile, color, mat=M.METAL, sides=32, power=1):
    return rings([(z, r, r) for z, r in profile], color, mat, n=sides, power=power)


def emboss(outline, center, width, colors, size=1, mat=M.METAL):
    """Fill a planar XZ outline with a raised, bevelled relief."""
    p = np.vstack((outline, outline[0]))
    scale = np.array([1.0, 0.985, 0.82, 0.76, 0.003])[:, None]
    depth = np.array([0, 0.32, 0.86, 0.95, 1])[:, None] * width
    pal = np.array([rgb(colors[i]) for i in [0, 0, 1, 2, 2]])[:, None, :]
    return surface(xyz(p[:, 0] * scale, -depth, p[:, 1] * scale), pal, mat, closed=True).place(
        center, scale=size
    )


def sunburst(at, radius, length=1, color=GOLD):
    a = np.arange(16) * pi / 8
    r = np.array([1, 0.295, 0.67, 0.295] * 4)
    outline = np.stack((r * np.sin(a), r * np.cos(a) * length), axis=1)
    return emboss(outline, at, 0.136, (BRONZE, GILT, color), radius)


@lru_cache
def setting(color, facets=8):
    parts = [
        barrel(
            [(-0.2, 0.75), (-0.16, 0.91), (0.03, 1), (0.17, 0.96), (0.22, 0.81), (0.22, 0.002)],
            GOLD,
            sides=facets * 3,
        ),
        hoop((0, 0, 0.19), 0.9, 0.044, GILT, M.METAL, sides=8),
        hoop((0, 0, 0.235), 0.803, 0.076, BRONZE, M.METAL, sides=8),
    ]
    # Flat facet normals preserve the little triangular reflections as the stone turns.
    a = np.linspace(0, tau, facets + 1)
    for i, t in enumerate(a[:-1]):
        t = a[i] + pi / facets
        col = rgb(color) * (0.71 + 0.32 * np.sin(t * 7))
        for r, h, shade in [([0.786, 0.525], [0.23, 0.53], 1), ([0.525, 0.001], [0.53, 0.61], 1.36)]:
            v = np.array(r)[:, None]
            p = xyz(v * np.sin(a[i : i + 2]), -v * np.cos(a[i : i + 2]), np.array(h)[:, None])
            avg = normalize(np.cross(p[0, 1] - p[0, 0], p[1, 0] - p[0, 0]))
            parts.append(surface(p, col * shade, M.GEM, normals=avg))
    for j in range(4):
        t = j * pi / 2
        parts.append(
            ball((0.80 * cos(t), 0.80 * sin(t), 0.284), (0.084, 0.084, 0.093), GILT, M.METAL, n=10)
        )
    return merge(parts).place(rot=(90, 0, 0))


def brooch(center, r, color=AQUA):
    return setting(color).place(center, scale=(r, r, r * 1.14))


def leather_grip(bottom, top, radius, turns):
    a = np.linspace(0, tau * turns, 12 * turns)
    p = xyz(np.sin(a) * radius, np.cos(a) * radius, np.linspace(bottom, top, len(a)))
    return merge(
        [
            barrel([(bottom, radius), (top, radius)], "491d22", M.LEATHER, sides=20),
            tube(p, radius * 0.127, LEATHER, M.LEATHER, n=6),
            tube(np.add(p, (0, 0, 0.005)), radius * 0.042, BRONZE, M.METAL, n=5),
        ]
    )


@lru_cache
def sword():
    parts = [
        leather_grip(-0.141, 0.116, 0.025, 9),
        barrel(
            [(-0.2, 0.005), (-0.176, 0.044), (-0.151, 0.048), (-0.138, 0.029), (-0.118, 0.03)],
            GOLD,
            sides=10,
        ),
        hoop((0, 0, -0.136), 0.028, 0.005, GILT, M.METAL, n=24),
        hoop((0, 0, 0.086), 0.028, 0.007, GILT, M.METAL, n=24),
        brooch((0, -0.03, 0.111), 0.051),
    ]
    for side in (-1, 1):
        outline = np.array(
            [
                [0.014, 0.141],
                [0.087, 0.133],
                [0.189, 0.195],
                [0.171, 0.144],
                [0.104, 0.087],
                [0.017, 0.082],
            ]
        )
        parts.append(emboss(outline * [side, 1], (0, 0.026, 0), 0.057, (BRONZE, GILT, GOLD)))
        path = np.array(
            [[0.01, 0, 0.11], [0.098, 0.004, 0.105], [0.154, 0.001, 0.131], [0.186, 0, 0.187]]
        ) * [side, 1, 1]
        parts.append(tube(path, [0.044, 0.027, 0.02, 0.004], GOLD, M.METAL, steps=16, n=12))
    sections = np.array(
        [[0.128, 0.045], [0.19, 0.069], [0.23, 0.066], [0.758, 0.036], [0.863, 0.00013]]
    )
    p = np.array(
        [
            [-1, 0],
            [-0.976, -0.068],
            [-0.70, -0.34],
            [-0.664, -0.326],
            [-0.08, -0.51],
            [0, -0.51],
            [0.08, -0.51],
            [0.664, -0.326],
            [0.70, -0.34],
            [0.976, -0.068],
            [1, 0],
        ]
    )
    colors = np.array(
        [
            rgb(k)
            for k in (
                "fffcef",
                "d6f4ff",
                "ebfbff",
                "88aace",
                "accfe8",
                "ecfaff",
                "7196cb",
                "517ba2",
                "ddefff",
                "fffbf6",
                "ffffeb",
            )
        ]
    )
    for s in (-1, 1):
        frac = sections[:, 1:2]
        pts = xyz(p[:, 0] * frac, s * p[:, 1] * frac, sections[:, 0:1])
        parts.append(surface(pts, colors, M.METAL))
        parts.append(
            tube(
                [(0, s * 0.035, 0.195), (0, s * 0.028, 0.32), (0, s * 0.020, 0.724)],
                [0.004, 0.0028, 0.0006],
                "5cf5ff",
                M.GLOW,
                n=5,
            )
        )
    return merge(parts)


@lru_cache
def shield(*, clearance=0):
    """Leave extra room for a fencer's glove with a two-point hand strap."""
    parts = [barrel([(-0.094, 0.019), (0.094, 0.019)], LEATHER, M.LEATHER, 18)]
    face = [
        barrel(
            [
                (-0.025, 0.001),
                (-0.038, 0.248),
                (-0.029, 0.271),
                (0.013, 0.27),
                (0.047, 0.208),
                (0.069, 0.114),
                (0.074, 0.001),
            ],
            NAVY,
            M.METAL,
            64,
        ),
        barrel(
            [
                (-0.032, 0.243),
                (-0.046, 0.247),
                (-0.05, 0.27),
                (-0.04, 0.28),
                (0.011, 0.28),
                (0.024, 0.274),
                (0.029, 0.251),
                (0.021, 0.235),
                (0.014, 0.238),
            ],
            GOLD,
            sides=72,
        ),
        hoop((0, 0, 0.023), 0.268, 0.005, GILT, M.METAL, n=80),
        hoop((0, 0, 0.032), 0.233, 0.0051, BRONZE, M.METAL, n=80),
        hoop((0, 0, 0.041), 0.212, 0.0039, GOLD, M.METAL, n=80),
        hoop((0, 0, 0.053), 0.152, 0.0023, GOLD, M.METAL, n=80),
    ]
    for j in range(24):
        a = tau * j / 24
        x, y = 0.253 * sin(a), 0.253 * cos(a)
        face.append(button((x, y, 0.028), 0.009 if j % 3 else 0.014, GILT))
        if j % 3 == 0:
            n = np.linspace(a + 0.09, a + 0.69, 17)
            dist = 0.18 - 0.039 * np.sin((n - a - 0.09) * pi / 0.6)
            face.append(
                tube(
                    xyz(
                        dist * np.sin(n),
                        dist * np.cos(n),
                        np.interp(dist, [0.114, 0.208], [0.070, 0.049]),
                    ),
                    0.0021,
                    GILT,
                    M.METAL,
                    n=6,
                )
            )
    disc = [
        merge(face).place((0, -0.059, 0), rot=(90, 0, 0)),
        sunburst((0, -0.123, 0), 0.211),
        brooch((0, -0.137, 0), 0.063),
    ]
    if clearance:
        for side in (-1, 1):
            parts.append(
                barrel([(0, 0.017), (0.057 + clearance, 0.023)], BRONZE).place(
                    (0, 0, side * 0.089), rot=(90, 0, 0)
                )
            )
        disc = [chunk.place((0, -clearance, 0)) for chunk in disc]
    else:
        parts.append(barrel([(-0.095, 0.019), (0.0, 0.019)], BRONZE).place(rot=(-90, 0, 0)))
    return merge([*parts, *disc])


@lru_cache
def maul():
    """King Mallow's double-ended war hammer, with its front face at MAUL_FACE."""
    parts = [
        leather_grip(-0.327, 0.478, 0.061, 12),
        barrel(
            [(-0.48, 0.016), (-0.407, 0.091), (-0.388, 0.099), (-0.35, 0.094), (-0.303, 0.066)],
            GOLD,
            sides=10,
        ),
        hoop((0, 0, -0.316), 0.065, 0.017, GILT, M.METAL),
        hoop((0, 0, 0.276), 0.068, 0.011, BRONZE, M.METAL),
        barrel(
            [
                (0.331, 0.064),
                (0.344, 0.091),
                (0.391, 0.091),
                (0.397, 0.078),
                (0.491, 0.107),
                (0.55, 0.168),
                (0.606, 0.168),
                (0.693, 0.097),
            ],
            GOLD,
        ),
        hoop((0, 0, 0.472), 0.109, 0.012, IRON, M.METAL),
        barrel([(0.966, 0.117), (1.04, 0.131), (1.054, 0.118), (1.078, 0.011)], GOLD, sides=12),
        ball((0, 0, 0.78), (0.237, 0.264, 0.245), IRON, M.METAL, power=0.37, n=32),
    ]
    for side in (-1, 1):
        face = [
            barrel(
                [
                    (0, 0.232),
                    (0.185, 0.24),
                    (0.238, 0.213),
                    (0.261, 0.218),
                    (0.34, 0.269),
                    (0.369, 0.245),
                    (0.368, 0.001),
                ],
                IRON,
                sides=16,
                power=0.63,
            ),
            barrel(
                [(0.152, 0.245), (0.168, 0.254), (0.202, 0.254), (0.215, 0.237)],
                GOLD,
                sides=16,
                power=0.63,
            ),
            barrel(
                [
                    (0.248, 0.231),
                    (0.253, 0.239),
                    (0.301, 0.257),
                    (0.352, 0.283),
                    (0.374, 0.253),
                    (0.374, 0.22),
                    (0.362, 0.209),
                ],
                GOLD,
                sides=16,
                power=0.63,
            ),
            barrel([(0.303, 0.267), (0.337, 0.281)], BRONZE, sides=16, power=0.63),
            barrel([(0.227, 0.229), (0.241, 0.226)], "ff4d23", M.GLOW, sides=16, power=0.63),
            hoop((0, 0, 0.373), 0.196, 0.012, BRONZE, M.METAL),
            hoop((0, 0, 0.372), 0.115, 0.007, GOLD, M.METAL),
            gem((0, 0, 0.372), (0.081, 0.081, 0.008), "ff6734", M.GLOW),
        ]
        for j in range(8):
            a = tau * j / 8
            face.append(button((0.245 * cos(a), 0.245 * sin(a), 0.38), 0.018, GILT))
        parts.append(merge(face).place((0, 0, 0.78), rot=(90 * side, 0, 0)))
        crest = merge([sunburst((0, 0, 0), 0.26), brooch((0, -0.033, 0), 0.126, ROSE)])
        parts.append(crest.place((side * 0.233, 0, 0.78), rot=(0, 0, side * 90)))
        for k in (-1, 1):
            parts.append(
                tube(
                    [
                        (side * 0.13, k * 0.129, 0.925),
                        (side * 0.219, k * 0.132, 1.055),
                        (side * 0.226, k * 0.122, 1.168),
                    ],
                    [0.081, 0.052, 0.002],
                    "e7bc6c",
                    M.METAL,
                    n=18,
                    steps=11,
                )
            )
    return merge(parts)
