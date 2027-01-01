# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Hero prop. A stitched welt, overlapping sabatons and a hinged leather cuff."""

from functools import lru_cache
from math import cos, sin, tau

import numpy as np

from examples.test663.actors import BRIN
from examples.test663.props import BRONZE, GILT, GOLD, button, sunburst
from examples.test663.wardrobe import gradient
from fableframe.geometry import Material as M
from fableframe.geometry import ball, hoop, merge, rgb, rings, surface, tube, xyz
from fableframe.skeleton import align

from .motion import HEEL, LENGTH, TOE

TEAMS = ("1259b6", "bd2035")
RIMS = ("3edcff", "ff8739")
INLAYS = ("173a73", "771c2e")


def footprint(a, inset=0):
    """The points at 0 and pi lie at the toe and the heel, respectively."""
    depth = np.cos(a)
    x = np.sign(np.sin(a)) * abs(np.sin(a)) ** 0.66
    y = -np.sign(depth) * abs(depth) ** 0.76
    width = 0.086 - 0.011 * y + 0.007 * np.cos(3.142 * (y + 0.42))
    return (width - inset) * x, (HEEL - TOE) / 2 + (LENGTH / 2 - inset) * y


@lru_cache
def base(second):
    parts = []
    a = np.linspace(0, tau, 97)
    stack = [
        (0.000, 0.008, "22182b"),
        (0.000, 0.003, "24182b"),
        (0.002, 0.001, "291c2e"),
        (0.006, 0.000, "332335"),
        (0.013, 0, "402637"),
        (0.014, 0.002, "170d20"),
        (0.016, 0.002, "160e21"),
        (0.018, 0.000, "814428"),
        (0.024, 0.000, "aa6335"),
        (0.027, 0.002, "7f3b26"),
        (0.028, 0.003, "5d2623"),
        (0.030, 0.005, "442434"),
        (0.030, 0.021, "321b29"),
    ]
    edges = [xyz(*footprint(a, d), z) for z, d, _ in stack]
    parts.append(
        surface(edges, np.array([rgb(c) for _, _, c in stack])[:, None, :], M.LEATHER, closed=True)
    )
    for j in (0, -1):
        parts.append(
            surface([edges[j], edges[j] * [0.001, 0.001, 1]], "231623", M.LEATHER, closed=True)
        )
    # Waxed stitching follows the actual silhouette including the instep.
    for i in range(66):
        angles = (i + np.linspace(0.12, 0.78, 4)) * tau / 66
        parts.append(
            tube(
                xyz(*footprint(angles, -0.00015), 0.021),
                [0.00058, 0.00097, 0.00097, 0.00058],
                "f4bc73",
                n=5,
            )
        )
    # Tread grooves at the front and back edges.
    for i in range(52):
        x, y = footprint(i * tau / 52)
        parts.append(
            tube(
                [(x * 0.989, y * 0.99, 0.0015), (x * 1.001, y, 0.008)],
                0.00125,
                "171123",
                M.LEATHER,
                n=5,
            )
        )
    parts.append(
        rings(
            [
                (0.023, 0.063, 0.12, -0.05),
                (0.027, 0.078, 0.117, -0.038),
                (0.046, 0.077, 0.116, -0.038),
                (0.065, 0.076, 0.112, -0.033),
                (0.079, 0.075, 0.097, -0.022),
                (0.094, 0.072, 0.089, -0.012),
                (0.111, 0.071, 0.078, -0.005),
                (0.128, 0.07, 0.07, 0),
                (0.143, 0.063, 0.06, 0),
            ],
            "753526",
            M.LEATHER,
            n=64,
            power=0.74,
        )
    )

    # The steel cap is lofted in slices from the toe back toward the ankle.
    def cap(section, shade):
        arc = np.linspace(-np.pi / 2, np.pi / 2, 41)
        y, rx, rz = np.asarray(section).T[:, :, None]
        u = np.sin(arc)
        p = xyz(rx * u, y - 0.008 * np.cos(arc), 0.029 + rz * np.cos(arc) ** 0.74)
        parts.append(surface(p, shade, M.METAL))
        parts.append(tube(p[-1], 0.0032, GOLD, M.METAL, n=9))
        parts.append(tube(p[1], 0.0018, GILT, M.METAL, n=6))
        for side in (-1, 1):
            parts.append(
                button((side * float(rx[-2, 0]) * 0.982, float(y[-2, 0]), 0.043), 0.0042, GILT)
            )

    cap(
        [
            (-0.196, 0.004, 0.004),
            (-0.193, 0.029, 0.026),
            (-0.18, 0.06, 0.044),
            (-0.162, 0.08, 0.054),
            (-0.14, 0.087, 0.058),
            (-0.123, 0.091, 0.063),
            (-0.119, 0.09, 0.062),
        ],
        TEAMS[second],
    )
    cap(
        [
            (-0.125, 0.089, 0.061),
            (-0.121, 0.092, 0.065),
            (-0.109, 0.092, 0.071),
            (-0.094, 0.092, 0.08),
            (-0.091, 0.09, 0.079),
        ],
        INLAYS[second],
    )
    cap(
        [
            (-0.096, 0.09, 0.078),
            (-0.092, 0.093, 0.083),
            (-0.082, 0.092, 0.094),
            (-0.063, 0.09, 0.099),
            (-0.06, 0.089, 0.096),
        ],
        TEAMS[second],
    )
    for side in (-1, 1):
        # Reinforcement at the heel and its pair of small copper rivets.
        points = [
            (side * 0.078, -0.061, 0.03),
            (side * 0.078, -0.033, 0.064),
            (side * 0.069, 0.013, 0.087),
            (side * 0.059, 0.058, 0.081),
            (side * 0.046, 0.081, 0.034),
        ]
        parts.append(tube(points, 0.0035, BRONZE, M.METAL, n=9, steps=24))
        for j in range(2):
            parts.append(button((side * (0.078 - 0.004 * j), -0.032 + 0.028 * j, 0.047), 0.0053, GOLD))
    result = merge(parts).place((0, 0, -BRIN.ankle))
    np.clip(result.vertices[:, 1], -TOE, HEEL, out=result.vertices[:, 1])
    return result


@lru_cache
def upper(second):
    parts = [
        rings(
            [
                (-0.047, 0.062, 0.07),
                (-0.015, 0.071, 0.074),
                (0.017, 0.077, 0.081),
                (0.053, 0.072, 0.077),
                (0.073, 0.073, 0.077),
                (0.094, 0.083, 0.085),
                (0.111, 0.087, 0.086),
                (0.122, 0.081, 0.08),
                (0.122, 0.058, 0.06),
            ],
            "5d2823",
            M.LEATHER,
            n=64,
        ),
        rings(
            [(0.069, 0.076, 0.079), (0.095, 0.088, 0.09), (0.111, 0.091, 0.091), (0.119, 0.089, 0.091)],
            TEAMS[second],
            M.METAL,
            n=64,
        ),
        rings(
            [(0.009, 0.08, 0.084), (0.014, 0.081, 0.085), (0.043, 0.079, 0.083), (0.048, 0.075, 0.078)],
            "492029",
            M.LEATHER,
            n=54,
        ),
    ]
    for z, r, w, c in [
        (0.008, 0.08, 0.003, BRONZE),
        (0.046, 0.078, 0.0033, GOLD),
        (0.075, 0.08, 0.004, GILT),
        (0.108, 0.09, 0.005, GOLD),
        (0.117, 0.089, 0.002, GILT),
    ]:
        parts.append(hoop((0, 0, z), (r, r + 0.002), w, c, M.METAL, n=56, sides=8))
    # A gilt compass rose marks the ankle joint, readable from either side.
    for side in (-1, 1):
        parts.extend(
            [
                ball((side * 0.078, 0, 0.03), (0.012, 0.036, 0.036), GOLD, M.METAL, n=30),
                ball((side * 0.084, 0, 0.03), (0.009, 0.029, 0.029), INLAYS[second], M.METAL, n=30),
                sunburst((0, 0, 0), 0.026).place((side * 0.093, 0, 0.03), rot=(0, 0, 90 * side)),
                ball((side * 0.097, 0, 0.03), (0.004, 0.006, 0.006), RIMS[second], M.GEM, n=14),
            ]
        )
    for i in range(10):
        a = tau * (i + 0.5) / 10
        parts.append(button((0.086 * sin(a), 0.088 * cos(a), 0.092), 0.0047, GILT))
    return merge(parts)


def boot(actor, sign, second):
    """Bend only the upper around the ankle. Keep the entire sole rigid."""
    shoe = actor.pose.matrix("ankle." + sign)
    cuff = shoe.copy()
    shin = actor.pose.point("knee." + sign) - shoe[:3, 3]
    cuff[:3, :3] = align(shoe[:3, 2], shin) @ shoe[:3, :3]
    leather = upper(second)
    low = leather.moved(shoe)
    high = leather.moved(cuff)
    weight = gradient(leather.vertices[:, 2], -0.018, 0.091)
    low.vertices[:, :6] += (high.vertices[:, :6] - low.vertices[:, :6]) * weight[:, None]
    return merge([base(second).moved(shoe), low])
