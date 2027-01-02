# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Costumes, articulated hands and boots for both fighters."""

from functools import lru_cache
from itertools import pairwise
from math import cos, pi, sin, tau

import numpy as np

from fableframe.biped import FINGERS, SIDES
from fableframe.geometry import Material as M
from fableframe.geometry import ball, hoop, merge, rgb, rings, spline, surface, transform, tube, xyz
from fableframe.skeleton import align

from .actors import BRIN, KING, KNIGHT, MALLOW
from .props import (
    BRONZE,
    GILT,
    GOLD,
    IRON,
    LEATHER,
    NAVY,
    PLUM,
    RED,
    ROSE,
    STEEL,
    barrel,
    brooch,
    button,
    sunburst,
)

VIOLET = "8342b5"


def gradient(v, lo, hi):
    u = np.clip((v - lo) / (hi - lo), 0, 1)
    return u * u * (3 - 2 * u)


def bind_strip(skeleton, mesh, u, marks):
    """Blend neighbouring stations along a continuous skin."""
    weights = {}
    last = np.ones_like(u)
    for (x, joint), (y, _) in pairwise(marks):
        w = gradient(u, x, y)
        weights[joint] = last - w
        last = w
    weights[marks[-1][1]] = last
    return skeleton.skin(mesh, weights)


@lru_cache
def sleeves(king, sign, arm):
    """A single continuous surface follows limb swing and forearm roll."""
    sk = KING if king else KNIGHT
    if arm:
        names = ["shoulder", "upperTwist", "elbow", "foreTwist", "wrist"]
        scale = 0.188 if king else 0.075
        palette = (VIOLET, "9e46ae") if king else ("12233e", "345c86")
        material = M.SKIN if king else M.FABRIC
    else:
        names = ["hip", "thighTwist", "knee", "ankle"]
        scale = 0.231 if king else 0.093
        palette = ("26172e", "4c2b5c") if king else ("151f38", "323561")
        material = M.FABRIC
    joints = [name + "." + sign for name in names]
    points = sk.bind[[sk.index[j] for j in joints]]
    first, middle, end = points[0], points[2], points[-1]
    outline = [
        (-0.22, 0.15),
        (-0.10, 0.77),
        (0.07, 1.08),
        (0.30, 1.03),
        (0.49, 1.10),
        (0.72, 0.93),
        (0.94, 0.789),
        (1, 0.753),
        (1.19, 0.89),
        (1.36, 0.887),
        (1.68, 0.64),
        (1.94, 0.53),
        (2.08, 0.38),
        (2.09, 0.01),
    ]
    if not arm:
        outline = [
            (-0.31, 0.1),
            (-0.13, 0.91),
            (0.11, 1.08),
            (0.38, 1.008),
            (0.65, 0.94),
            (0.88, 0.77),
            (1, 0.81),
            (1.23, 0.85),
            (1.47, 0.81),
            (1.78, 0.65),
            (2, 0.61),
            (2.06, 0.07),
        ]
    s, r = spline(outline, 53).T
    s, r = s[:, None], r[:, None] * scale
    a = np.linspace(-pi, pi, 37)
    folds = 0.038 * np.cos(s * 39 + 2.1 * np.cos(a * 2 + s * 4)) * np.exp(-(((s - 0.81) / 0.33) ** 2))
    if material == M.SKIN:
        folds *= 0.11
    r = r * (1 + folds + 0.023 * np.cos(4 * a + 4 * s))
    x0, y0, z0 = [np.interp(s, [0, 1, 2], v) for v in zip(first, middle, end, strict=True)]
    p = xyz(x0 + r * np.sin(a), y0 - r * 0.96 * np.cos(a), z0)
    tint = 0.45 + 0.22 * np.cos(a - 0.58) + 0.21 * np.sin(s * 3)
    c = rgb(palette[0]) + tint[..., None] * (rgb(palette[1]) - rgb(palette[0]))
    mesh = surface(p, c, material, closed=True)
    loc = np.repeat(s[:, 0], len(a))
    if arm:
        marks = list(zip((0.02, 0.52, 1.14, 1.69, 2.38), joints, strict=True))
    else:
        marks = list(zip((0.05, 0.48, 1.21, 2.54), joints, strict=True))
    return bind_strip(sk, mesh, loc, marks)


@lru_cache
def boot(king):
    """Stacked soles, heel, flared leather shaft, steel greave and toe cap."""
    parts = [
        ball((0, -0.045, -0.014), (0.091, 0.142, 0.065), "53232b", M.LEATHER, n=30, power=0.67),
        ball((0, -0.048, -0.062), (0.095, 0.152, 0.025), "271932", M.LEATHER, n=28, power=0.56),
        ball((0, 0.042, -0.062), (0.085, 0.062, 0.025), "1a1228", M.LEATHER, n=20, power=0.46),
        ball(
            (0, -0.115, -0.017),
            (0.096, 0.089, 0.059),
            PLUM if king else STEEL,
            M.METAL,
            n=34,
            power=0.69,
        ),
        hoop((0, -0.043, -0.043), (0.094, 0.151), 0.005, GOLD, M.METAL, n=42),
        barrel(
            [
                (-0.05, 0.063),
                (0.026, 0.078),
                (0.091, 0.074),
                (0.104, 0.092),
                (0.112, 0.094),
                (0.115, 0.087),
                (0.115, 0.041),
                (0.112, 0.022),
            ],
            LEATHER,
            M.LEATHER,
        ),
        hoop((0, 0, 0.086), 0.079, 0.009, BRONZE, M.METAL),
        hoop((0, 0, 0.037), 0.074, 0.009, GOLD, M.METAL),
        button((0, -0.077, 0.046), 0.014),
    ]
    base = merge(parts[:5])
    parts = parts[5:]
    for side in (-1, 1):
        for j in range(3):
            parts.append(button((side * 0.077, -0.137 + j * 0.026, 0.012 - j * 0.0007), 0.006, GILT))
    scale = (2.05, 1.86, MALLOW.ankle / 0.087) if king else (1, 1, BRIN.ankle / 0.087)
    return base.place(scale=scale), merge(parts).place(scale=scale)


def footwear(actor, sign):
    """Keep the sole planted while the top of the boot follows the shin."""
    base, leather = boot(actor.king)
    pose = actor.pose
    shoe = pose.matrix("ankle." + sign)
    cuff = shoe.copy()
    shin = pose.point("knee." + sign) - shoe[:3, 3]
    cuff[:3, :3] = align(shoe[:3, 2], shin) @ shoe[:3, :3]
    weight = gradient(leather.vertices[:, 2], -0.029, 0.086 if actor.king else 0.059)
    low = leather.moved(shoe)
    high = leather.moved(cuff)
    low.vertices[:, :6] += (high.vertices[:, :6] - low.vertices[:, :6]) * weight[:, None]
    return merge([base.moved(shoe), low])


@lru_cache
def guards(king, arm):
    parts = []
    color = IRON if king else NAVY
    if arm:
        parts.append(
            barrel(
                [(-0.246, 0.046), (-0.228, 0.052), (-0.135, 0.069), (-0.092, 0.071), (-0.085, 0.065)],
                color,
            )
        )
        for z, r, w in [
            (-0.091, 0.072, 0.009),
            (-0.113, 0.072, 0.004),
            (-0.221, 0.056, 0.008),
            (-0.204, 0.058, 0.004),
        ]:
            parts.append(hoop((0, 0, z), r, w, GOLD if w > 0.005 else GILT, M.METAL, n=28))
        for j in range(6):
            a = tau * j / 6
            parts.append(button((0.066 * cos(a), 0.066 * sin(a), -0.155), 0.009, GILT))
            band = tube(
                [(0.062 * cos(a), 0.062 * sin(a), -0.203), (0.069 * cos(a), 0.069 * sin(a), -0.119)],
                [0.0017, 0.0025],
                GOLD,
                M.METAL,
                n=6,
            )
            parts.append(band)
        return merge(parts).place(scale=(2.14, 2.14, 2.16) if king else 1)
    parts = [
        barrel([(-0.206, 0.073), (-0.176, 0.079), (-0.105, 0.085), (-0.063, 0.09)], color),
        hoop((0, 0, -0.082), 0.087, 0.009, GOLD, M.METAL, n=24),
        ball((0, -0.049, -0.017), (0.087, 0.054, 0.084), GOLD, M.METAL, n=26),
        ball((0, -0.061, -0.012), (0.078, 0.055, 0.076), PLUM if king else STEEL, M.METAL, n=26),
        sunburst((0, -0.111, -0.013), 0.049),
        hoop((0, 0, -0.156), 0.084, 0.008, BRONZE, M.METAL, n=24),
    ]
    return merge(parts).place(scale=(2.18, 2.1, 1.24) if king else 1)


@lru_cache
def palm(king, side):
    color = VIOLET if king else LEATHER
    mat = M.SKIN if king else M.LEATHER
    # One continuous palm from the forearm to the knuckles. The thenar
    # and hypothenar eminences soften into the concave center of the palm.
    stations = [
        (-1.096, 0.037, 0.014),
        (-1.06, 0.312, 0.091),
        (-0.951, 0.459, 0.171),
        (-0.823, 0.489, 0.194),
        (-0.632, 0.481, 0.211),
        (-0.475, 0.465, 0.229),
        (-0.287, 0.437, 0.243),
        (-0.115, 0.39, 0.244),
        (0.038, 0.353, 0.229),
        (0.207, 0.246, 0.149),
    ]
    z, w, d = spline(stations, 56).T
    a = np.linspace(-pi, pi, 69)
    x = w[:, None] * np.sin(a)
    z = z[:, None] + 0.17 * x**2 * gradient(z[:, None], -0.43, -1.0)
    f = side * x
    thumb = np.exp(-(((f - 0.266) / 0.229) ** 2) - ((z + 0.457) / 0.326) ** 2)
    outer = np.exp(-(((f + 0.321) / 0.152) ** 2) - ((z + 0.642) / 0.379) ** 2)
    lines = np.exp(
        -(((f - 0.052 + 0.186 * (z + 0.42) + 0.45 * (z + 0.478) ** 2) / 0.024) ** 2)
        - ((z + 0.488) / 0.271) ** 2
    )
    lines += 0.64 * np.exp(-(((z + 0.693 + 0.067 * f - 0.196 * f**2) / 0.027) ** 2) - (f / 0.356) ** 4)
    lines += 0.73 * np.exp(-(((z + 0.852 + 0.176 * f + 0.387 * f**2) / 0.021) ** 2) - (f / 0.384) ** 4)
    muscle = 0.141 * thumb + 0.092 * outer - 0.032 * lines
    y = -d[:, None] * np.cos(a) - muscle * np.maximum(0, np.cos(a)) ** 0.61
    margin = gradient(np.cos(a), 0.04, 0.8)
    tint = (0.073 + 0.45 * thumb + 0.27 * outer + 0.173 * gradient(-z, 0.57, 0.928)) * margin
    base = rgb(color)
    pal = base + (rgb("c35cb2" if king else "964128") - base) * tint[..., None]
    pal *= 1 - 0.216 * lines[..., None] * margin[None, :, None]
    parts = [surface(xyz(x, y, z), pal, mat, closed=True)]
    if not king:
        parts.extend(
            [
                ball((0, 0.215, -0.484), (0.351, 0.092, 0.331), STEEL, M.METAL, n=24, power=0.67),
                ball((0, 0.297, -0.492), (0.204, 0.032, 0.192), GOLD, M.METAL, n=12),
            ]
        )
    return merge(parts)


def hands(actor, side, sign):
    """Each digit follows its own metacarpal, three phalanges and fingertip."""
    p = actor.body.palm
    pose = actor.pose
    wrist = pose.matrix("wrist." + sign)
    parts = [palm(actor.king, side).moved(wrist @ transform(scale=p))]
    material = M.SKIN if actor.king else M.LEATHER
    for i, digit in enumerate((*FINGERS, "thumb")):
        thumb = i == 4
        joints = [digit + j + "." + sign for j in ("1", "2", "3", "Tip")]
        a, b, c, d = [pose.point(name) for name in joints]
        start = pose.point("palm." + sign) if thumb else pose.point(digit + "Base." + sign)
        # A rounded cap continues the surface of each finger, avoiding open tubes.
        length = np.linalg.norm(d - c)
        normal = (d - c) / length
        width = p * (0.174 if thumb else (0.122 if i == 3 else 0.135))
        points = [
            start,
            a,
            (a + b) * 0.5,
            b,
            (b + c) * 0.5,
            c,
            (c + d) * 0.5,
            d,
            d + normal * width * 0.61,
            d + normal * width * 0.79,
        ]
        radii = [1.01, 1.11, 1.036, 1.023, 0.94, 0.932, 0.912, 0.814, 0.504, 0.01]
        if thumb:
            radii[:3] = [0.93, 1.14, 1.019]
            points[0] = pose.point("palm." + sign, (0.115 * side * p, -0.066 * p, -0.195 * p))
        tint = rgb("984ab9" if actor.king else "874130")
        u = np.linspace(0, 1, 39)
        folds = np.exp(-(((u - 0.328) / 0.019) ** 2)) + 0.79 * np.exp(-(((u - 0.554) / 0.021) ** 2))
        shade = (
            np.interp(u, [0, 0.14, 0.29, 0.45, 0.67, 0.851, 1], [0.71, 0.9, 1, 0.965, 1.04, 1.23, 1])
            - 0.169 * folds
        )
        colors = tint * shade[:, None, None]
        r = width * spline(radii, len(u)) * (1 - 0.05 * folds)
        parts.append(tube(spline(points, len(u)), r, colors, material, n=14))
        if actor.king:
            if i == 2:
                # The signet moves with the first phalanx during the wave.
                ring = merge(
                    [
                        barrel(
                            [(-0.059, 0.045), (-0.052, 0.049), (-0.029, 0.049), (-0.022, 0.045)], GOLD
                        ),
                        hoop((0, 0, -0.055), 0.047, 0.0031, GILT, M.METAL, n=28, sides=6),
                        hoop((0, 0, -0.025), 0.047, 0.0031, GILT, M.METAL, n=28, sides=6),
                        brooch((0, -0.051, -0.041), 0.021, ROSE).place(rot=(0, 0, 180)),
                    ]
                )
                parts.append(ring.moved(pose.matrix(joints[0])))
            frame = pose.matrix(joints[2])
            nail = ball(
                (0, width * 0.896, -length * 0.795),
                (width * 0.693, width * 0.165, width * 0.803),
                "54236d",
                M.GEM,
                n=14,
                power=0.78,
            )
            parts.append(nail.moved(frame))
        else:
            seam = hoop((0, 0, -0.006), (0.0139, 0.0139), 0.00092, "b66643", M.LEATHER, n=14, sides=5)
            parts.append(seam.moved(pose.matrix(joints[1])))
    return merge(parts)


@lru_cache
def shoulder(king, side):
    """Overlapping spaulders with a raised rim and a tapered engraved plate."""
    parts = []
    tint = PLUM if king else STEEL
    profile = [
        (-0.056, 0.117, 0.127),
        (-0.035, 0.140, 0.149),
        (-0.011, 0.141, 0.15),
        (0.021, 0.135, 0.145),
        (0.064, 0.112, 0.127),
        (0.088, 0.082, 0.091),
        (0.099, 0.051, 0.056),
        (0.103, 0.001, 0.001),
    ]
    shell = spline(profile, 42)
    parts.append(rings(shell, tint, M.METAL, n=68))
    parts.extend(
        [
            hoop((0, 0, -0.018), (0.141, 0.15), 0.012, GOLD, M.METAL, n=56),
            hoop((0, 0, 0.001), (0.139, 0.15), 0.0032, GILT, M.METAL, n=50),
            rings(
                [(-0.096, 0.118, 0.123), (-0.07, 0.127, 0.133), (-0.032, 0.128, 0.139)],
                IRON if king else NAVY,
                M.METAL,
            ),
            hoop((0, 0, -0.083), (0.124, 0.13), 0.0068, GOLD, M.METAL),
            button((0, -0.148, 0.016), 0.016, GILT),
        ]
    )
    for j in range(10):
        a = tau * j / 10 + pi / 10
        parts.append(button((0.14 * sin(a), -0.148 * cos(a), -0.017), 0.0065, GILT))
    for j in range(3):
        # Follow the domed surface exactly so the etched feathers stay visible.
        u = np.linspace(0, 1, 29)
        angle = side * (0.244 + 0.087 * j + u * (1.272 - 0.144 * j))
        z = 0.011 + 0.012 * j + 0.038 * u + 0.005 * np.sin(pi * u)
        rx, ry = (np.interp(z, shell[:, 0], r) + 0.0017 for r in shell.T[1:])
        path = xyz(rx * np.sin(angle), -ry * np.cos(angle), z)
        parts.append(tube(path, 0.00041 + 0.0035 * np.sin(pi * u) ** 0.64, GILT, M.METAL, n=8))
        if king:
            x = side * (0.024 + j * 0.048)
            parts.extend(
                [
                    hoop(
                        (x, 0, 0.088 - 0.018 * j),
                        0.037,
                        0.0052,
                        GOLD,
                        M.METAL,
                        n=20,
                        rot=(0, side * (15 + 18 * j), 0),
                    ),
                    tube(
                        [
                            (x, 0, 0.047 - 0.011 * j),
                            (x + side * 0.012, 0, 0.102 - 0.018 * j),
                            (x + side * 0.032, 0, 0.151 - 0.019 * j),
                            (x + side * 0.072, 0, 0.179 - 0.02 * j),
                        ],
                        [0.036, 0.033, 0.02, 0.0003],
                        GOLD,
                        M.METAL,
                        steps=18,
                        n=14,
                    ),
                ]
            )
    return merge(parts).place(
        rot=(0, side * 11, 0), scale=(2.68, 2.63, 2.59) if king else (0.91, 0.91, 0.91)
    )


@lru_cache
def tunic(king, *, with_neck=True):
    """Cloth over the rib cage and hips, bound along the articulated spine."""
    body, sk = (MALLOW, KING) if king else (BRIN, KNIGHT)
    if king:
        profile = [
            (0.427, 0.32, 0.27),
            (0.493, 0.63, 0.391),
            (0.531, 0.731, 0.532),
            (0.651, 0.737, 0.541),
            (0.898, 0.695, 0.511),
            (1.13, 0.77, 0.591),
            (1.38, 0.808, 0.546),
            (1.519, 0.65, 0.431),
            (1.63, 0.362, 0.266),
            (1.65, 0.061, 0.099),
        ]
    else:
        profile = [
            (0.516, 0.036, 0.035),
            (0.545, 0.218, 0.153),
            (0.577, 0.211, 0.156),
            (0.673, 0.182, 0.14),
            (0.705, 0.173, 0.129),
            (0.789, 0.164, 0.132),
            (0.941, 0.201, 0.143),
            (1.028, 0.23, 0.139),
            (1.069, 0.204, 0.128),
            (1.107, 0.12, 0.099),
            (1.125, 0.077, 0.061),
        ]
    z, rx, ry = spline(profile, 54).T
    a = np.linspace(-pi, pi, 85)
    u = np.linspace(0, 1, len(z))[:, None]
    flutes = (
        0.994
        + 0.028 * np.cos(a * 16 + 1.3 * u) * np.exp(-u * 3.4)
        + 0.008 * np.sin(44 * u + 2.8 * np.cos(5 * a))
    )
    points = xyz(rx[:, None] * np.sin(a) * flutes, -ry[:, None] * np.cos(a) * flutes, z[:, None])
    color = np.broadcast_to(rgb(IRON if king else NAVY), points.shape).copy()
    color[3:5] = rgb("c68237" if king else "e5b977")
    color[6] = rgb("794a2d")
    color[7:] *= (0.80 + 0.36 * u[7:])[..., None]
    cloth = surface(points, color, M.FABRIC, closed=True)
    # A tapered neck with subtle paired sternomastoid ridges.
    rel = np.array([-0.018, 0, 0.18, 0.41, 0.68, 0.85, 0.98])
    width = np.array([0.77, 0.74, 0.57, 0.45, 0.44, 0.49, 0.5]) * body.head_radius
    zz = body.shoulder + rel * (body.head - body.shoulder)
    neck = rings(
        list(zip(zz, width, width * 0.92, -rel * 0.16 * body.head_radius, strict=True)),
        VIOLET if king else "db835b",
        M.SKIN,
    )
    mesh = merge([cloth, neck]) if with_neck else cloth
    marks = [
        (sk.bind[sk.index[j], 2], j) for j in ("pelvis", "L3", "T11", "chest", "T3", "C6", "C2", "head")
    ]
    return bind_strip(sk, mesh, mesh.vertices[:, 2], marks)


@lru_cache
def breastplate(king):
    if king:
        profile = [
            (0.85, 0.635, 0.55),
            (0.882, 0.705, 0.568),
            (0.966, 0.76, 0.638),
            (1.215, 0.779, 0.655),
            (1.379, 0.743, 0.58),
            (1.463, 0.65, 0.546),
            (1.526, 0.401, 0.396),
        ]
    else:
        profile = [
            (0.754, 0.148, 0.116),
            (0.771, 0.178, 0.147),
            (0.861, 0.188, 0.161),
            (0.96, 0.218, 0.166),
            (1.018, 0.223, 0.159),
            (1.063, 0.192, 0.141),
            (1.094, 0.145, 0.108),
        ]
    shell = spline(profile, 57)
    parts = [rings(shell, PLUM if king else STEEL, M.METAL, n=76)]
    for k in (1, -2):
        z, rx, ry = profile[k]
        parts.append(hoop((0, 0, z), (rx, ry), 0.017 if king else 0.0062, GOLD, M.METAL, n=60))
    for side in (-1, 1):
        for j in range(3):
            # Three tapered engraved feathers nest in the breastplate.
            u = np.linspace(0, 1, 37)
            angle = side * (0.073 + 0.012 * j + (0.902 - 0.061 * j) * u)
            if king:
                z = 1.145 - 0.046 * j + 0.193 * u**1.49
            else:
                z = 0.897 - 0.023 * j + 0.093 * u**1.58
            scale = 3.13 if king else 1
            rx, ry = (np.interp(z, shell[:, 0], r) + 0.0023 * scale for r in shell.T[1:])
            path = xyz(rx * np.sin(angle), -ry * np.cos(angle), z)
            size = (0.00038 + 0.0082 * np.sin(pi * u) ** 0.65) * scale
            parts.append(
                tube(path, size, BRONZE if j == 1 else GOLD, M.METAL, n=11, flat=0.466, up=(0, 1, 0))
            )
        if not king:
            p = np.array(
                [
                    [0.132, -0.08, 0.798],
                    [0.156, -0.099, 0.838],
                    [0.186, -0.094, 0.953],
                    [0.194, -0.069, 1.04],
                    [0.164, -0.025, 1.096],
                ]
            )
            p[:, 0] *= side
            parts.extend(
                [
                    tube(p, 0.026, "603021", M.LEATHER, steps=16, n=12, flat=0.36, up=(0, 1, 0)),
                    button((side * 0.184, -0.109, 0.96), 0.009),
                    button((side * 0.164, -0.109, 0.867), 0.0075),
                ]
            )
    if king:
        parts.append(sunburst((0, -0.653, 1.211), 0.25))
        parts.append(brooch((0, -0.701, 1.231), 0.164, ROSE))
        for j in range(23):
            u = (j - 11) / 11
            parts.append(
                hoop(
                    (u * 0.71, -0.677 + 0.239 * u * u, 1.235 + 0.301 * u * u),
                    (0.061, 0.048),
                    0.0162,
                    GOLD,
                    M.METAL,
                    rot=(90, -u * 23, 50 * (j % 2)),
                    n=21,
                    sides=8,
                )
            )
    else:
        parts.append(sunburst((0, -0.17, 0.92), 0.072))
        parts.append(brooch((0, -0.183, 0.925), 0.032))
    return merge(parts)


@lru_cache
def belt(king):
    z, w, d, h = (0.801, 0.724, 0.562, 0.076) if king else (0.723, 0.19, 0.15, 0.036)
    parts = [
        rings(
            [
                (z + dz, w * k, d * k)
                for dz, k in [(-h, 0.95), (-h * 0.91, 1), (h * 0.93, 1), (h, 0.95)]
            ],
            "3a1929" if king else "613424",
            M.LEATHER,
            n=62,
        )
    ]
    for j in (-1, 1):
        parts.append(hoop((0, 0, z + j * h * 0.82), (w, d), h * 0.085, BRONZE, M.METAL, n=60, sides=6))
    for j in range(22):
        a = j * tau / 22
        parts.append(button((w * sin(a), -d * cos(a), z), h * 0.174, GOLD))
    parts.extend(
        [
            ball((0, -d, z), (h * 1.52, h * 0.45, h * 1.22), GOLD, M.METAL, power=0.46, n=28),
            ball(
                (0, -d - h * 0.173, z), (h * 1.21, h * 0.45, h * 0.9), IRON, M.LEATHER, power=0.5, n=24
            ),
            button((0, -d - h * 0.642, z), (h * 0.68, h * 0.14, h * 0.57), GILT),
        ]
    )
    if not king:
        parts.extend(
            [
                ball(
                    (-0.186, -0.041, 0.665), (0.044, 0.075, 0.069), LEATHER, M.LEATHER, power=0.55, n=22
                ),
                ball(
                    (-0.19, -0.057, 0.689), (0.045, 0.076, 0.042), "995128", M.LEATHER, power=0.67, n=22
                ),
                button((-0.182, -0.132, 0.676), 0.011),
            ]
        )
    return merge(parts)


@lru_cache
def scarf():
    """Two overlapping folds with a rolled edge, piping and cloth texture."""
    a = np.linspace(-pi, pi, 109)
    v = np.linspace(0, 1, 24)[:, None]
    parts = []
    for layer in (0, 1):
        center = 1.061 + layer * 0.064 + (1 - 2 * layer) * 0.046 * np.sin(a + 0.35)
        center -= 0.037 * np.cos(a)
        r = (
            1
            - 0.083 * layer
            + 0.075 * np.sin(v * pi)
            + 0.031 * np.cos(14 * v + np.cos(2 * a) * 2)
            + 0.048 * np.cos(5 * a + v * 1.32)
        )
        r -= 0.104 * (v - 0.53) ** 2
        if layer == 1:
            r -= 0.046 * gradient(v, 0.44, 0.03)
        x = 0.187 * np.sin(a) * r
        y = -0.189 * np.cos(a) * r
        z = center + 0.122 * (v - 0.48) + 0.013 * np.sin(3 * a + v * 1.17)
        # Drape over the cuirass instead of going through the breastplate.
        apron = gradient(z, 1.089, 0.985) * np.maximum(0, np.cos(a))
        y -= apron * (0.019 + 0.019 * np.sin(a) ** 2)
        tint = 0.65 + 0.35 * np.sin(v * pi * 0.68) + 0.09 * np.cos(4 * a + 11 * v)
        c = rgb("cb1731" if not layer else "e22235") * tint[..., None]
        pts = xyz(x, y, z)
        parts.append(surface(pts, c, M.FABRIC, closed=True))
        for k in (0, -1):
            parts.append(tube(pts[k], 0.0042, "94102d" if k == 0 else "f14033", M.FABRIC, n=8))
        if layer == 1:
            for j in range(27, 81):
                line = pts[20, j : j + 2]
                line = line * (1.006, 1.008, 1)
                parts.append(
                    tube([line[0], 0.46 * line[0] + 0.54 * line[1]], 0.00116, "ffad66", M.FABRIC, n=5)
                )
    parts.extend(
        [
            ball((-0.119, 0.102, 1.113), (0.092, 0.066, 0.094), RED, M.FABRIC),
            brooch((-0.093, -0.192, 1.042), 0.035).place(rot=(0, 0, -6)),
        ]
    )
    return merge(parts)


@lru_cache
def mantle(king):
    """Bind the scarf ends and royal cape to their own articulated chains."""
    sk = KING if king else KNIGHT
    name = "cape" if king else "scarf"
    joints = [name + suffix for suffix in ("", ".2", ".3", ".4", ".tip")]
    pos = sk.bind[[sk.index[j] for j in joints]]
    pts = spline(pos, 56)
    s = np.linspace(0, 1, len(pts))[:, None]
    v = np.linspace(-1, 1, 53)
    if king:
        x = (1.11 + 0.16 * s - 0.34 * np.exp(-s * 14)) * v
        y = pts[:, 1:2] + 0.098 * np.cos(15 * v + 1.3 * s) - 0.532 * v**2
        z = pts[:, 2:] + 0.104 * (1 - np.cos(pi * v)) + 0.014 * np.cos(16 * v) * s
    else:
        x = pts[:, 0:1] + 0.032 * abs(v) * s**13
        y = pts[:, 1:2] + 0.019 * np.cos(4.5 * v + 6 * s)
        z = pts[:, 2:] + 0.079 * v * (1 - 0.2 * s) + 0.043 * np.sin(9 * s + v)
    p = xyz(x, y, z)
    c = np.broadcast_to(rgb("b20b30" if king else "e72038"), p.shape).copy()
    c[:, -2] = c[:, 1] = c[-2, :] = rgb("ffb050")
    c[:, 2] *= 0.58
    c[:, -3] *= 0.58
    mesh = surface(p, c, M.FABRIC)
    return bind_strip(
        sk, mesh, np.repeat(s[:, 0], len(v)), list(zip(np.linspace(0, 1, 5), joints, strict=True))
    )


def outfit(actor):
    p, king = actor.pose, actor.king
    parts = [
        tunic(king).deform(p),
        mantle(king).deform(p),
        belt(king).moved(p.deform_matrix("pelvis")),
        breastplate(king).moved(p.deform_matrix("chest")),
    ]
    if not king:
        parts.append(scarf().moved(p.deform_matrix("T2")))
    for side, sign in SIDES:
        offset = p.matrix("shoulder." + sign)
        offset[:3, :3] = p.matrix("clavicle." + sign)[:3, :3]
        parts.extend(
            [
                sleeves(king, sign, True).deform(p),
                sleeves(king, sign, False).deform(p),
                shoulder(king, side).moved(offset),
                guards(king, True).moved(
                    p.matrix("foreTwist." + sign) @ transform((0, 0, 0.59 * actor.body.forearm))
                ),
                guards(king, False).moved(p.matrix("knee." + sign)),
                footwear(actor, sign),
                hands(actor, side, sign),
            ]
        )
    return merge(parts)
