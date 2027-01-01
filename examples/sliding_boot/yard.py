# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Sunlit training ring. Contact and powder marks live in the 3D world."""

from functools import lru_cache
from math import cos, exp, sin, tau

import numpy as np

from examples.test663.garden import courtyard, flag
from examples.test663.grove import foliage
from examples.test663.props import GILT, GOLD, barrel
from fableframe.animation import ease
from fableframe.geometry import Material as M
from fableframe.geometry import ball, hoop, merge, rgb, surface, xyz

from .motion import CHALK, CONTACT, LANE, SLIDE, SLIP, STOP, heel

SEED = 417


@lru_cache
def dais():
    rng = np.random.default_rng(SEED)
    parts = []
    # One level slate slab under both feet. Flecks are fixed to its surface.
    a = np.linspace(0, tau, 217)[None, :]
    r = np.linspace(0.00001, 2.299, 88)[:, None]
    p = xyz(r * np.sin(a), -r * np.cos(a), 0)
    x, y = p[..., :2].transpose(2, 0, 1)
    tone = 0.93 + 0.107 * np.sin(7 * x + 1.15 * np.sin(5 * y)) + rng.uniform(-0.041, 0.041, x.shape)
    tone += 0.072 * np.sin(27 * x + 13 * y + np.sin(5 * y) + 0.72 * np.sin(15 * x))
    c = tone[..., None] * rgb("596077")
    c[r[:, 0] > 1.562] *= [0.71, 0.772, 0.898]
    parts.append(surface(p, c, M.STONE, uv=p[..., :2] * 0.263, normals=(0, 0, 1), closed=True))
    for radius, width in [(1.501, 0.004), (1.54, 0.009), (1.625, 0.008), (1.652, 0.003), (2.28, 0.013)]:
        parts.append(hoop((0, 0, -width * 0.88), radius, width, GOLD, M.METAL, n=190, sides=8))
    for i in range(48):
        angle = i * tau / 48
        u = np.array([0, 0.021, 0, -0.021, 0])
        radius = np.array([1.619, 1.58, 1.546, 1.58, 1.619])
        p = xyz(radius * sin(angle) + u * cos(angle), radius * cos(angle) - u * sin(angle), 0.0004)
        parts.append(surface([p, 0.002 * p + 0.998 * p.mean(axis=0)], GILT, M.METAL))
    # Small irregular petals and stone chips give the eye a stationary reference.
    for j in range(170):
        x, y = rng.uniform(-1.48, 1.48, 2)
        if abs(x - 0.28) < 0.652 and -0.36 < y < 0.38:
            continue
        length = rng.uniform(0.005, 0.022)
        parts.append(
            ball(
                (x, y, 0.0004),
                (length, 0.43 * length, 0.0018),
                rng.choice(["eab968", "df9451", "8e877e", "c26938", "f9d999"]),
                M.LEAF,
                n=8,
                rot=(0, rng.uniform(-4, 4), rng.uniform(0, 359)),
            )
        )
    return merge(parts)


@lru_cache
def target():
    """Braided straw rings on an oak practice stand."""
    parts = [barrel([(0, 0.17), (0.069, 0.183), (0.092, 0.077), (1.28, 0.066)], "8f5729", M.LEATHER)]
    for j in range(2):
        parts.append(hoop((0, 0, 0.32 + j * 0.041), 0.08, 0.015, GOLD, M.METAL))
    face = []
    for i in range(18):
        rad = 0.439 - 0.024 * i
        c = ("b16c35", "dfb158", "e7c48a", "f1d59c", "1e4d76", "f9ebb9", "bb3543", "f8ce90", "cf2646")[
            i // 2
        ]
        face.append(hoop((0, 0, 0.04 + 0.0015 * i), rad, 0.015, c, M.FABRIC, n=48, sides=8))
    parts.extend(
        [
            ball((0, 0, 1.128), (0.453, 0.074, 0.453), "ad6929", M.LEATHER, n=42, power=0.72),
            merge(face).place((0, -0.032, 1.128), rot=(90, 0, 0)),
        ]
    )
    return merge(parts)


@lru_cache
def stage():
    parts = [courtyard(SEED).place((0, 0, -0.021)), dais()]
    for x, y, a in ((-2.73, 2.78, 15), (2.634, 2.998, -18), (-1.812, 3.892, 6)):
        parts.append(target().place((x, y, -0.021), rot=(0, 0, a)))
    return merge(parts)


def yard(t):
    return [
        stage(),
        foliage(SEED, t),
        flag((-2.39, 4.478, 4.16), 3.29, "214388", t, 1),
        flag((2.39, 4.478, 4.16), 3.29, "b31e33", t, 3.1),
    ]


@lru_cache
def line():
    """Crumbling ends and gaps along a dashed transverse start mark."""
    rng = np.random.default_rng(92)
    parts = []
    for i in range(15):
        y = np.linspace(
            LANE - 0.235 + rng.uniform(-0.016, 0.03), LANE + 0.25 + rng.uniform(-0.021, 0.028), 67
        )
        x = CHALK + (i - 7) * 0.00114 + 0.0013 * np.sin(52 * y) + rng.normal(0, 0.0007, len(y))
        col = rgb("fff9d8") * rng.uniform(0.61, 1.93, (len(y), 1, 1))
        parts.append(
            surface(
                xyz(x[:, None] + np.array([-0.00092, 0.00092]), y[:, None], 0.00037 + 0.000035 * i),
                col,
                M.MATTE,
                normals=(0, 0, 1),
            )
        )
    for i in range(142):
        p = (CHALK + rng.normal(0, 0.0093), LANE + rng.uniform(-0.257, 0.273), 0.0006)
        parts.append(ball(p, rng.uniform(0.00025, 0.0013), "fffae7", M.MATTE, n=6))
    return merge(parts)


@lru_cache
def scratches():
    rng = np.random.default_rng(2831)
    return [
        (
            y,
            rng.uniform(0.00036, 0.0034),
            rng.uniform(0.004, 0.033),
            rng.uniform(0.0001, 0.004),
            rng.random(),
            rng.uniform(0.76, 2.8),
            rng.uniform(0.003, 0.018),
        )
        for y in rng.uniform(-0.058, 0.057, 56)
    ]


def powder(t, actor):
    """Measure exposed chalk behind the heel after contact, in world space."""
    parts = [line()]
    age = t - CONTACT
    if age < 0:
        return parts
    distance = max(0, min(SLIP, heel(actor) - CHALK))
    if distance > 0.00001:
        for i, (y, w, period, rough, k, light, offset) in enumerate(scratches()):
            left = CHALK + offset - 0.015
            right = CHALK + distance - offset * 0.62
            if left + 0.00038 >= right:
                continue
            x = np.linspace(left, right, 61)
            u = x - CHALK
            grit = 0.54 + 0.29 * np.sin(tau * u / period + 83 * k) + 0.17 * np.sin(3395 * u + i)
            ry = LANE + y + 0.13 * rough * np.sin(320 * u + 11 * k)
            z = 0.00055 + 0.000008 * i
            thickness = w * grit
            points = xyz(x[:, None], ry[:, None] + thickness[:, None] * [1, -1], z)
            c = rgb("fffae0") * (light * (0.42 + 0.58 * grit))[:, None, None]
            parts.append(surface(points, c, M.MATTE, normals=(0, 0, 1)))
    # Ballistic chalk particles. A second plume can only come from moving contact.
    rng = np.random.default_rng(714)
    for i, (q, h, u, v, m) in enumerate(rng.random((111, 5))):
        drag = i > 62
        start = SLIDE - CONTACT + q * (STOP - SLIDE) if drag else 0.036 * q
        if drag and distance < 0.0005:
            continue
        dt = age - start
        if dt < 0:
            continue
        sx = CHALK + (SLIP * ease(start, SLIDE - CONTACT, STOP - CONTACT) if drag else 0.002)
        speed = 0.38 + h * 0.82
        dt = min(dt, 2 * speed / 9.81)
        px = sx + dt * (u - 0.57) * 0.86
        py = LANE + (v - 0.5) * (0.154 + dt * 0.88)
        pz = 0.001 + speed * dt - 4.905 * dt * dt
        r = (0.0005 + 0.0024 * m) * (0.71 + 0.29 * exp(-7 * dt))
        parts.append(ball((px, py, pz), (r, r, r * (0.5 if pz < 0.002 else 1)), "fff8df", M.MATTE, n=6))
    return parts
