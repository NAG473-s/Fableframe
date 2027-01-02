# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""The two farm wagons, their rolling gear and tied loads of wheat."""

from functools import lru_cache
from math import cos, degrees, exp, pi, sin, sqrt, tau

import numpy as np

from fableframe import Material as M
from fableframe import merge
from fableframe.animation import curve, ease
from fableframe.geometry import ball, hoop, normalize, rgb, rings, surface, transform, tube, tubes, xyz

from .joinery import (
    BRASS,
    DARK,
    GOLD,
    HIDE,
    INK,
    MAHOGANY,
    PALE,
    TEAMS,
    block,
    bunch,
    crest,
    strand_color,
)
from .ponies import HITCH, pony

RADIUS = 0.436
BED = 0.819
ROW = 0.692
EAVE = 1.53
OPENING = 1.664
GATE_FACE = -0.629
CONTACT = 19 + 4 / 24
STRAW = ("b96220", "dc7d15", "ed941c", "fab82b", "ffc745", "ffdb64", "ffeb96")
WOOD = ("a74b29", "ca6034", "c75429", "f19645", "ffa747")
TWINE = "904529"
TOP = (1.66, 1.161, 0.721)
CROWN_FACE = -0.909
CATCH = CROWN_FACE - TOP[0] * 0.5
SPEED = 2.97


def clearance(y):
    """Height of the bottom edge of the stone barrel at road coordinate y."""
    return EAVE + sqrt(max(0, OPENING**2 - y**2)) if abs(y) < OPENING else 0.0


def cargo(k):
    """Full bale dimensions, from the bottom layer upward."""
    if k:
        return [(2.109, 1.61, 0.736), (2.03, 1.553, 0.731), (1.932, 1.432, 0.717), TOP]
    return [(2.12, 1.625, 0.794), (2.172, 1.794, 0.822)]


def bed_level(k, i):
    return BED + i * (ROW if k else 0.753)


def wheel_angle(distance):
    # A material point on the lower rim has zero world velocity.
    return degrees(distance / RADIUS)


@lru_cache(maxsize=2)
def wheel(k):
    wheel_parts = []
    for r, w, tint, mat in [
        (0.361, 0.065, MAHOGANY, M.LEATHER),
        (0.407, 0.029, "42323a", M.METAL),
        (0.351, 0.046, WOOD[3], M.LEATHER),
        (0.308, 0.012, BRASS, M.METAL),
    ]:
        wheel_parts.append(
            hoop((0, -0.021 if tint == WOOD[3] else 0, 0), r, w, tint, mat, (90, 0, 0), 48, 9)
        )
    for r, y, w, tint in [
        (0.386, -0.042, 0.009, BRASS),
        (0.358, -0.069, 0.016, DARK[k]),
        (0.35, -0.087, 0.007, GOLD),
    ]:
        wheel_parts.append(hoop((0, y, 0), r, w, tint, M.METAL, (90, 0, 0), 39, 6))
    for i in range(10):
        a = i * tau / 10
        x, z = sin(a), cos(a)
        wheel_parts.append(
            tube(
                [
                    (0.051 * x, 0, 0.051 * z),
                    (0.132 * x, 0, 0.132 * z),
                    (0.278 * x, 0, 0.278 * z),
                    (0.337 * x, 0, 0.337 * z),
                ],
                [0.044, 0.034, 0.023, 0.041],
                WOOD[2 + i % 2],
                M.LEATHER,
                8,
                up=(0, 1, 0),
            )
        )
        wheel_parts.append(ball((0.356 * x, -0.094, 0.356 * z), (0.016, 0.01, 0.016), GOLD, M.METAL, 9))
    wheel_parts.extend(
        [
            rings(
                [
                    (-0.102, 0.003, 0.003),
                    (-0.088, 0.103, 0.103),
                    (0.067, 0.119, 0.119),
                    (0.114, 0.095, 0.095),
                    (0.142, 0.0001, 0.0001),
                ],
                DARK[k],
                M.LEATHER,
                28,
            ).place(rot=(90, 0, 0)),
            hoop((0, -0.101, 0), 0.089, 0.018, BRASS, M.METAL, (90, 0, 0), 32, 8),
            ball((0, -0.126, 0), (0.076, 0.044, 0.076), GOLD, M.METAL, 19),
            ball((0, -0.165, 0), (0.037, 0.013, 0.037), TEAMS[k], M.GEM, 12),
        ]
    )
    return merge(wheel_parts)


@lru_cache(maxsize=2)
def badge(k):
    parts = [
        ball((0, 0, 0), (0.309, 0.047, 0.317), HIDE, M.LEATHER, 30),
        hoop((0, -0.031, 0), 0.284, 0.026, GOLD, M.METAL, (90, 0, 0), 36, 10),
        ball((0, -0.042, 0), (0.272, 0.035, 0.272), TEAMS[k], M.FABRIC, 30),
    ]
    # Physical lettering, sized to be legible during the side-on comparison.
    if not k:
        strokes = [
            [(-0.128, -0.137), (-0.017, 0.142), (0.019, 0.142), (0.126, -0.137)],
            [(-0.071, -0.042), (0.078, -0.042)],
        ]
    else:
        strokes = [
            [(-0.083, -0.142), (-0.083, 0.142)],
            [
                (-0.083, 0.14),
                (0.023, 0.14),
                (0.074, 0.124),
                (0.091, 0.078),
                (0.072, 0.029),
                (0.031, 0.01),
                (-0.08, 0.01),
            ],
            [
                (-0.074, 0.01),
                (0.043, 0.01),
                (0.092, -0.008),
                (0.111, -0.066),
                (0.084, -0.116),
                (0.032, -0.141),
                (-0.083, -0.141),
            ],
        ]
    for chain in strokes:
        path = [(x, -0.078, z) for x, z in chain]
        parts.append(tube(path, 0.033, "fff4cf", M.MATTE, 10, up=(0, 1, 0)))
        for p in [*path] if not k else [path[0], path[-1]]:
            parts.append(ball(p, 0.033, "fff4cf", M.MATTE, 11))
    return merge(parts)


@lru_cache(maxsize=2)
def chassis(k):
    parts = [
        block((0, 0, 0.747), (2.37, 1.682, 0.157), MAHOGANY, M.LEATHER),
        block((0, 0, 0.584), (1.978, 1.245, 0.23), "582330", M.LEATHER),
    ]
    studs = []
    for s in (-1, 1):
        parts += [
            tube([(0.76 * s, -0.955, RADIUS), (0.76 * s, 0.955, RADIUS)], 0.081, INK, M.METAL, 13),
            block((0, s * 0.724, 0.626), (2.33, 0.16, 0.13), WOOD[1], M.LEATHER),
            block((0, s * 0.832, 0.775), (2.39, 0.068, 0.107), DARK[k], M.LEATHER),
            # Front and rear gates
            *[
                block(
                    (s * 1.164, 0, 0.875 + i * 0.166),
                    (0.088, 1.81, 0.165),
                    WOOD[1 + i % 3],
                    M.LEATHER,
                    0.012,
                )
                for i in range(3)
            ],
            block((s * 1.168, 0, 1.35), (0.116, 1.932, 0.091), TEAMS[k], M.LEATHER),
            badge(k).place((s * 1.218, 0, 1.101), (0, 0, s * 90), 0.82),
            # Tongue and articulated draw-bar
            tube(
                [
                    (0.87, s * 0.54, 0.72),
                    (1.477, s * 0.532, 0.79),
                    (HITCH - 0.22, s * 0.482, 0.916),
                    (HITCH + 0.326, s * 0.468, 0.992),
                ],
                [0.062, 0.056, 0.043, 0.039],
                MAHOGANY,
                M.LEATHER,
                12,
            ),
            ball((HITCH + 0.326, s * 0.467, 0.993), 0.066, BRASS, M.METAL, 14),
            block((0, s * 0.874, 0.975), (2.346, 0.098, 0.159), WOOD[1], M.LEATHER, 0.018),
            block((0, s * 0.9, 1.134), (2.347, 0.088, 0.163), WOOD[2], M.LEATHER, 0.017),
            block((0, s * 0.921, 1.286), (2.421, 0.103, 0.178), TEAMS[k], M.FABRIC, 0.019),
            block((0, s * 0.921, 1.386), (2.468, 0.131, 0.054), GOLD, M.METAL, 0.013),
            block((0, s * 0.959, 1.219), (2.393, 0.033, 0.027), PALE[k], M.FABRIC, 0.008),
            badge(k).place((0, s * 1.039, 1.183), (0, 0, 90 + s * 90)),
        ]
        for j in (-1, 1):
            parts += [
                crest(
                    (j * 0.65, s * 0.983, 1.308), 0.072, 0.026, GOLD, M.METAL, 4, (0, 0, 90 + s * 90)
                ),
                crest(
                    (j * 0.466, s * 0.983, 1.308), 0.041, 0.016, GOLD, M.METAL, 4, (0, 0, 90 + s * 90)
                ),
                block(
                    (j * 1.044, s * 0.952, 1.105),
                    (0.109, 0.13, 0.694),
                    MAHOGANY,
                    M.LEATHER,
                    0.018,
                    (-s * 5, 0, 0),
                ),
                block((j * 1.044, s * 0.978, 1.436), (0.128, 0.152, 0.073), BRASS, M.METAL, 0.017),
                block((j * 1.041, s * 0.925, 0.884), (0.138, 0.142, 0.118), DARK[k], M.METAL, 0.016),
            ]
            for z in (0.891, 1.121, 1.307):
                studs.append((j * 1.044, s * (1.025 + (z - 1.11) * 0.09), z))
    parts.append(bunch(studs, (0.025, 0.016, 0.025), [GOLD] * len(studs), M.METAL, 9))
    return merge(parts)


def fiber(pts, sizes, colors, mat=M.MATTE, n=4):
    return tubes(np.array(pts), np.array(sizes), strand_color(colors), mat, n=n, up=(0, 0, 1))


def bale_skin(size, seed):
    """Press straw into a soft rectangular bundle. Keep some loft at the edges."""
    rng = np.random.default_rng(seed)
    x, y, z = np.array(size) * 0.5

    def profile(u):
        return np.maximum(0.001, 1 - np.minimum(abs(u), 1) ** 4) ** 0.273

    def bend(v):
        return np.sign(v) * abs(v) ** 0.504

    def waist(u):
        return 1 - 0.059 * np.exp(-(((abs(u) - 0.56) / 0.066) ** 2))

    a = np.linspace(0, tau, 71)
    u = np.linspace(-1, 1, 39)[:, None]
    r = waist(u) * profile(u) * (1 + 0.018 * np.sin(21 * a + u * 5) + 0.013 * np.sin(11 * a + 11 * u))
    ca, sa = bend(np.cos(a)), bend(np.sin(a))
    pts = xyz(u * x, -r * y * ca, r * z * sa)
    col = (
        rgb(STRAW[2])
        + (rgb(STRAW[5]) - rgb(STRAW[2]))
        * (0.5 + 0.22 * sa + 0.27 * np.sin(a * 50 + u * 7))[:, :, None]
    )
    col *= rng.uniform(0.72, 1.14, (*pts.shape[:-1], 1))
    parts = [surface(pts, col, M.STRAW, closed=True)]
    # Long ribbons in the direction of compression, across top and outer faces.
    count = 375
    u0 = rng.uniform(-1.04, 0.836, (count, 1))
    u1 = u0 + rng.uniform(0.092, 0.743, (count, 1))
    u = np.linspace(u0, np.minimum(u1, 1.067), 5, axis=1)[:, :, 0]
    a = rng.uniform(-0.855, pi + 0.855, (count, 1)) + u * rng.uniform(-0.28, 0.31, (count, 1))
    a += rng.uniform(-0.016, 0.016, a.shape)
    r = waist(u) * profile(np.clip(u, -0.953, 0.953)) * rng.uniform(1.002, 1.058, (count, 1))
    p = xyz(u * x, -r * y * bend(np.cos(a)), r * z * bend(np.sin(a)))
    width = rng.uniform(0.007, 0.019, (count, 1)) * [0.104, 1, 1.183, 0.924, 0.074]
    parts.append(fiber(p, width, rng.choice(STRAW[1:], count), M.LEAF, n=3))
    # Broken ends and loose straw protrude from both ends of each bale.
    for s in (-1, 1):
        count = 176
        a = rng.uniform(0, tau, (count, 1))
        m = rng.uniform(0.192, 0.947, (count, 1)) ** 0.807
        h = rng.uniform(-0.052, 0.058, (count, 1))
        y0 = y * m * bend(np.cos(a))
        z0 = z * m * bend(np.sin(a))
        xx = profile(m) * x + h
        p = xyz(
            s * xx * [0.751, 0.986, 1.05],
            y0 + rng.uniform(-0.098, 0.097, (count, 1)) * [-1, 0, 1],
            z0 + rng.uniform(-0.093, 0.096, (count, 1)) * [-1, 0, 1],
        )
        width = rng.uniform(0.008, 0.021, (count, 1)) * [1, 0.887, 0.061]
        parts.append(fiber(p, width, rng.choice(STRAW, count), M.LEAF, n=4))
    # A two-colour braid runs in the grooves. Its silhouette remains readable
    # after downsampling to a phone screen.
    a = np.linspace(0, tau, 153)
    ca, sa = bend(np.cos(a)), bend(np.sin(a))
    r = profile(0.56) * 0.995
    for s in (-1, 1):
        for j in range(2):
            wave = 37 * a + j * pi
            b = r + 0.021 * np.cos(wave)
            points = xyz(x * 0.56 * s + 0.012 * np.sin(wave), -y * b * ca, z * b * sa)
            parts.append(tube(points, 0.019, ("a65824", "f9b051")[j], M.LEATHER, 6, up=(1, 0, 0)))
    return merge(parts)


@lru_cache(maxsize=6)
def bale(k, index):
    return bale_skin(cargo(k)[index], 486 + k * 48 + index)


@lru_cache(maxsize=2)
def flyaway(k):
    rng = np.random.default_rng(4118 + k)
    paths = []
    scales = []
    colors = []
    # Sprays of wheat tied into the sheaves. Turn lit kernels toward the sky.
    ears = []
    for i in range(39):
        side = (-1) ** i
        x, y, z = np.array(cargo(k)[-1]) * 0.5
        a = rng.uniform(-0.859, 0.859)
        start = np.array((x * a, side * y * 0.706, z * 0.372))
        end = start + np.array(
            (rng.uniform(-0.269, 0.269), side * rng.uniform(0.043, 0.245), rng.uniform(0.175, 0.457))
        )
        d = normalize(end - start)
        p = end + 0.108 * d
        mid = (start + end) * 0.5 + [0, 0, 0.044]
        paths.append([start, mid, end, p])
        scales.append([0.01, 0.009, 0.005, 0.0001])
        colors.append(STRAW[3 + i % 3])
        if i % 2 == 0:
            ears.append([end, p])
    p = np.asarray(ears)
    return merge(
        [
            fiber(paths, scales, colors, M.LEAF, 4),
            tubes(
                np.linspace(p[:, 0], p[:, 1], 4, axis=1),
                [0.004, 0.025, 0.02, 0.0001],
                "f5ae32",
                M.LEAF,
                n=5,
            ),
        ]
    )


def caught_hay(mesh, x):
    """Compress individual fibers against the inset stone and the boss of its seal.

    The weight underneath can carry on a little. Only the strands that actually
    reach the stone are displaced, leaving a soft join at the edge of contact.
    """
    p = mesh.vertices
    z = p[:, 2]
    y = p[:, 1]
    near = np.maximum(np.abs(y) - 0.282, 0)
    radial = np.sqrt(y * y + (z - 3.526) ** 2)
    boss = np.clip((0.284 - radial) / 0.19, 0, 1)
    wall = np.minimum(0.014, np.maximum(0, (z - 3.179) * 0.289))
    face = GATE_FACE - wall - 0.166 * np.clip(1 - 9 * near, 0, 1) - 0.192 * boss
    d = np.maximum(0, p[:, 0] + x - face)
    d *= np.clip((z - 3.151) * 16, 0, 1)
    p[:, 0] -= d
    p[:, 2] += d * 0.19
    return mesh


def wagon(k, t, distance, stopped=False):
    """Move the axle independently of the payload. On impact only the top
    bundle catches. The bed slides under it and the springs rebound."""
    parts = []
    angle = wheel_angle(distance)
    for s in (-1, 1):
        for a in (-1, 1):
            parts.append(
                wheel(k).place((a * 0.76, s * 0.938, RADIUS), (0, -s * angle, 0 if s < 0 else 180))
            )
    dt = t - CONTACT
    amount = ease(dt, 0, 0.27) if stopped else 0
    jolt = sin(21 * max(0, dt)) * exp(-5 * max(0, dt)) if stopped else 0
    running = 1 - amount
    bob = running * (0.014 * sin(distance * 8.15) + 0.006 * sin(distance * 16.315))
    m = transform(
        (0, 0, bob - 0.094 * jolt),
        (
            running * 0.375 * sin(distance * 6.782),
            running * 0.54 * sin(distance * 8.15 - 0.071) + 5.65 * jolt,
            0,
        ),
    )
    parts.append(chassis(k).moved(m))
    for i, dims in enumerate(cargo(k)):
        # Small, progressively delayed sway of the upper layers.
        h = bed_level(k, i) + 0.5 * dims[2]
        offset = 0.026 * sin(7 * distance - 0.3 * i) * running
        roll = 0.81 * sin(5.1 * distance - 0.19 * i) * running
        at = (0.003 + i * offset * 0.357, 0, h)
        pose = m @ transform(at, (roll * (i + 0.1), 0.027 + roll * 0.21, offset * 12))
        top = i == len(cargo(k)) - 1
        if top and stopped and dt >= 0:
            # Front of the snagged bale stays on the stone face.
            lag = CATCH - distance
            fall = curve(dt, (0, 0), (0.163, -0.09), (0.455, -0.036), (0.71, -0.069), (0.884, -0.051))
            tilt = curve(dt, (0, 0), (0.195, -12), (0.42, -3), (0.72, -8), (1.24, -6.1))
            pose = transform((lag - 0.016, 0, h + fall), (jolt * 4, tilt, 0.45 * jolt))
        bundle = bale(k, i).moved(pose)
        if top:
            straw = flyaway(k).moved(pose)
            if stopped:
                bundle = caught_hay(bundle, distance)
                straw = caught_hay(straw, distance)
            parts.append(straw)
        parts.append(bundle)
    return merge(parts)


def progress(t):
    """B's wheels coast while its upper bale stays behind."""
    if t < CONTACT:
        return CATCH + SPEED * (t - CONTACT)
    return CATCH + curve(
        t - CONTACT,
        (0, 0),
        (0.084, 0.173),
        (0.178, 0.26),
        (0.364, 0.174),
        (0.54, 0.205),
        (0.736, 0.192),
        (0.88, 0.193),
    )


def team(k, t, x, stopped=False, driver=True, load=True):
    """Pony and wagon in road coordinates. The axle midpoint is x."""
    dt = t - CONTACT
    drive = 1 - ease(dt, -0.022, 0.214) if stopped else 1.0
    shock = (
        curve(dt, (0, 0), (0.128, 1.13), (0.392, 0.423), (0.683, 0.143), (1.24, 0.088))
        if stopped
        else 0.0
    )
    lookback = ease(dt, 0.347, 0.797) if stopped else 0.0
    parts = []
    if driver:
        parts.append(pony(k, t, x, drive, shock, lookback).place((HITCH, 0, 0)))
    if load:
        parts.append(wagon(k, t, x, stopped))
    return merge(parts).place((x, 0, 0))
