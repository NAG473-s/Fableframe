# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Pip and Maple. Small draft ponies with a distance-driven diagonal trot.

In rig space the ponies face -Y. Their gait, wheel rotation and progress along
the road share one distance coordinate so the camera can change speed freely.
"""

from functools import lru_cache
from math import cos, pi, sin, sqrt, tau

import numpy as np

from fableframe import Material as M
from fableframe import merge
from fableframe.animation import blink, curve, ease
from fableframe.geometry import (
    ball,
    hoop,
    normalize,
    rgb,
    rings,
    spline,
    surface,
    transform,
    tube,
    xyz,
)

from .joinery import BRASS, DARK, GOLD, HIDE, INK, PALE, TEAMS, crest, strand_color

# Two distinct silhouettes and coats. Each palette goes from dark chestnut to
# gold. The forelock, tail and mane share their own dark/light strand palette.
COAT = ("bc5630", "ffe3b4")
CHEST = ("e87b46", "fff0d4")
SOCK = ("ffe2af", "ca7746")
NOSE = ("ffd39d", "ffbd99")
BLUSH = ("be6351", "f38373")
HAIR = (
    ("361b27", "562332", "70303a", "8d3c36", "a65439"),
    ("882929", "b23d28", "dc5923", "f6862b", "ffbe57"),
)
IRIS = ("389db4", "5aa891")
STRIDE = 2.03
HITCH = 2.63
HEEL = 0.142


@lru_cache(maxsize=2)
def skull(k):
    # A single surface runs from jaw through poll, including the white blaze.
    section = spline(
        [
            (-0.395, 0.015, 0.013, 0.008, 0.03),
            (-0.342, 0.221, 0.245, -0.03, 0.095),
            (-0.204, 0.36, 0.359, -0.03, 0.112),
            (-0.113, 0.4, 0.396, -0.026, 0.105),
            (0.024, 0.392, 0.401, -0.016, 0.1),
            (0.145, 0.387, 0.373, 0.002, 0.115),
            (0.279, 0.348, 0.316, 0.025, 0.146),
            (0.391, 0.217, 0.209, 0.039, 0.123),
            (0.436, 0.082, 0.08, 0.048, 0.066),
            (0.442, 0.003, 0.003, 0.05, 0.024),
        ],
        44,
    )
    z, w, d, o, blaze_width = section.T[:, :, None]
    a = np.linspace(-pi, pi, 101)[None, :]
    x = np.sin(a) * w
    p = xyz(x, -np.cos(a) * d + o, z)
    blaze = np.clip(
        (blaze_width - abs(x + 0.014 * np.sin(15 * z) + 0.011) + 0.004 * np.cos(z * 95) + 0.006)
        / 0.012,
        0,
        1,
    ) * (np.cos(a) > 0.1)
    pigment = rgb(COAT[k]) * (1 + 0.32 * z[..., None])
    color = pigment + (rgb("fff2d6") - pigment) * blaze[..., None]
    base = [surface(p, color, M.SKIN, closed=True)]
    # Downturned muzzle taper, chin and a separate bottom lip
    base += [
        ball((0, -0.382, -0.172), (0.28, 0.225, 0.225), cream(k), M.SKIN, n=40, rot=(16, 0, 0)),
        ball((0, -0.406, -0.321), (0.232, 0.173, 0.142), NOSE[k], M.SKIN, n=36),
        ball((0, -0.465, -0.225), (0.304, 0.215, 0.178), NOSE[k], M.SKIN, n=44, power=0.91),
        tube(
            [
                (-0.262, -0.536, -0.287),
                (-0.208, -0.595, -0.336),
                (-0.103, -0.618, -0.357),
                (0, -0.626, -0.36),
                (0.103, -0.618, -0.357),
                (0.208, -0.595, -0.336),
                (0.262, -0.536, -0.287),
            ],
            [0.002, 0.012, 0.014, 0.014, 0.014, 0.012, 0.002],
            "652236",
            M.LEATHER,
            9,
            21,
        ),
    ]
    for s in (-1, 1):
        base += [
            ball(
                (s * 0.167, -0.647, -0.196),
                (0.068, 0.016, 0.051),
                BLUSH[k],
                M.SKIN,
                24,
                (-10, 0, s * 27),
            ),
            ball(
                (s * 0.171, -0.658, -0.194),
                (0.05, 0.009, 0.038),
                "5a2930",
                M.LEATHER,
                20,
                (-10, s * 16, s * 24),
            ),
            ball((s * 0.251, -0.549, -0.308), (0.013, 0.009, 0.012), "622230", M.LEATHER, 14),
            # cheek freckles
            *[
                ball((s * x, y, z), size, BLUSH[k], M.SKIN, 10)
                for x, y, z, size in [
                    (0.336, -0.238, -0.107, 0.018),
                    (0.325, -0.255, -0.137, 0.013),
                    (0.347, -0.221, -0.152, 0.012),
                ]
            ],
            # Halter that passes behind the eye and the bit ring.
            tube(
                [
                    (s * 0.224, -0.425, -0.268),
                    (s * 0.356, -0.209, -0.214),
                    (s * 0.398, -0.049, -0.13),
                    (s * 0.371, 0.108, 0.11),
                    (s * 0.272, 0.175, 0.287),
                ],
                [0.019, 0.031, 0.034, 0.027, 0.02],
                HIDE,
                M.LEATHER,
                10,
                16,
            ),
            tube(
                [
                    (s * 0.221, -0.408, -0.234),
                    (s * 0.362, -0.206, -0.184),
                    (s * 0.395, -0.05, -0.092),
                    (s * 0.37, 0.08, 0.113),
                    (s * 0.272, 0.145, 0.287),
                ],
                0.007,
                BRASS,
                M.METAL,
                7,
                16,
            ),
            hoop((s * 0.374, -0.209, -0.193), 0.059, 0.012, GOLD, M.METAL, (0, 90, 0), 24, 8),
            ball((s * 0.381, -0.2, -0.186), (0.015, 0.039, 0.039), TEAMS[k], M.GEM, 16),
        ]
    return merge(base)


def cream(k):
    return ("ffe8c7", "fff2db")[k]


@lru_cache(maxsize=4)
def ear(k, s):
    return merge(
        [
            rings(
                [
                    (0, 0.045, 0.04),
                    (0.081, 0.102, 0.069),
                    (0.163, 0.088, 0.055),
                    (0.24, 0.055, 0.039),
                    (0.301, 0.024, 0.021),
                    (0.312, 0.004, 0.004),
                ],
                COAT[k],
                M.SKIN,
                26,
            ),
            ball((0, -0.044, 0.147), (0.062, 0.025, 0.117), BLUSH[k], M.SKIN, 20, (8, 0, 0)),
            ball((0, -0.062, 0.121), (0.038, 0.013, 0.068), "913430", M.SKIN, 18, (8, 0, 0)),
            hoop((s * 0.062, -0.035, 0.051), 0.043, 0.009, BRASS, M.METAL, (86, 0, 0), 21, 6),
        ]
    )


def eye(k, s, openness, yaw, look, worry):
    # A convex window with independent iris motion and deforming lid margins.
    a = np.linspace(-1, 1, 29)[None, :]
    v = np.linspace(-1, 1, 14)[:, None]
    top = 0.141 * openness
    bottom = 0.116 * openness
    b = np.sqrt(np.maximum(0, 1 - a * a))
    x = 0.119 * a
    z = (0.5 * (top - bottom) + 0.5 * (top + bottom) * v) * b + 0.011 * s * a
    y = -0.067 + 0.043 * (x / 0.119) ** 2 + 0.046 * (z / 0.144) ** 2
    win = xyz(x, y, z)
    uv = np.empty((*y.shape, 2))
    uv[..., 0] = (x + 0.026 * s - yaw * 0.043) / 0.093
    uv[..., 1] = (z - 0.01 - 0.044 * look) / 0.105
    parts = []
    if openness > 0.04:
        parts.append(surface(win, IRIS[k], M.EYE, uv=uv))
    lid = win[-1].copy()
    lid[:, 1] -= 0.004
    parts += [
        tube(lid, 0.004 + 0.011 * b[0], INK, M.LEATHER, 8, up=(0, -1, 0)),
        tube(win[0], 0.001 + 0.006 * b[0], HAIR[k][1], M.SKIN, 6, up=(0, -1, 0)),
        tube(
            [
                (-s * 0.102, -0.007, 0.142 + 0.081 * worry),
                (-s * 0.056, -0.006, 0.183 + 0.057 * worry),
                (s * 0.039, 0.013, 0.19 + 0.02 * worry),
                (s * 0.102, 0.036, 0.163 - 0.008 * worry),
            ],
            [0.004, 0.024, 0.019, 0.002],
            HAIR[k][0],
            M.HAIR,
            10,
            13,
            up=(0, -1, 0),
        ),
    ]
    return merge(parts).place((s * 0.27, -0.281, 0.033), (0, s * 1, s * 45))


@lru_cache(maxsize=2)
def forelock(k):
    # Individual locks, with a second layer over the tip of each curl.
    locks = []
    rng = np.random.default_rng(42)
    for i, x in enumerate(np.linspace(-0.274, 0.278, 8)):
        r = 1 - (x / 0.435) ** 2
        sign = (-1 if i < 2 else 1) * (1 if not k else -1)
        p = np.array(
            [
                (x * 0.4, 0.195, 0.311),
                (x * 0.65, 0.033, 0.441 - 0.086 * x),
                (x * 0.68 - 0.038, -0.172, 0.442 - 0.094 * x),
                (x, -0.334 * r, 0.333 + 0.055 * (1 - r)),
                (x + 0.055 * sign, -0.381 * r, 0.26 + rng.uniform(-0.031, 0.059)),
                (x + 0.112 * sign, -0.332 * r, 0.238 + rng.uniform(-0.039, 0.061)),
            ]
        )
        if i in (0, 7):
            p[3:, 1] += 0.112
            p[3:, 0] += 0.049 * np.sign(x)
        widths = np.array([0.031, 0.118, 0.119, 0.099, 0.049, 0.001]) * sqrt(r)
        locks.append(tube(p, widths, HAIR[k][1 + i % 3], M.HAIR, 14, 20, up=(1, 0, 0)))
        for j in range(3):
            dst = p.copy()
            dst[:, 0] += (j - 1) * widths * 0.52
            dst[1:3, 2] += widths[1:3] * 0.77
            dst[2:5, 1] -= widths[2:5] * 0.73
            locks.append(
                tube(dst, widths * (0.154 if j == 1 else 0.27), HAIR[k][1 + (i + j) % 4], M.HAIR, 6, 16)
            )
    return merge(locks)


def head(k, t, phase, panic, lookback):
    b = blink(
        t,
        *(
            [2.4, 4.24, 6.23, 11.67, 13.87, 16.05, 18.05, 19.264, 20.36, 22.64]
            if k
            else [2.786, 4.97, 7, 11.95, 13.5, 15.145, 16.34]
        ),
        duration=0.163,
    )
    gaze = curve(
        t,
        (0, 0),
        (2.3, 0.15),
        (2.49, -0.58),
        (3.36, -0.58),
        (3.47, 0),
        (11.4, 0),
        (12.21, -0.51),
        (13, -0.51),
        (13.14, 0.04),
        (17, 0.05),
        (17.59, -0.41),
        (18.3, -0.41),
        (18.5, 0),
        (19.41, 0),
        (19.51, -0.82),
        (22, -0.92),
    )
    look = 0.11 * cos(phase) + 0.63 * lookback + 0.15 * panic
    eyes = (1 - b) * (1 + 0.115 * panic)
    parts = [skull(k), forelock(k).place((0, 0.003, 0.005), (3.4 * cos(2 * phase) + 9 * panic, 0, 0))]
    for s in (-1, 1):
        parts.extend(
            [
                eye(k, s, eyes, gaze, look, 0.8 * panic + 0.53 * lookback + 0.09 * sin(t * 4 + s)),
                ear(k, s).place(
                    (s * 0.247, 0.108, 0.334),
                    (
                        -10 + 8 * sin(t * 3.35 + s) - 26 * lookback + 20 * panic,
                        s
                        * (
                            17
                            + 5 * sin(phase + s)
                            + 13 * blink(t, 3.8, 12.68, 16.27, 19.41, duration=0.5)
                        ),
                        s * 14,
                    ),
                    scale=(1.03, 1.04, 1.41),
                ),
            ]
        )
    return merge(parts)


@lru_cache(maxsize=2)
def torso(k):
    # Local zero is the belly's centre. The shoulder, barrel and croup share
    # one silhouette. A collar, traces and a breastplate keep the shafts low.
    sec = spline(
        [
            (-0.836, 0.009, 0.009, 0.021),
            (-0.78, 0.208, 0.228, 0.003),
            (-0.61, 0.327, 0.357, 0.003),
            (-0.402, 0.348, 0.389, 0),
            (-0.2, 0.338, 0.351, -0.055),
            (0.018, 0.366, 0.369, -0.088),
            (0.268, 0.391, 0.404, -0.054),
            (0.465, 0.377, 0.409, -0.008),
            (0.668, 0.298, 0.344, 0.014),
            (0.791, 0.167, 0.196, 0.034),
            (0.824, 0.005, 0.006, 0.056),
        ],
        46,
    )
    y, w, d, z = sec.T[:, :, None]
    a = np.linspace(0, tau, 43)[None, :]
    pos = xyz(np.sin(a) * w, y, np.cos(a) * d + z)
    color = rgb(COAT[k]) + np.clip(-(np.cos(a) ** 3), 0, 1)[..., None] * (rgb(CHEST[k]) - rgb(COAT[k]))
    parts = [surface(pos, color, M.SKIN, closed=True)]
    # Saddle pad with embroidered trim.
    for width, extra, tint in [
        (0.287, 0.022, DARK[k]),
        (0.247, 0.034, PALE[k]),
        (0.23, 0.044, TEAMS[k]),
    ]:
        v = np.linspace(-width, width, 9)[:, None] + 0.025
        u = np.linspace(-2.01, 2.01, 31)
        size = 0.373 + extra + 0.113 * v
        p = xyz(size * np.sin(u), v, (size + 0.014) * np.cos(u) - 0.071 + 0.098 * v)
        parts.append(surface(p, tint, M.FABRIC))
    for s in (-1, 1):
        parts += [
            ball((s * 0.193, -0.475, -0.057), (0.212, 0.275, 0.293), COAT[k], M.SKIN, 26, (-15, 0, 0)),
            ball((s * 0.194, 0.473, -0.075), (0.221, 0.307, 0.341), COAT[k], M.SKIN, 26, (-15, 0, 0)),
            tube(
                [
                    (s * 0.065, 0.353, 0.331),
                    (s * 0.302, 0.346, 0.205),
                    (s * 0.406, 0.354, 0.015),
                    (s * 0.388, 0.28, -0.183),
                    (s * 0.305, 0.275, -0.329),
                    (s * 0.096, 0.28, -0.436),
                ],
                0.041,
                HIDE,
                M.LEATHER,
                9,
                16,
            ),
            tube(
                [
                    (s * 0.366, -0.486, 0.019),
                    (s * 0.43, -0.14, -0.098),
                    (s * 0.43, 0.21, -0.117),
                    (s * 0.429, 0.523, -0.133),
                    (s * 0.362, 0.721, -0.15),
                ],
                0.038,
                HIDE,
                M.LEATHER,
                10,
                14,
            ),
            hoop((s * 0.424, -0.349, -0.065), 0.078, 0.014, BRASS, M.METAL, (0, 90, 0), 24, 8),
            ball((s * 0.421, -0.335, -0.064), (0.026, 0.054, 0.054), GOLD, M.METAL, 16),
            crest((s * 0.435, 0.019, 0.016), 0.108, 0.045, PALE[k], M.FABRIC, 4, (0, 0, s * 90)),
        ]
    return merge(parts)


@lru_cache(maxsize=2)
def neck(k):
    base = [
        rings(
            [
                (-0.299, 0.148, 0.194, 0.073),
                (-0.199, 0.295, 0.33, 0.06),
                (0.065, 0.322, 0.357, 0.048),
                (0.239, 0.298, 0.332, -0.016),
                (0.459, 0.267, 0.298, -0.151),
                (0.624, 0.244, 0.273, -0.197),
                (0.75, 0.21, 0.23, -0.19),
                (0.833, 0.075, 0.113, -0.211),
            ],
            COAT[k],
            M.SKIN,
            36,
        )
    ]
    for y, z, r, rad, tint, mat in [
        (0.015, 0.075, 0.38, 0.089, HIDE, M.LEATHER),
        (0.008, 0.126, 0.399, 0.053, TEAMS[k], M.FABRIC),
        (-0.025, 0.165, 0.387, 0.019, BRASS, M.METAL),
        (0.019, 0.081, 0.423, 0.012, GOLD, M.METAL),
    ]:
        base.append(hoop((0, y, z), (r, 0.392), rad, tint, mat, (39, 0, 0), 42, 11))
    base += [
        hoop((0, -0.366, -0.132), 0.128, 0.021, BRASS, M.METAL, (85, 0, 0), 32, 9),
        ball((0, -0.366, -0.126), (0.113, 0.041, 0.117), DARK[k], M.LEATHER, 24),
        ball((0, -0.394, -0.126), (0.103, 0.04, 0.103), TEAMS[k], M.GEM, 24),
        crest((0, -0.438, -0.127), 0.084, 0.032),
    ]
    # Scalloped mane follows the arc of the neck.
    rng = np.random.default_rng(4031)
    for i in range(7):
        z = 0.022 + i * 0.112
        y = 0.344 - 0.58 * z
        offset = rng.uniform(-0.041, 0.032)
        for s in (-1, 1):
            lock = [
                (0, y - 0.098, z + 0.028),
                (s * 0.079, y + 0.058, z + 0.095),
                (s * 0.174, y + 0.139, z + 0.045),
                (s * 0.219, y + 0.196, z - 0.045),
                (s * 0.17, y + 0.26, z - 0.068 + offset),
            ]
            base.append(
                tube(lock, [0.046, 0.134, 0.116, 0.067, 0.002], HAIR[k][1 + i % 3], M.HAIR, 10, 13)
            )
            fringe = np.array(lock)
            fringe[:, 0] += s * np.array([0, 0.086, 0.091, 0.058, 0.018])
            base.append(
                tube(fringe, [0.023, 0.055, 0.047, 0.03, 0.002], HAIR[k][2 + i % 3], M.HAIR, 7, 10)
            )
    return merge(base)


@lru_cache(maxsize=2)
def brush(k):
    rng = np.random.default_rng(500)
    parts = []
    for i in range(18):
        x = rng.uniform(-0.119, 0.119)
        y = rng.uniform(-0.12, 0.11)
        path = [
            (0, -0.04, 0),
            (x * 0.43, 0.16 + y * 0.41, 0.055),
            (x, 0.296 + y, -0.087),
            (x * 1.07, 0.364 + y * 1.14, -0.293),
            (x * 0.72, 0.417 + y, -0.494),
            (x * 0.8, 0.58 + y, -0.534 + rng.uniform(-0.083, 0.113)),
        ]
        parts.append(
            tube(path, [0.044, 0.075, 0.083, 0.086, 0.061, 0.002], HAIR[k][(i % 5)], M.HAIR, 9, 15)
        )
    parts.extend(
        [
            hoop((0, 0.177, 0.024), (0.127, 0.12), 0.026, TEAMS[k], M.FABRIC, (67, 0, 0), 24, 8),
            hoop((0, 0.189, 0.018), (0.13, 0.12), 0.012, BRASS, M.METAL, (67, 0, 0), 24, 7),
        ]
    )
    return merge(parts)


@lru_cache(maxsize=2)
def shoe(k):
    return merge(
        [
            rings(
                [
                    (-0.006, 0.002, 0.003, -0.02),
                    (-0.006, 0.097, 0.132, -0.02),
                    (0.018, 0.106, 0.14, -0.02),
                    (0.051, 0.109, 0.138, -0.019),
                    (0.103, 0.095, 0.117, -0.004),
                    (0.135, 0.076, 0.094, 0),
                    (0.138, 0.001, 0.001, 0),
                ],
                "422537",
                M.LEATHER,
                23,
                power=0.85,
            ),
            hoop((0, -0.019, 0.021), (0.106, 0.134), 0.009, "a06442", M.METAL, n=19, sides=6),
            ball((0, 0, 0.146), (0.116, 0.124, 0.082), SOCK[k], M.SKIN, 20),
        ]
    )


def hoof_pose(distance, front, side, drive=1):
    """Fixed world anchor in stance, zero vertical velocity at toe-off and impact."""
    phase = (distance / STRIDE + 0.5 * (front == (side == 1))) % 1
    stance = 0.412
    lift = rock = 0.0
    center = -0.484 if front else 0.457
    if phase < stance:
        y = (phase - 0.5 * stance) * STRIDE
    else:
        u = (phase - stance) / (1 - stance)
        lift = sin(pi * u) ** 2
        y = (phase - 0.5 * stance - ease(u, 0, 1)) * STRIDE
        rock = 39 * lift * sin(pi * (u + 0.19))
    return np.array(
        [side * 0.232, center + y * drive, 0.007 + (0.276 if front else 0.207) * lift * drive]
    ), rock * drive


def knee_position(socket, ankle, front):
    # Two equal-length links in the sagittal plane, with opposite flexion
    # for the carpal joint and rear hock. The thigh covers the stifle.
    vec = ankle - socket
    pole = np.array([0, vec[2], -vec[1]]) * (1 if front else -1)
    return (ankle + socket) * 0.5 + normalize(pole) * sqrt(max(0.001, 0.473**2 - (vec @ vec) * 0.25))


def leg(k, front, s, body, distance, drive):
    hoof, angle = hoof_pose(distance, front, s, drive)
    foot = transform(hoof, (angle, 0, 0))
    ankle = foot[:3, 3] + HEEL * foot[:3, 2]
    base = (body @ (s * 0.228, -0.49 if front else 0.464, -0.046, 1))[:3]
    knee = knee_position(base, ankle, front)
    up = np.linspace(base, knee, 6)
    down = np.linspace(knee, ankle, 6)
    if not front:
        up[2, 1] -= 0.114
        up[3, 1] -= 0.112
        up[4, 1] -= 0.048
    radius = (
        [0.135, 0.163, 0.154, 0.132, 0.093, 0.083]
        if front
        else [0.161, 0.179, 0.172, 0.143, 0.105, 0.08]
    )
    return [
        tube(up, radius, COAT[k], M.SKIN, 16, 10),
        ball(knee, (0.085, 0.095, 0.091), COAT[k], M.SKIN, 14),
        tube(
            down,
            [0.081, 0.077, 0.073, 0.075, 0.081, 0.096],
            strand_color([COAT[k], COAT[k], COAT[k], SOCK[k], SOCK[k], SOCK[k]])[:, None, :],
            M.SKIN,
            14,
        ),
        shoe(k).moved(foot),
    ]


def pony(k, t, distance, drive=1.0, shock=0.0, behind=0.0):
    """Rig origin is midway between the legs on the road."""
    phase = tau * (distance / STRIDE + 0.05)
    bounce = drive * 0.045 * cos(phase * 2) + 0.008 * sin(3.96 * t)
    body = transform(
        (0.014 * drive * sin(phase), 0.025 * shock, 1.067 + bounce - 0.074 * shock),
        (drive * 1.6 * sin(phase * 2) + 5 * shock, drive * 1.12 * cos(phase), 0),
    )
    parts = [torso(k).moved(body)]
    for s in (-1, 1):
        for front in (False, True):
            parts.extend(leg(k, front, s, body, distance, drive))
    # Secondary action lags the trot by one sixth of a cycle.
    tail = body @ transform(
        (0, 0.691, 0.154),
        (
            -9 + 8 * sin(phase * 2 - 0.94) * drive - 13 * shock,
            0,
            17 * drive * cos(phase) + 13 * sin(t * 3.1),
        ),
    )
    neck_pose = body @ transform(
        (0, -0.506, -0.011),
        (-5.3 + 3.1 * drive * sin(phase * 2 - 0.46) - 15 * shock, -12 * behind, -19 * behind),
    )
    nod = drive * (-2.6 + 3.41 * sin(phase * 2 - 0.81)) + 10.8 * shock - 12.6 * behind
    yaw = -0.94 + 2.7 * sin(t * 3.4) + 3.6 * drive * cos(phase)
    yaw += curve(
        t,
        (1.6, 0),
        (2.3, -13),
        (3.1, -13),
        (3.65, 0),
        (11.4, 0),
        (12.48, -18),
        (13.17, -14),
        (13.76, 0),
        (14.6, 0),
        (15.36, -11),
        (16.12, 0),
        (17.2, 0),
        (18.1, -15),
        (18.85, 0),
    )
    face = neck_pose @ transform(
        (-0.04 * behind, -0.311, 0.695 + 0.015 * drive * cos(phase * 2 - 0.43)),
        (nod, -4 * sin(t * 3.2) - 8 * behind, yaw - 78 * behind),
    )
    parts += [
        brush(k).moved(tail),
        neck(k).moved(neck_pose),
        head(k, t, phase, shock, behind).moved(face),
    ]
    return merge(parts).place(rot=(0, 0, 90))
