# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""An empty gorget, a royal mantle and two arms with distinct jobs."""

from dataclasses import dataclass
from functools import lru_cache
from math import cos, sin, tau

import numpy as np

from fableframe import Lamp, merge
from fableframe import Material as M
from fableframe.animation import curve, ease, track
from fableframe.effects import halos
from fableframe.geometry import (
    ball,
    gem,
    hoop,
    normalize,
    rgb,
    rings,
    surface,
    transform,
    tube,
    xyz,
)
from fableframe.skeleton import align

from . import eamon
from .beats import DAWN, KNEEL, SAFE
from .mare import mare, ride

PLATE = "253747"
STEEL = "78999f"
BRIGHT = "c1dfe2"
GUN = "243145"
LEATHER = "322339"
JET = "1c1826"
VELVET = "262c4b"
MOSS = "296052"
GEM = "5ffff0"
IRON = "384054"

HAND_OFF = 66.57


def point(m, q):
    return m[:3, 3] + m[:3, :3] @ q


def carry(t):
    return track(
        t,
        (1.6, 0),
        (6, 0.23),
        (7.81, 0.48),
        (8.64, 0.82),
        (10, 0.64),
        (11.4, 0.31),
        (12.48, 0.46),
        (14.51, 0.91),
        (17.16, 0.41),
        (20.5, 0.38),
        (21.83, 0.92),
        (22.91, 1),
        (23.43, 0.68),
        (25.21, 0.26),
        (31.46, 0.27),
        (34.64, 0.64),
        (35.39, 1),
        (36.11, 0.86),
        (36.43, 0.64),
        (40, 0.52),
        (42.17, 0.23),
        (45.64, 0.11),
        (48.33, 0.16),
        (50.3, 0.27),
        (52.54, 0.21),
        (53.21, 0.57),
        (54.57, 0.46),
        (55.14, 0.28),
        (61, 0.24),
        (63.24, 0.59),
        (64.81, 0.27),
        (65, 0.62),
        (66.81, 0.43),
        (67.95, 0.19),
        (68, 0.67),
        (70, 0.77),
        (74, 0.63),
        (77.31, 0.45),
        (79.81, 0.71),
        (83, 0.41),
        (85, 0.67),
        (86.13, 0.37),
    )


def grasp(t):
    """Shared palm contact, in world space, rising onto the intact pier."""
    return np.array(
        curve(
            t,
            (64.89, (0.324, 0.968, 0.655)),
            (65.93, (0.34, 0.544, 0.331)),
            (66.49, (0.366, 0.378, 0.166)),
            (66.68, (0.366, 0.38, 0.16)),
            (67.09, (0.338, 0.497, 0.518)),
            (67.59, (0.252, 0.811, 0.963)),
            (68, (0.204, 1.13, 1.235)),
        )
    )


@dataclass
class King:
    t: float
    root: np.ndarray
    torso: np.ndarray
    face: np.ndarray
    horse: object
    rein: np.ndarray

    @property
    def eyes(self):
        return point(self.face, (0, -0.872, -0.044))

    @property
    def collar(self):
        return point(self.torso, (0, -0.012, 0.824))


def acting(t):
    g = ride(t)
    shock = eamon.fright(t)
    lift = carry(t)
    lean = curve(
        t,
        (8, 2),
        (11.81, 7),
        (12.31, -4),
        (13.5, 1.8),
        (21.27, 1),
        (22.89, 6),
        (23.36, -11),
        (25.01, -4),
        (32, 5),
        (36.09, 4),
        (36.46, -13),
        (39, -4),
        (44.21, 6),
        (47, 7),
        (53.06, -2),
        (54.4, 1),
        (55, 7),
        (62.3, 1),
        (63, 4),
        (65, 7),
        (69, 2),
        (75.63, 3.8),
        (80.07, -1),
        (83.1, 7),
        (86, 1),
    )
    roll = 0.93 * cos(t * 2.7) + 1.2 * sin(t * 1.72) - 5 * shock
    swing = 3.2 * sin(t * 1.57) + 1.7 * cos(t * 0.85) + 8.7 * shock
    if KNEEL <= t < SAFE:
        recover = ease(t, 66.62, 67.96)
        root = transform((0.614, 1.512 - 0.12 * recover, 0.551 + 0.4 * recover), (0, 0, -6))
        torso = root @ transform((0, 0, 0.033), (50 + 30 * ease(t, 65, 66.54) - 59 * recover, -6, 2))
    elif SAFE <= t < DAWN:
        root = transform((-0.235, 5.804, 1.01), (0, 0, 8))
        torso = root @ transform(
            (0.014 * sin(t * 1.4), 0, 0.017 + 0.009 * sin(t * 3)), (lean, roll, swing - 6)
        )
    else:
        root = g.saddle
        torso = root @ transform(
            (0.01 * sin(t * 1.4), 0, 0.053 + 0.011 * sin(2.94 * t)),
            (
                lean + g.drive * 2.31 * sin(g.phase * 2 - 0.59),
                roll + g.drive * 1.61 * sin(g.phase),
                swing - 0.67,
            ),
        )
    head = point(
        torso,
        (
            0.481 + 0.039 * lift - 0.034 * shock,
            -0.246 - 0.128 * lift + 0.192 * shock,
            0.399 + 0.261 * lift + 0.083 * shock,
        ),
    )
    tilt = track(
        t,
        (0.5, 1),
        (3, 6),
        (8.9, 1),
        (12.76, 8),
        (14.2, 3.7),
        (16.64, 8),
        (21.5, 8),
        (22.81, 0.78),
        (23.27, -13),
        (24.12, -6),
        (25, 1.8),
        (34.55, 9),
        (35.67, 1),
        (36.11, 4),
        (36.48, -14),
        (38.4, -5.7),
        (41.94, 14),
        (44.3, 22),
        (45.61, 14),
        (47.37, 16),
        (50, 11),
        (52.59, 14),
        (53.32, -1),
        (53.93, 2),
        (54.51, 8),
        (61, 5),
        (64.8, 14),
        (65.11, 12),
        (65.82, 21),
        (66.66, 16),
        (68, 0),
        (70, 2),
        (73.4, -2),
        (77.33, 9),
        (78.6, 3),
        (79.7, -1),
        (80.37, -2),
        (81.34, 0.7),
        (82.87, 8.3),
        (83.6, 7),
        (85.86, -1),
    )
    yaw = curve(
        t,
        (0, -4),
        (6.89, 6),
        (7.85, 26),
        (8.66, 35),
        (9.63, 31),
        (11.9, 4),
        (14, 25),
        (16, 7.7),
        (20, 1.4),
        (22.92, 5),
        (23.31, -27),
        (24.67, -12),
        (26, 0.4),
        (30, 5),
        (33, 0.5),
        (34.61, 16),
        (36.09, 15.3),
        (36.53, -14),
        (37.73, -10),
        (40.71, 12),
        (43.61, 34),
        (44.26, 41),
        (46, 21),
        (47, 8),
        (49.68, 3),
        (52.57, 16),
        (53.31, 19),
        (54.54, 10),
        (61, 17),
        (64.92, 4),
        (65, -17),
        (66.53, -21),
        (67.87, -24),
        (68, 16),
        (72.72, 7),
        (75, 6),
        (77.4, -1.3),
        (79.84, 8),
        (80.63, 6),
        (82.54, -2),
        (84.42, 5),
        (85.71, 14),
        (86.4, 3),
    )
    if KNEEL <= t < SAFE:
        head = point(torso, (0.433, -0.141, 0.387))
        head[2] = max(0.693, head[2] + 0.133)
    face = transform(
        head,
        (
            tilt + 1.12 * sin(2.21 * t),
            -roll * 1.41 + 4.3 * sin(t * 0.99) + 1.7 * sin(2.53 * t),
            yaw + (180 if t >= DAWN else 0),
        ),
        0.174,
    )
    if KNEEL <= t < SAFE:
        rein = grasp(t)
    elif SAFE <= t < DAWN:
        rein = point(torso, (-0.29, -0.144 - 0.12 * lift, -0.063 + 0.029 * sin(t * 1.23)))
    else:
        rein = point(torso, (-0.197, -0.451, 0.324 + 0.059 * sin(t * 3.1) + 0.09 * shock))
    return King(t, root, torso, face, g, rein)


@lru_cache(maxsize=1)
def coat():
    pieces = [
        rings(
            [
                (-0.145, 0.128, 0.139),
                (-0.07, 0.233, 0.148),
                (0, 0.213, 0.143),
                (0.129, 0.204, 0.137),
                (0.252, 0.182, 0.137),
                (0.367, 0.215, 0.157),
                (0.491, 0.253, 0.186),
                (0.573, 0.278, 0.175),
                (0.634, 0.249, 0.163),
                (0.676, 0.174, 0.149),
                (0.701, 0.087, 0.09),
            ],
            "212b41",
            M.LEATHER,
            n=42,
            power=0.84,
        )
    ]
    # Articulated dark cuirass with silver piping, overlooking a knot-shaped brooch.
    for i in range(5):
        h = 0.183 + 0.081 * i
        w = 0.201 + 0.018 * i
        z = 0.165 + 0.008 * i
        pieces.append(
            rings(
                [
                    (h - 0.02, w - 0.017, z - 0.019),
                    (h, w, z + 0.004),
                    (h + 0.083, w + 0.011, z),
                    (h + 0.12, w + 0.006, z - 0.022),
                ],
                PLATE,
                M.METAL,
                n=34,
            )
        )
        pieces.append(hoop((0, 0, h), (w, z + 0.004), 0.006, STEEL, M.METAL, n=36, sides=7))
    pieces.append(rings([(0.03, 0.219, 0.157), (0.15, 0.221, 0.168)], "3c2531", M.LEATHER))
    for z in (0.039, 0.144):
        pieces.append(hoop((0, 0, z), (0.224, 0.164), 0.009, "78604d", M.METAL))
    pieces.append(hoop((0, -0.173, 0.093), (0.063, 0.042), 0.012, STEEL, M.METAL, rot=(90, 0, 0), n=18))
    for s in (-1, 1):
        for j in range(3):
            pieces.append(
                ball(
                    (0.279 * s, 0, 0.56 - 0.044 * j),
                    (0.169 - 0.004 * j, 0.191, 0.102),
                    "36435b",
                    M.METAL,
                    n=21,
                    rot=(0, s * (17 + 3.1 * j), 0),
                )
            )
            pieces.append(
                hoop(
                    (0.283 * s, 0, 0.552 - 0.044 * j),
                    (0.17, 0.19),
                    0.008,
                    STEEL,
                    M.METAL,
                    rot=(0, s * (17 + 3.1 * j), 0),
                    n=32,
                    sides=6,
                )
            )
        for j in range(3):
            path = np.array(
                [
                    [0.163, 0.086, 0.626],
                    [0.221, -0.026, 0.689],
                    [0.213, -0.167, 0.611],
                    [0.119, -0.192, 0.535],
                    [0, -0.198, 0.491],
                ]
            ) * [s, 1, 1]
            path[:, 2] += j * 0.021
            pieces.append(
                tube(
                    path,
                    [0.047, 0.063, 0.071, 0.041, 0.018],
                    ["132336", "1c3c4a", "163040"][j],
                    M.FABRIC,
                    14,
                    24,
                    flat=0.629,
                )
            )
        for j in range(3):
            path = np.array(
                [
                    [0.042, -0.189, 0.216],
                    [0.132, -0.148, 0.345],
                    [0.231, -0.123, 0.43],
                    [0.248, -0.111, 0.544],
                ]
            ) * [s, 1, 1]
            path[:, 2] += j * 0.056
            pieces.append(tube(path, [0.009, 0.008, 0.006, 0.003], STEEL, M.METAL, n=7, steps=17))
    pieces.extend(
        [
            hoop((0, -0.239, 0.548), 0.086, 0.014, STEEL, M.METAL, rot=(90, 0, 0)),
            gem((0, -0.24, 0.548), (0.076, 0.03, 0.098), "3c998f", M.GEM),
            gem((0, -0.273, 0.548), (0.017, 0.009, 0.041), GEM, M.GLOW),
        ]
    )
    # A returned lip and black inner lining keep the hollow readable from above.
    profile = [
        (0.625, 0.199, 0.156),
        (0.673, 0.159, 0.143),
        (0.739, 0.157, 0.147),
        (0.827, 0.186, 0.166),
        (0.833, 0.166, 0.142),
        (0.781, 0.132, 0.124),
        (0.713, 0.124, 0.116),
        (0.674, 0.07, 0.06),
        (0.62, 0.001, 0.001),
    ]
    pieces.append(rings(profile, "1c2633", M.LEATHER, n=54))
    pieces.append(rings([(0.711, 0.124, 0.119), (0.71, 0.001, 0.001)], "020c17", M.UNLIT, n=48))
    for z, w, h in ((0.706, 0.161, 0.148), (0.788, 0.177, 0.159), (0.827, 0.185, 0.165)):
        pieces.append(hoop((0, 0, z), (w, h), 0.011, STEEL, M.METAL, n=48))
    for i in range(13):
        a = tau * i / 13
        pieces.append(ball((0.167 * sin(a), -0.154 * cos(a), 0.748), 0.0097, BRIGHT, M.METAL, n=9))
    return merge(pieces)


def cape(k):
    u = np.linspace(-1, 1, 66)
    v = np.linspace(0, 1, 42)[:, None]
    t = k.t
    riding = t < KNEEL or t >= DAWN
    speed = k.horse.drive if riding else 0
    fold = 14.97 * u + v * 1.8 - 0.27 * np.sin(t * 5 + u * 4 - v * 7.81)
    wind = v**1.4 * (0.129 + 0.23 * speed) * np.sin(2.92 * t - 5.3 * v)
    x = u * (0.327 + 0.254 * np.sqrt(v)) + 0.051 * np.sin(fold) * v + wind
    y = 0.04 + 0.064 * np.cos(fold) + 0.176 * np.sin(np.pi * v)
    if riding:
        y += 0.97 * (1 - np.exp(-2.87 * v)) + 0.479 * speed * v**2
        y -= 0.627 * u**2 * np.minimum(1, v * 3.9)
    else:
        y += v * (0.13 + 0.21 * speed)
    y += v**1.726 * 0.109 * np.sin(t * 4.266 - v * 8.15 + 1.287 * u)
    z = 0.671 - 0.114 * u * u - (1.4 if riding else (0.91 if t < SAFE else 1.51)) * v
    z += v**2 * (0.113 * np.sin(10 * u + sin(2.79 * t)) + 0.037 * np.sin(28 * u) + speed * 0.427)
    p = xyz(x, y, z)
    tint = rgb(VELVET) * (0.673 + 0.217 * np.cos(fold) + v * 0.891)[..., None]
    return merge(
        [
            surface(p, tint, M.FABRIC),
            *[tube(p[i], 0.006, "64777f", M.FABRIC, n=6) for i in (-1, -2)],
            *[tube(p[:, i], 0.008, "496878", M.FABRIC, n=6) for i in (0, -1)],
        ]
    ).moved(k.torso)


@lru_cache(maxsize=1)
def boot(riding):
    return merge(
        [
            rings(
                [
                    (-0.073, 0.081, 0.155, -0.051),
                    (-0.052, 0.09, 0.171, -0.051),
                    (0.028, 0.082, 0.16, -0.043),
                    (0.074, 0.073, 0.072, 0.012),
                ],
                JET,
                M.LEATHER,
                n=19,
                power=0.67,
            ),
            rings(
                [
                    (-0.088, 0.083, 0.162, -0.053),
                    (-0.069, 0.092, 0.169, -0.053),
                    (-0.055, 0.089, 0.169, -0.054),
                ],
                "161323",
                M.LEATHER,
                22,
            ),
            hoop((0, 0, 0.048), (0.088, 0.099), 0.012, STEEL, M.METAL, n=19, sides=7),
            hoop((0, -0.061, 0.036), (0.107, 0.123), 0.014, STEEL, M.METAL, (90, 0, 0), n=20)
            if riding
            else merge([]),
        ]
    )


def limbs(k):
    pieces = []
    t = k.t
    for s in (-1, 1):
        hip = point(k.root, (s * 0.143, 0, 0.08))
        if t < KNEEL or t >= DAWN:
            knee = point(k.root, (s * 0.451, -0.248, -0.182))
            ankle = point(
                k.root, (s * 0.499, -0.142 + 0.04 * k.horse.drive * sin(k.horse.phase), -0.614)
            )
        elif t < SAFE:
            stand = ease(t, 66.59, 67.98)
            knee = point(
                k.root,
                (
                    s * 0.21,
                    -0.343 if s == 1 else -0.028 - 0.184 * stand,
                    -0.241 - 0.167 * stand if s == 1 else -0.448,
                ),
            )
            ankle = point(
                k.root, (s * 0.263, -0.227 if s == 1 else 0.451 - 0.368 * stand, -0.412 - 0.39 * stand)
            )
            ankle[2] = 0.091
        else:
            ankle = point(k.root, (s * 0.244, -s * 0.124, -0.918))
            knee = point(k.root, (s * 0.244, -0.137 - s * 0.063, -0.469))
        pieces.extend(
            [
                tube(
                    np.linspace(hip, knee, 6),
                    [0.123, 0.133, 0.123, 0.114, 0.088, 0.084],
                    JET,
                    M.LEATHER,
                    17,
                ),
                tube(
                    np.linspace(knee, ankle, 6),
                    [0.086, 0.096, 0.106, 0.08, 0.066, 0.071],
                    JET,
                    M.LEATHER,
                    16,
                ),
                ball(knee, (0.111, 0.104, 0.115), GUN, M.METAL, 18),
                boot(t < KNEEL or t >= DAWN).place(ankle, (0, 0, s * 13 + (180 if t >= DAWN else 0))),
            ]
        )
        for h in (0.18, 0.26, 0.55, 0.88):
            pieces.append(
                hoop(
                    knee * (1 - h) + ankle * h,
                    (0.109 - 0.046 * h, 0.114 - 0.051 * h),
                    0.01,
                    STEEL,
                    M.METAL,
                    n=23,
                    sides=7,
                )
            )
    return merge(pieces)


def glove(origin, target, up, weight, sign):
    """Palm local axis -Y, thumb on the radial side. Curl through three joints."""
    forward = normalize(target - origin)
    right = normalize(np.cross(up, forward))
    axes = transform(at=origin)
    axes[:3, :3] = np.stack((right, -forward, np.cross(forward, right)), axis=1)
    parts = [
        ball((0, -0.039, 0), (0.064, 0.091, 0.032), "382f39", M.LEATHER, 24, power=0.67),
        ball((0, -0.046, -0.024), (0.061, 0.069, 0.021), GUN, M.METAL, 18, power=0.58),
    ]
    for i in range(4):
        x = (i - 1.5) * 0.029
        w = 1 - 0.21 * (abs(x) / 0.048) ** 2
        q = np.array([x, -0.097 + 0.009 * i / 4, -0.014])
        positions = [q]
        for j, length in enumerate((0.054, 0.031, 0.029)):
            a = (0.302, 0.554, 0.769)[j] + weight * (0.71, 1.116, 1.397)[j]
            q = q + w * length * np.array([x * 2.7 * (1 - weight), -cos(a), sin(a)])
            positions.append(q)
            parts.append(ball(q, (0.0142, 0.017, 0.016), IRON if j != 2 else JET, M.LEATHER, 10))
        parts.append(tube(positions, [0.021, 0.018, 0.016, 0.013], "352a39", M.LEATHER, 10, 12))
        parts.append(ball(positions[0], (0.018, 0.021, 0.017), STEEL, M.METAL, 12))
    parts.append(
        tube(
            np.array(
                [
                    [0.039, -0.021, 0.003],
                    [0.066, -0.057, 0.023],
                    [0.074, -0.091, 0.056],
                    [0.042 * weight + 0.069 * (1 - weight), -0.121, 0.091],
                ]
            )
            * [sign, 1, 1],
            [0.028, 0.024, 0.021, 0.012],
            JET,
            M.LEATHER,
            12,
            16,
        )
    )
    return merge(parts).moved(axes)


def arm(k, s):
    t = k.t
    shoulder = point(k.torso, (s * 0.279, -0.009, 0.56))
    if s > 0:
        aim = point(k.face, (0.104, -0.558, -1.019))
        wrist = point(k.face, (0.435, 0.128, -1.072))
        pole = point(k.torso, (0.739, 0.066, 0.053))
        up = np.array([0.16, 0, 1.0])
        curl = 0.34
    else:
        aim = k.rein
        wrist = k.rein + 0.092 * normalize(shoulder - k.rein)
        pole = point(k.torso, (-0.491, 0.121, 0.137))
        up = np.array([0.46, -0.73, 0.27])
        curl = 0.93
        if KNEEL <= t < SAFE:
            curl = 0.123 + 0.785 * ease(t, 66.54, 66.698)
            up = normalize(np.array([1.0, 0.181, -0.11]))
            origin = up * 0.038
            wrist -= origin
            aim = aim - origin
            pole = point(k.torso, (-0.49, -0.13, 0.112))
    axis = normalize(wrist - shoulder)
    bend = normalize(pole - shoulder - axis * np.dot(axis, pole - shoulder))
    gap = np.linalg.norm(wrist - shoulder)
    h = max(0.002, 0.368**2 - (0.5 * gap) ** 2) ** 0.5
    elbow = (shoulder + wrist) * 0.5 + bend * h
    d = elbow - wrist
    tangent = align([0, 0, 1], d)
    bracers = []
    for j in range(5):
        h = 0.111 * j + 0.126
        m = transform((1 - h) * wrist + h * elbow)
        m[:3, :3] = tangent
        bracers.append(
            hoop(
                (0, 0, 0),
                0.071 + 0.05 * h,
                0.007 if j != 4 else 0.012,
                STEEL if j in (0, 4) else IRON,
                M.METAL,
                n=20,
                sides=7,
            ).moved(m)
        )
    return merge(
        [
            tube(
                np.linspace(shoulder, elbow, 6),
                [0.099, 0.111, 0.111, 0.091, 0.073, 0.082],
                JET,
                M.LEATHER,
                n=18,
            ),
            ball(elbow, (0.094, 0.088, 0.094), PLATE, M.METAL, n=22),
            tube(
                np.linspace(wrist, elbow, 7),
                [0.068, 0.074, 0.081, 0.09, 0.096, 0.081, 0.078],
                GUN,
                M.METAL,
                n=18,
            ),
            *bracers,
            glove(wrist, aim, up, curl, s),
        ]
    )


def wraith(k, camera):
    t = k.t
    c = k.collar
    r = 1 - 0.78 * ease(t, 69, 85.8)
    a = np.linspace(0, 1, 15)[:, None]
    u = np.linspace(0, tau, 13)
    # Twisting light ribbons live inside the collar. They soften as he
    # remembers his own name. The far ends curl into the moving air.
    paths = c + xyz(
        0.092 * np.cos(u + 2 * a + t * 3) + 0.038 * np.sin(t * 2 + a * 3.1) * a,
        0.084 * np.sin(u + t * 2 + a * 2.5) + a**2 * (0.107 + 0.147 * k.horse.drive),
        0.024
        + 0.24 * a * (0.75 + 0.39 * np.sin(u * 2 - 4.1 * t + a * 3))
        + a * 0.04 * np.sin(u * 4 - t * 5),
    )
    light = rgb("4affcb")
    emit = light * (0.026 * r * (1 - a) ** 2)[..., None]
    vfx = [
        halos(camera, paths, 0.041, np.broadcast_to(emit, paths.shape).reshape(-1, 3), sides=6),
        halos(camera, c, 0.368, light * r * 0.33),
        halos(camera, c + np.array([0, 0, 0.109]), 0.188, light * 0.126 * r, aspect=1.41),
    ]
    rng = np.random.default_rng(486)
    n = 67
    phase = (rng.uniform(0, 1, n) + t * rng.uniform(0.39, 1.49, n)) % 1
    angle = rng.uniform(0, tau, n) + phase * 2
    p = c + xyz(
        0.112 * np.cos(angle) + phase * 0.094 * np.sin(3 * t),
        0.133 * np.sin(angle) + phase**2 * (0.12 + k.horse.drive * 0.491),
        phase * 0.539,
    )
    vfx.append(
        halos(
            camera,
            p,
            rng.uniform(0.003, 0.011, n),
            light * r * (1 - phase[:, None]) ** 2 * 1.88,
            sides=6,
            power=1,
        )
    )
    vfx.append(halos(camera, k.face[:3, 3], 0.53, light * (0.079 + 0.026 * sin(t * 4.29)) * r))
    return merge(vfx)


def king(k, camera, *, with_horse=True, with_head=True):
    t = k.t
    parts = [coat().moved(k.torso), cape(k), arm(k, 1), arm(k, -1), limbs(k), wraith(k, camera)]
    if with_horse:
        parts.append(mare(k.horse, camera, k.rein))
    gaze = curve(
        t,
        (0, (0.02, 0.16)),
        (3, (0.046, -0.11)),
        (7.5, (0.063, -0.16)),
        (8.35, (-0.16, -0.08)),
        (12.74, (-0.11, -0.27)),
        (14.86, (-0.06, 0.049)),
        (16.17, (0.024, 0.029)),
        (21.28, (0.02, -0.26)),
        (22.68, (0.06, -0.17)),
        (22.84, (0.28, -0.35)),
        (23.61, (0.39, -0.27)),
        (25, (0.09, -0.29)),
        (31.77, (0.19, -0.15)),
        (34.56, (0.04, -0.09)),
        (35.85, (0.02, -0.18)),
        (36.03, (0.21, -0.34)),
        (38.71, (0.26, -0.32)),
        (41.8, (-0.05, -0.3)),
        (42.69, (0.27, -0.32)),
        (44.43, (0.34, -0.339)),
        (47, (-0.09, -0.235)),
        (50.94, (-0.127, -0.298)),
        (51.14, (0.217, 0.04)),
        (52.62, (0.11, 0.03)),
        (53.42, (0.05, -0.118)),
        (55, (0.019, -0.16)),
        (64, (0.068, -0.196)),
        (66.5, (-0.123, -0.211)),
        (68, (0.147, -0.041)),
        (72.82, (0.144, -0.058)),
        (74.87, (0.011, -0.1)),
        (76.54, (-0.26, -0.154)),
        (78.27, (-0.16, -0.173)),
        (79.1, (0.123, 0.026)),
        (80.83, (0.129, -0.014)),
        (81.34, (-0.113, -0.068)),
        (82.54, (-0.169, -0.138)),
        (84.59, (-0.176, -0.237)),
        (84.91, (0.157, 0.034)),
        (86, (0.14, 0.021)),
    )
    if with_head:
        parts.append(eamon.head(t, gaze).moved(k.face))
    p = k.face[:3, 3]
    warm = ease(t, 68, 85)
    fill = np.array((0.271, 0.28, 0.341)) + warm * np.array((0.263, 0.091, 0.032))
    lights = [
        Lamp(k.collar + np.array([0, 0, 0.074]), (0.017, 0.114, 0.098), 0.102, reach=0.769),
        Lamp(
            p + np.array([0.342, -0.541, 0.228]),
            fill,
            0.17,
            reach=1.57,
            target=p,
            beam=68,
            feather=0.489,
        ),
        Lamp(
            p + np.array([-0.41, 0.331, 0.337]),
            (0.119, 0.913, 0.737),
            0.146,
            reach=1.36,
            target=p,
            beam=72,
            feather=0.414,
        ),
    ]
    return merge(parts), lights
