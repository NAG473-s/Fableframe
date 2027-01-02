# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Morrígan. The saddle, reins and footsteps follow a single trot coordinate."""

from dataclasses import dataclass
from math import cos, sin, tau

import numpy as np

from examples.hay_bridge import ponies as rig
from fableframe import Material as M
from fableframe import merge
from fableframe.animation import blink, track
from fableframe.effects import halos
from fableframe.geometry import rgb, transform, tube

from .beats import DAWN, INTRO, NIGHT_THREE, NIGHT_TWO, SAFE


@dataclass(frozen=True)
class Trot:
    root: np.ndarray
    body: np.ndarray
    crest: np.ndarray
    face: np.ndarray
    phase: float
    distance: float
    drive: float
    recoil: float
    time: float

    @property
    def saddle(self):
        return self.root @ self.body @ transform((0, 0.042, 0.334))

    def foot(self, side=1):
        p, _ = rig.hoof_pose(self.distance, True, side, self.drive)
        return (self.root @ (*p, 1))[:3]


def halt(t, *, end, hurry, speed):
    """Integral of a smooth braking profile, in metres left and fraction of pace."""
    d = max(0, end - t)
    k = min(1, d / hurry)
    return speed * (max(0, d - hurry) + hurry * (k**3 - 0.5 * k**4)), k * k * (3 - 2 * k)


def gallop(t):
    if t < INTRO:
        return -0.11, 0.77, 0, 0
    if t < NIGHT_TWO:
        y, v = halt(t, end=11.76, hurry=1.13, speed=1.939)
        return -0.29, 1.34 + y, v, 0
    if t < NIGHT_THREE:
        y, v = halt(t, end=34.55, hurry=0.97, speed=2.84)
        return -0.27, 0.58 + y, v, 0
    if t < SAFE:
        y, v = halt(t, end=62.36, hurry=0.85, speed=2.21)
        return -0.29, 1.63 + y, v, 0
    if t < DAWN:
        return -0.34, 4.87, 0, 0
    return -0.49, 5.25 + 0.84 * (t - DAWN), 1, 180


def ride(t):
    x, y, v, heading = gallop(t)
    d = (-y if not heading else y) + 0.58
    a = tau * (d / rig.STRIDE + 0.05)
    # The mare shies away from gold. By the river she kneels into the reach.
    recoil = track(
        t,
        (22.88, 0),
        (23.37, 1),
        (24.14, 0.36),
        (25.66, 0),
        (36.072, 0),
        (36.62, 0.965),
        (38.67, 0.66),
        (40.21, 0.19),
        (42, 0),
        (44.06, 0),
        (44.55, 0.47),
        (45.71, 0),
    )
    kneel = track(t, (61.91, 0), (62.87, 0.69), (64, 0.34), (65.74, 1), (66.81, 0.91), (67.98, 0))
    lean = track(
        t,
        (3, 0.27),
        (6, 0.38),
        (8, 0.81),
        (9.95, 0.89),
        (11, 0.28),
        (12, 0.19),
        (14, 0.74),
        (17, 0.68),
        (19, 0.71),
        (22, 0.69),
        (23, 0.537),
        (23.77, 0.92),
        (25.64, 0.52),
        (29.51, 0),
        (32.27, 0),
        (34.58, 0.683),
        (36.14, 0.63),
        (36.56, 0.86),
        (43.52, 0.68),
        (44.34, -0.6),
        (47, 0.35),
        (54.4, 0.67),
        (55, 0),
        (61, 0),
        (62.59, -0.81),
        (67.98, -0.53),
        (68, 0.68),
        (86, 0.02),
    )
    h = 0.045 * v * cos(2 * a) + 0.0081 * sin(t * 3.86)
    body = transform(
        (0.014 * v * sin(a), 0.067 * recoil, 1.068 + h - 0.05 * recoil - 0.183 * kneel),
        (v * 1.6 * sin(a * 2) - 8 * recoil + 6 * kneel, v * 1.12 * cos(a) - 4 * recoil, 0),
    )
    crest = body @ transform(
        (0, -0.507, -0.011),
        (-5.3 + 3.1 * v * sin(a * 2 - 0.46) - 15 * recoil + 13 * kneel, 5 * lean, -11 * lean),
    )
    face = crest @ transform(
        (0, -0.317, 0.674 + 0.015 * v * cos(2 * a - 0.43)),
        (
            3 + v * (-2.6 + 3.41 * sin(a * 2 - 0.81)) + 11 * recoil + 7 * kneel + 3.21 * sin(t * 2.7),
            -4 * sin(t * 3.2) + 8.7 * lean,
            3.8 * sin(t * 3.2) + 3.6 * v * cos(a) - 24 * lean,
        ),
        (0.819, 1, 0.866),
    )
    return Trot(transform((x, y, 0.001), (0, 0, heading)), body, crest, face, a, d, v, recoil, t)


def skull(g):
    t = g.time
    a = g.phase
    b = blink(
        t,
        3.669,
        5.74,
        9.43,
        11.86,
        14.24,
        18.79,
        23.18,
        26.83,
        33.164,
        36.64,
        42.64,
        44.08,
        51.57,
        57.999,
        61.86,
        64.36,
        88.79,
        duration=0.19,
        closing=0.35,
    )
    gaze = 0.17 * sin(2.21 * t) + 0.18 * g.recoil
    parts = [
        rig.skull(0),
        rig.forelock(0).place((0, 0.003, 0.005), (3.4 * cos(2 * a) + 9 * g.recoil, 0, 0)),
    ]
    for s in (-1, 1):
        blinked = (1 - b) * (0.56 + 0.36 * g.recoil + 0.056 * cos(t * 2.83))
        eye = rig.eye(0, s, blinked, gaze, -0.06 + 0.126 * cos(a), -0.26 + 0.51 * g.recoil)
        eyes = eye.vertices
        eyes[:, 2] += 0.36 * (s * eyes[:, 0] - 0.261)
        parts.append(eye)
        parts.append(
            rig.ear(0, s).place(
                (s * 0.247, 0.108, 0.334),
                (-11 + 9 * sin(t * 3.35 + s) + 21 * g.recoil, s * (17 + 4 * sin(a + s)), s * 14),
                scale=(0.97, 0.94, 1.21),
            )
        )
    return merge(parts)


def mare(g, camera, hand):
    t = g.time
    parts = [rig.torso(0).moved(g.body)]
    for s in (-1, 1):
        for front in (False, True):
            parts.extend(rig.leg(0, front, s, g.body, g.distance, g.drive))
    a, v = g.phase, g.drive
    tail = g.body @ transform(
        (0, 0.691, 0.154),
        (-9 + 8 * sin(a * 2 - 0.94) * v - 13 * g.recoil, 0, 17 * v * cos(a) + 13 * sin(t * 3.1)),
        (1, 1, 1.17),
    )
    parts.extend([rig.brush(0).moved(tail), rig.neck(0).moved(g.crest), skull(g).moved(g.face)])
    mount = merge(parts).moved(g.root)
    z = mount.vertices
    for m, c in (
        (M.SKIN, [0.041, 0.119, 0.218]),
        (M.HAIR, [0.062, 0.087, 0.194]),
        (M.FABRIC, [0.123, 0.207, 0.178]),
        (M.LEATHER, [0.31, 0.43, 0.69]),
        (M.METAL, [0.343, 0.71, 2.88]),
    ):
        z[z[:, 11] == m, 6:9] *= c
    z[z[:, 11] == M.EYE, 6:9] = rgb("78fff1") * 1.66
    z[z[:, 11] == M.GEM, 6:9] = rgb("53ded6")
    z[z[:, 11] == M.METAL, 6:9] = rgb("6a7c87")
    outfit = [mount]
    for side in (-1, 1):
        bit = (g.root @ g.face @ (side * 0.374, -0.209, -0.193, 1))[:3]
        mid = (g.root @ g.body @ (side * 0.404, -0.617, 0.516, 1))[:3]
        strap = [
            bit,
            0.41 * bit + 0.59 * mid + np.array([0, 0.02, -0.113]),
            mid,
            0.5 * mid + 0.5 * hand + np.array([0, 0, -0.072]),
            hand,
        ]
        outfit.append(tube(strap, 0.012, "382736", M.LEATHER, 8, 24, flat=0.48))
        eye = (g.root @ g.face @ (side * 0.309, -0.332, 0.042, 1))[:3]
        outfit.append(halos(camera, eye, 0.075, rgb("38f7dc") * 0.093))
    return merge(outfit)
