# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""A winged lantern beetle. The model is sculpted in millimetres."""

from functools import lru_cache
from math import sin, tau

import numpy as np

from fableframe import Lamp, SurfacePin, blackbody, merge
from fableframe.animation import curve, ease
from fableframe.effects import halos
from fableframe.geometry import Material as M
from fableframe.geometry import ball, hoop, rgb, surface, transform, tube, tubes, xyz

from .costume import palm
from .performance import LANDING, LAUNCH, PERCH, hand_angle

BRASS = "b05c20"
SHELL = "06414a"


@lru_cache(maxsize=1)
def beetle():
    parts = [
        ball((0, -1, 0), (9, 12, 8), SHELL, M.GEM, n=24),
        ball((0, -11, 2), (10.4, 8.5, 9), "17828a", M.METAL, n=23),
        hoop((0, -5, 1), (9.1, 8.3), 1.3, "ffb941", M.METAL, (85, 0, 0), n=25),
        hoop((0, 6, 0), (9.9, 8.3), 1.3, "d87315", M.METAL, (86, 0, 0), n=25),
        tube([(-3, -19, 0), (0, -19.2, -1.7), (3, -19, 0)], 0.43, "211839", n=7, steps=10),
    ]
    for s in (-1, 1):
        parts.extend(
            [
                ball((s * 5.5, -17.35, 3.8), (3.25, 2.27, 4.14), "12102c", M.EYE, n=18),
                ball((s * 5.3, -19.53, 5.25), 1.01, "fff7dd", M.GLOW, n=11),
                tube(
                    [(s * 3, -11, 9), (s * 4, -12, 14), (s * 9, -13, 19), (s * 13, -17, 20)],
                    [0.73, 0.5, 0.5, 0.66],
                    BRASS,
                    M.METAL,
                    steps=14,
                    n=6,
                ),
                ball((s * 13, -17, 20), 1.84, (2.25, 0.84, 0.098), M.GLOW, n=11),
            ]
        )

    return merge(parts)


@lru_cache(maxsize=4)
def wing(s, small):
    # Tapered wing root, convex leading edge and veins branching to the tips.
    u = np.linspace(0, 1, 22)[:, None]
    v = np.linspace(-1, 1, 11)
    span = 28 if small else 39
    p = xyz(
        s * span * u,
        (22 if small else -4) * u + v * 9 * (np.sin(np.pi * u) ** 0.52) * (0.6 + u),
        3 * np.sin(u * 3.1) - 1.6 * v * v * u,
    )
    tint = rgb("12869b") + (rgb("e9ffe4") - rgb("12869b")) * (u**1.5)[..., None]
    tint = tint + (u * np.maximum(0, 0.63 - v * v))[..., None] * np.array([0.01, 0.31, 0.05])
    pieces = [surface(p, tint, M.GEM)]
    for i in [0, 5, -1]:
        pieces.append(tube(p[:, i], 0.44 if i == 0 else 0.28, "d79833", M.METAL, n=5))
    for j in (7, 11, 15):
        pieces.append(tube([p[j, 5], p[j + 2, 3], p[j + 4, 0]], 0.27, "ffe589", M.METAL, n=5))
        pieces.append(ball(p[j + 3, 8], 0.86, "efffa1", M.GLOW, n=7))
    return merge(pieces)


# Turn in small alternating tripod steps. The other three feet stay on
# their material points even while the beetle and the wrist both rotate.
STEPS = (
    ((4.46, 4.64, -35), (4.87, 5.06, -52), (5.28, 5.45, -66), (5.70, 5.81, -51)),
    ((4.66, 4.84, -42), (5.08, 5.26, -60), (5.48, 5.61, -66), (5.83, 5.94, -46)),
)
LEGS = [(s, j) for s in (-1, 1) for j in (-1, 0, 1)]
UP = transform(rot=(90, 0, 0))[:3, :3]


@lru_cache(maxsize=10)
def footholds(yaw):
    """Pin all six tarsi to a stance in wrist space."""
    hand = palm(1)
    rotation = UP @ transform(rot=(0, 0, yaw))[:3, :3]
    starts = [rotation @ (s * 0.0147, j * 0.0126, 0) + PERCH for s, j in LEGS]
    return tuple(SurfacePin.cast(hand, start, (0, 1, 0), reach=0.034) for start in starts)


def tripod(t):
    points = []
    for i, (s, j) in enumerate(LEGS):
        point = footholds(-23)[i].point(palm(1))
        for start, end, yaw in STEPS[(j + (s > 0)) % 2]:
            if t <= start:
                break
            u = ease(t, start, end)
            point += (footholds(yaw)[i].point(palm(1)) - point) * u
            point[1] -= 0.0031 * 4 * u * (1 - u)
        # Leave space for the rounded pad at the end of the leg.
        point[1] -= 0.00038
        points.append(point)
    return np.array(points)


def legs(actor, t, axes):
    """Fold the legs in flight. Open them before the pads meet the palm."""
    folded = ease(actor.flight, 0.19, 1)
    tips = np.array(
        [(s * (14.7 - 3 * folded), j * 12.6 + 6 * folded, -16 + 6.7 * folded) for s, j in LEGS]
    )
    footprints = None
    if LANDING - 0.14 <= t <= LAUNCH + 0.10:
        wrist = actor.pose.matrix("wrist.L")
        height = max(0, (actor.palm - actor.bug) @ wrist[:3, 1])
        blend = 1 - ease(height, 0, 0.009)
        if blend:
            feet = tripod(t)
            feet[:, 1] -= height
            planted = feet @ wrist[:3, :3].T + wrist[:3, 3]
            tips += blend * (1000 * (planted - actor.bug) @ np.linalg.inv(axes).T - tips)
            footprints = tips @ axes.T * 0.001 + actor.bug
    paths = []
    for (s, j), tip in zip(LEGS, tips, strict=True):
        hip = np.array([s * 6, j * 6.1, -3.1])
        knee = hip * 0.56 + tip * 0.44 + [s * 2.4, j * 2.2, 4.1]
        ankle = np.add(tip, (-s * 2.67, -j * 0.69, 2.02))
        shin = 0.27 * knee + 0.73 * ankle
        toe = np.add(tip, (-s * 1.597, -j * 0.418, 0.946))
        paths.append([hip, 0.45 * hip + 0.55 * knee, knee, shin, ankle, toe, tip])
    limb = tubes(paths, [1.01, 0.94, 0.83, 0.68, 0.63, 0.54, 0.48], BRASS, M.METAL, steps=25, n=8)
    pads = ball((0, 0, 0), 0.57, "662d19", M.LEATHER, n=9).instances(tips)
    return merge([limb, pads]), footprints


def lantern(a, t, camera):
    # Rotate the insect with the supporting hand. Compose its own pitch and yaw
    # without inheriting the wrist's downward bind direction.
    roll = curve(
        t,
        (0, -9),
        (0.65, 10),
        (1.72, -15),
        (2.51, 13),
        (3.4, -12),
        (4.14, 0),
        (LAUNCH, 0),
        (6.38, 21),
        (7.2, -11),
    )
    yaw = curve(
        t,
        (0, 81),
        (1.1, 47),
        (1.8, -18),
        (2.23, -73),
        (3.15, -46),
        (3.84, -7),
        (LANDING, -23),
        (4.78, -36),
        (5.62, -66),
        (LAUNCH, -46),
        (6.27, 16),
        (6.87, -58),
        (7.45, -121),
    )
    pitch = -5 - a.flight * (12 + 5 * sin(t * 13))
    angle = 59 + 4 * sin(7 * t) + a.flight * (51 * sin(tau * 8.15 * t) - 39)
    # Once the hand is fully extended, follow the actual rig.
    wrist = a.pose.matrix("wrist.L") if t >= 3.54 else transform(rot=hand_angle(t))
    axes = wrist[:3, :3] @ UP @ transform(rot=(pitch, roll, yaw))[:3, :3]
    legs_mesh, footprints = legs(a, t, axes)
    parts = [
        legs_mesh,
        beetle(),
        ball((0, 13.2, 0), (10.84, 12.5, 9.3), np.array([4.3, 1.61, 0.09]) * a.pulse, M.GLOW, n=26),
    ]
    for s in (-1, 1):
        for small in (False, True):
            parts.append(
                wing(s, small).place(
                    (s * 4, 1 if small else -3, 5),
                    (4 if small else -7, -s * (angle - 19 * small), s * (12 + 19 * (1 - a.flight))),
                )
            )
    base = transform(a.bug)
    base[:3, :3] = axes * 0.001
    body = merge(parts).moved(base)
    glow = axes @ [0, 0.013, 0] + a.bug

    light = Lamp(glow, blackbody(2630, 0.032 * a.pulse), 0.066, reach=0.85)
    flare = halos(camera, [glow], 0.11, np.array([1.13, 0.46, 0.075]) * a.pulse, power=4.2, sides=20)
    return merge([body, flare]), light, footprints


@lru_cache(maxsize=1)
def motes():
    rng = np.random.default_rng(433)
    count = 190
    base = rng.uniform((-3.9, 0.45, 0.06), (3.9, 6.1, 3.6), (count, 3))
    base[:40, 0] = rng.choice([-1, 1], size=40) * rng.uniform(0.67, 1.9, 40)
    base[:40, 1] = rng.uniform(-1.9, 2.5, 40)
    return base, rng.uniform(0, tau, (count, 3)), rng.uniform(0.003, 0.018, count)


def sparks(t, camera):
    base, phase, size = motes()
    points = base + np.sin(phase + t * np.array([1.23, 0.83, 1.41])) * [0.186, 0.097, 0.128]
    strength = (0.59 + 0.41 * np.cos(t * 2.39 + phase[:, 1])) ** 2
    strength *= 1 + ease(t, 6.02, 6.65) * 1.6
    gold = strength[:, None] * [3.24, 2.083, 0.511]
    return merge(
        [
            halos(camera, points, size, gold, power=1, sides=7),
            halos(camera, points, size * 6.9, gold * 0.112, power=3.1, sides=8),
        ]
    )
