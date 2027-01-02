# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Firefly trails for construction, a shower of wheat at contact and a stowaway."""

from dataclasses import replace
from functools import lru_cache
from math import pi, sin, tau

import numpy as np

from fableframe import Material as M
from fableframe import merge
from fableframe.animation import blink, curve, ease
from fableframe.effects import flight, halos, streaks
from fableframe.geometry import (
    ball,
    normalize,
    rgb,
    tube,
    tubes,
    xyz,
)

from .joinery import strand_color
from .stonework import APEX, DECK
from .wagons import CATCH, CONTACT, CROWN_FACE, STRAW

AMBER = rgb("ffb735")
AZURE = rgb("65ebff")


def glimmer(cam, p, r, c, angle=0.162):
    return merge(
        [
            halos(cam, p, r * 1.14, c * 0.52, sides=8, power=3),
            halos(cam, p, r, c, angle=angle, aspect=0.132, power=2, sides=8),
            halos(cam, p, r * 1.51, c, angle=angle + 0.5 * pi, aspect=0.117, power=2, sides=8),
        ]
    )


def spell(t, cam, lighting):
    """Two threads turn into the arch, hand off at the crown and break into points of light."""
    u = t - DECK
    if u < -0.07 or u > 3.183:
        return [], lighting
    rng = np.random.default_rng(1285)
    parts = []

    def orbit(d, v):
        sec = np.clip(v / (APEX - DECK), 0, 1)
        radius = 2.86 * (1 - np.clip((sec - 0.321) / 0.68, 0, 1) ** 1.656)
        z = 0.18 + 3.551 * np.sin(sec * pi * 0.497)
        a = sec * 10.86 + 0.68
        return xyz(-radius * np.sin(a) * 0.646 - 0.68, d * radius * np.cos(a), z)

    for d in (-1, 1):
        history = np.linspace(-0.412, 0, 37) + u
        loc = orbit(d, history)
        level = ease(u, -0.064, 0.09) * (1 - ease(t, APEX + 0.012, APEX + 0.199))
        gradient = level * np.linspace(0.05, 1, len(history) - 1)
        c = AMBER if d < 0 else AZURE
        if level > 0:
            parts.extend(
                [
                    streaks(cam, loc[:-1], loc[1:], 0.179 * gradient, c * gradient[:, None] * 2.63),
                    streaks(
                        cam, loc[:-1], loc[1:], 0.038 * gradient, (c + 0.89) * gradient[:, None] * 8.43
                    ),
                    glimmer(cam, loc[-1], 0.394 * level, c * 9 + 4, t * 3.1),
                ]
            )
        n = 142
        ages = (u + rng.uniform(-1, 1, n)) % 0.721
        spawn = u - ages
        valid = np.logical_and(spawn >= 0, spawn <= APEX - DECK)
        if not valid.any():
            continue
        jitter = rng.normal(size=(n, 3)) * [0.693, 0.631, 0.597]
        p = flight(orbit(d, spawn), jitter, ages, gravity=(0, 0, -1.62))
        q = 1 - ages / 0.732
        parts.append(halos(cam, p[valid], 0.077 * q[valid], (c + 0.28) * q[valid, None] * 3.6, sides=6))
    v = t - APEX
    strength = ease(v, -0.129, 0.01) * (1 - ease(v, 0.022, 0.603))
    if v >= -0.026:
        n = 127
        angle = rng.uniform(-pi, pi, n)
        direction = normalize(xyz(rng.uniform(-0.731, 0.34, n), np.sin(angle), np.cos(angle)))
        start = np.array([-0.909, 0, 3.546])
        speed = rng.uniform(1.34, 6.21, (n, 1))
        ages = np.maximum(0.0, v + rng.uniform(0, 0.044, n))
        life = np.clip(1 - ages / rng.uniform(0.396, 0.916, n), 0, 1)
        p = flight(start, direction * speed, ages, gravity=(0, 0, -5.7), drag=1.36)
        if life.max() > 0.005:
            parts.append(
                glimmer(
                    cam,
                    p,
                    life * rng.uniform(0.044, 0.123, n),
                    (AMBER + 0.33) * life[:, None] * 4.3,
                    angle,
                )
            )
        if strength > 0:
            parts.append(glimmer(cam, start, 0.792 * strength, (AMBER + 0.73) * 12.22, v * 2.52))
    tint = AZURE * 0.703 + AMBER
    lighting = replace(
        lighting,
        point=tuple(orbit(-1, u)),
        point_color=tuple(tint * (0.94 * level + 1.158 * strength)),
        point_radius=0.412,
    )
    return parts, lighting


def hayburst(t, cam):
    """Two sizes of straw: short spinning stems and finer, slower chaff."""
    dt = t - CONTACT
    if dt < -0.016 or dt > 2.76:
        return []
    parts = []
    for i, n in enumerate((219, 147)):
        rng = np.random.default_rng(5623 + i)
        time = dt - rng.uniform(-0.022, 0.114 + (0.437 * i), n)
        valid = time > 0
        if not valid.any():
            continue
        p = xyz(
            CROWN_FACE - 0.117 + rng.uniform(-0.18, 0.047, n),
            rng.uniform(-0.492, 0.492, n),
            rng.uniform(3.194, 3.633, n),
        )
        a = rng.uniform(-pi, pi, n)
        vel = xyz(
            rng.uniform(-4.83, -0.684, n),
            np.cos(a) * rng.uniform(1.28, 5.1, n),
            np.sin(a) * rng.uniform(1.32, 4.87, n) + 1.883,
        )
        body = flight(p, vel, np.maximum(0, time), drag=1.65 + i * 1.761, gravity=(0, 0, -10.65))
        phi = a + time * rng.uniform(-21, 21, n)
        axis = normalize(xyz(np.cos(phi), np.cos(phi * 0.539), np.sin(phi)))
        valid &= body[:, 2] > 0.021
        length = rng.uniform(0.031, 0.153, (n, 1)) * np.maximum(
            0.05, 1 - np.maximum(0, time - 0.667)[:, None]
        )
        if i == 0 and valid.any():
            bend = xyz(np.sin(phi), 0, -np.cos(phi)) * 0.031
            lines = np.stack((body - axis * length, body + bend, body + axis * length), axis=1)
            widths = rng.uniform(0.007, 0.017, (n, 1)) * [0.44, 1, 0.223]
            colors = strand_color(rng.choice(STRAW[1:], n))
            parts.append(tubes(lines[valid], widths[valid], colors[valid], M.LEAF, n=4))
        elif valid.any():
            parts.append(
                halos(
                    cam,
                    body[valid],
                    0.058 * np.maximum(0.04, 1 - time[valid] * 0.49),
                    AMBER * 0.959,
                    sides=7,
                    power=2,
                )
            )
    return parts


def dust(t, cam, density=1):
    """World-space pollen with drifting, intermittent highlights."""
    rng = np.random.default_rng(37863)
    n = int(367 * density)
    a = rng.uniform(0, tau, n) + t * 1.371
    pts = rng.uniform((-7, -3.3, -0.23), (7, 5.49, 5.336), (n, 3))
    pts += xyz(0.49 * np.sin(a), 0.261 * np.cos(a), 0.261 * np.sin(a * 1.52))
    peak = (0.5 + 0.5 * np.cos(a * 1.437)) ** 2.12
    return halos(cam, pts, rng.uniform(0.018, 0.056, n), rgb("ffdb83") * peak[:, None] * 1.319, sides=6)


@lru_cache(maxsize=1)
def chick_base():
    pieces = [
        ball((0, 0.042, -0.16), (0.23, 0.238, 0.238), "f3a319", M.SKIN, 36),
        ball((0, -0.061, -0.19), (0.186, 0.163, 0.16), "ffdf7b", M.SKIN, 28),
        ball((0, 0, 0.063), (0.292, 0.257, 0.268), "ffc632", M.SKIN, 42),
    ]
    for s in (-1, 1):
        pieces += [
            ball(
                (s * 0.193, -0.188, 0.013), (0.055, 0.014, 0.026), "ff7750", M.SKIN, 19, (3, 0, s * 39)
            ),
            *[
                ball(
                    (s * (0.193 + 0.013 * j), -0.197 + 0.01 * j, 0.014 + 0.006 * sin(j)),
                    0.008,
                    "ec4d42",
                    M.SKIN,
                    9,
                )
                for j in (-1, 0, 1)
            ],
            tube(
                [
                    (0, -0.018, 0.274),
                    (s * 0.039, 0.013, 0.356),
                    (s * 0.088, 0.045, 0.385),
                    (s * 0.122, 0.049, 0.368),
                ],
                [0.059, 0.039, 0.021, 0.001],
                "fabe32",
                M.HAIR,
                12,
                16,
            ),
        ]
    pieces.append(
        tube(
            [(0, 0.005, 0.298), (0, 0.03, 0.379), (0.02, 0.075, 0.429), (0.004, 0.124, 0.431)],
            [0.042, 0.038, 0.025, 0.001],
            "ffc130",
            M.HAIR,
            12,
            16,
        )
    )
    return merge(pieces)


def chick(t):
    """The tiny passenger wakes up when the cargo lurches, then chirps twice."""
    age = t - 21.15
    face = blink(t, 21.34, 22.407, 23.364, duration=0.145)
    chirp = blink(t, 21.735, 22.81, duration=0.227)
    turn = curve(
        age, (-0.17, -22), (0.412, -41), (0.97, -41), (1.228, -19), (1.5, -19), (1.727, 2), (2.32, 3)
    )
    lift = curve(
        age,
        (-0.2, -0.54),
        (0.14, -0.342),
        (0.387, 0.085),
        (0.554, -0.018),
        (0.733, 0.028),
        (1.24, 0),
        (1.51, -0.034),
        (1.689, 0.059),
        (1.878, 0.012),
        (2.475, 0),
    )
    tilt = curve(
        age, (-0.07, 0), (0.38, -16), (0.871, -10), (1.191, 7), (1.39, 3), (1.688, 1), (1.974, -13)
    )
    parts = [chick_base()]
    for s in (-1, 1):
        x = s * 0.112
        h = 1 - face * 0.978
        parts += [
            ball((x, -0.237, 0.066), (0.054, 0.038, 0.067 * h), "251126", M.GEM, 23, (-4, 0, s * 17)),
            ball((x - 0.013, -0.273, 0.086), (0.014, 0.007, 0.015), "fff5dd", M.GLOW, 13)
            if h > 0.41
            else ball((x, -0.23, 0.066), 0.004, "2a1218", M.SKIN, 8),
            ball(
                (s * 0.217, 0.008, -0.141),
                (0.085, 0.12, 0.166),
                "f68f1d",
                M.SKIN,
                26,
                (-23, -s * (14 + 49 * chirp), s * 11),
            ),
        ]
    pieces = [
        ball((0, -0.251, 0.002), (0.077, 0.105, 0.038), "ff7716", M.SKIN, 26, (5, 0, 0)),
        ball(
            (0, -0.284, -0.014 - 0.04 * chirp),
            (0.061, 0.062, 0.015 + 0.036 * chirp),
            "8b3622",
            M.LEATHER,
            22,
        ),
        ball(
            (0, -0.257, -0.03 - 0.074 * chirp),
            (0.068, 0.086, 0.029),
            "ed6421",
            M.SKIN,
            24,
            (2 + 18 * chirp, 0, 0),
        ),
    ]
    return merge(parts + pieces).place(
        (CATCH - 0.047, -0.21, 3.879 + lift + 0.025 * chirp), (7 * chirp - 3, tilt, turn), 0.94
    )
