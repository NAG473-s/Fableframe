# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Crossing, fracture, flood and wakes at the old ford."""

from functools import lru_cache
from math import cos, sin, tau

import numpy as np

from examples.hay_bridge.joinery import block, bunch
from fableframe.animation import ease
from fableframe.effects import flight, halos, streaks
from fableframe.geometry import Material as M
from fableframe.geometry import (
    hoop,
    merge,
    rgb,
    surface,
    tube,
    tubes,
    xyz,
)

from .moor import LANTERNS, OAK, SLATE

CRACK = 58.215
DROP = 44.09
COIN_FALL = (1.61, -1.23)
LOW = -1.39


def surge(t):
    return ease(t, 54.69, 59.8) * (1 - ease(t, 68, 88) * 0.69)


def level(t):
    return LOW + surge(t) * 1.107


def waves(x, y, t):
    # Advect the short-wave crests with the faster midstream current.
    s = surge(t)
    a = x - 0.69 * t - 1.01 * max(0, t - 54.69) * s
    b = np.sin(a * 3.23 + y * 2.7 + t * 0.85)
    c = np.cos(x * 7.37 - y * 5.31 - t * 5.6)
    return level(t) + (0.016 + 0.077 * s) * (
        b
        + 0.37 * c
        + 0.52 * np.cos(5.43 * y - 3.59 * a + 0.81 * b)
        + 0.218 * np.sin(12 * a + 18.19 * y + 3.03 * c)
    )


@lru_cache(maxsize=25)
def plank(i):
    rng = np.random.default_rng(i + 7462)
    colour = rng.choice(["865a42", "88583e", "956445", "64493e", "79513b"])
    fragments = [block((0, 0, -0.071), (2.58 + 0.029 * cos(i), 0.267, 0.128), colour, M.STONE, 0.016)]
    for sign in (-1, 1):
        for y in (-0.074, 0.074):
            fragments.append(
                block((1.11 * sign, y, -0.006), (0.031, 0.031, 0.023), SLATE, M.METAL, 0.007)
            )
    x = np.linspace(-1.22, 1.22, 12)
    path = xyz(
        x,
        np.linspace(-0.1, 0.1, 5)[:, None]
        + 0.007 * np.sin(5.12 * x + i)
        + rng.normal(0, 0.002, (5, 12)),
        -0.007,
    )
    fragments.append(
        tubes(
            path,
            rng.uniform(0.00074, 0.00232, (5, 12)),
            rgb("402a26") * rng.uniform(0.73, 2.1, (5, 1)),
            M.MATTE,
            4,
        )
    )
    return merge(fragments)


@lru_cache(maxsize=1)
def shore():
    parts = []
    for x, y, z in LANTERNS:
        parts.append(block((x, y, -0.522), (0.211, 0.224, 3.18), OAK, M.STONE, 0.023))
        parts.append(block((x, y, z - 0.033), (0.285, 0.3, 0.071), SLATE, M.METAL))
        for h in (0.791, 0.91, 0.98):
            parts.append(hoop((x, y, h), (0.139, 0.134), 0.024, "8d704b", M.FABRIC, n=14, sides=7))
        y2 = -2.068 if y < 0 else 0.719
        parts.append(block((x, y2, -0.68), (0.172, 0.201, 3.0), OAK, M.STONE))
        for h in (0.495, 0.681):
            parts.append(hoop((x, y2, h), (0.121, 0.122), 0.036, "917254", M.FABRIC, n=14, sides=7))
        for z in (0.5, 0.68):
            parts.append(
                tube(
                    [(x, y, z + 0.25), (x, (y + y2) * 0.5, z - 0.102), (x, y2, z)],
                    0.035,
                    "8e7154",
                    M.FABRIC,
                    n=8,
                    steps=17,
                )
            )
        parts.append(
            block((x * 0.86, (y + y2) * 0.5, -0.229), (0.211, abs(y - y2) + 0.32, 0.206), OAK, M.STONE)
        )
        parts.append(
            block(
                (x * 0.86, y2, -0.327), (0.136, 0.83, 0.192), OAK, M.STONE, rot=(39 * np.sign(y2), 0, 0)
            )
        )
    for i in range(-12, 13):
        if not -7 <= i <= 2:
            parts.append(
                plank(i).place(
                    (0.021 * sin(i * 7), 0.28 * i, -0.001 + 0.003 * sin(i * 3)),
                    (0.83 * sin(i), 0.26 * cos(0.6 * i), 0.32 * cos(i)),
                )
            )
    return merge(parts)


def breakaway(t):
    debris = []
    for i in range(-7, 3):
        lag = 0.057 * abs(i + 3)
        age = max(0, t - CRACK - lag)
        drop = 4.905 * age**2
        y = 0.28 * i
        free = level(t)
        if -drop < free:
            u = age - (-free / 4.905) ** 0.5
            z = free + 0.079 * sin(7 * u + i) - 0.19 * np.sin(10.2 * u) * np.exp(-2 * u)
            x = (1.75 + 0.23 * cos(i * 7)) * u
            rot = (67 * sin(i + 6) * np.exp(-u), 11 * sin(t * 4.09 + i), i * 3 + 29 * u * sin(i - 0.5))
        else:
            x = age * 0.39 * cos(i)
            z = -drop
            rot = (age * (i + 4) * 107, age * sin(i) * 49, age * 18 * cos(i))
        if x < 16.2:
            debris.append(plank(i).place((x, y, z), rot))
    # Split the two rails at the failing pier. The free ends hang in the current.
    for sign in (-1, 1):
        x = 1.28 * sign
        for z in (0.49, 0.684):
            for y0, ym in ((-2.068, -0.69), (0.719, -0.68)):
                f = np.linspace(0, 1, 18)
                h = ease(t, CRACK + 0.14, CRACK + 0.74)
                y = y0 + (ym - y0) * f * (1 - 0.59 * h)
                sway = (0.124 * sin(t * 5 + sign + z) + 0.513) * h * f**1.84
                rope = z - 0.28 * f * (2 - f) - h * (0.97 + 0.16 * cos(y0 + t * 5)) * f**1.55
                debris.append(tube(xyz(x + sway, y, rope), 0.035, "99734b", M.FABRIC, 8))
        for from_y, end_y in ((-2.09, -0.702), (0.76, -0.702)):
            a = ease(t, CRACK, CRACK + 0.319) * (0.989 if from_y < 0 else -0.989)
            rod = block((0, (end_y - from_y) / 2, 0), (0.171, abs(end_y - from_y), 0.191), OAK, M.STONE)
            debris.append(rod.place((x * 0.849, from_y, -0.236), (-np.degrees(a), 0, 0)))
    return merge(debris)


@lru_cache(maxsize=1)
def intact():
    return breakaway(0)


def bridge(t):
    return merge([shore(), intact() if t < CRACK else breakaway(t)])


def spill(t, camera, point, start, n, scale):
    rng = np.random.default_rng(int(start * 451))
    age = t - start - rng.uniform(-0.011, 0.086, n)
    a = rng.uniform(0, tau, n)
    r = rng.uniform(0.61, 1.92, n) * scale
    speed = xyz(r * np.cos(a) + 0.21 * surge(t), r * np.sin(a), rng.uniform(0.8, 2.93, n) * scale)
    pt = flight(point, speed, age)
    ok = (age >= 0) & (pt[:, 2] > level(t) - 0.05)
    if not np.any(ok):
        return merge([])
    x = pt[ok]
    colours = rng.uniform(0.27, 1.34, n)[ok, None] * rgb("9ae0e3")
    return merge(
        [
            bunch(x, rng.uniform(0.003, 0.011, n)[ok, None] * scale, colours, M.WATER, 8),
            streaks(
                camera, flight(point, speed[ok], age[ok] - 0.031), x, 0.0063 * scale, colours * 0.57
            ),
            halos(camera, x, 0.016 * scale, colours * 0.39, power=1, sides=6),
        ]
    )


def current(t, camera):
    x = np.r_[-65, -30, -16, np.linspace(-12, 12, 309), 16, 30, 65][None, :]
    y = np.linspace(-4.38, 4.38, 115)[:, None]
    s = surge(t)
    z = waves(x, y, t)
    if DROP <= t < DROP + 1.62:
        age = t - DROP
        d = np.hypot(x - COIN_FALL[0] - 0.21 * age, y - COIN_FALL[1])
        z += (
            0.051
            * np.cos((d - 0.93 * age) * 29)
            * np.exp(-(((d - 0.93 * age) / 0.159) ** 2) - 2.19 * age)
        )
    light = np.clip((z - level(t)) / (0.027 + s * 0.107), 0, 2.7) ** 2
    tint = rgb("0e454f") + light[..., None] * rgb("327a82") * (0.36 + 0.36 * s)
    pieces = [surface(xyz(x, y, z), tint, M.WATER)]
    rng = np.random.default_rng(4137)
    a = (rng.uniform(-14, 14, 907) + t * (0.86 + s * 0.111) + 3.19 * max(0, t - 54) * s + 14) % 28 - 14
    b = rng.uniform(-3.41, 3.41, len(a))
    f = rng.uniform(0, tau, len(a))
    pulse = (0.5 + 0.5 * np.cos(t * 4.83 + f)) ** 5
    p = xyz(a, b, waves(a, b, t) + 0.018)
    pieces.append(
        halos(
            camera,
            p,
            rng.uniform(0.071, 0.23, len(a)),
            rgb("9ed8e8") * (0.026 + 0.412 * pulse[:, None]),
            power=1,
            sides=7,
            aspect=0.134,
        )
    )
    if DROP - 0.04 < t < DROP + 1.03:
        pieces.append(spill(t, camera, (*COIN_FALL, level(t)), DROP, 128, 0.72))
    if 58.26 < t < 68.05:
        for i in range(10):
            if i < 7:
                onset = 58.38 + 0.063 * i
                pt = (-1.12 + 0.41 * i, -0.37 + 0.33 * sin(i * 8), level(t))
            else:
                onset = 60.16 + 0.073 * (i - 7)
                pt = (0.38 + 0.31 * (i - 7), -0.51, level(t))
            if onset - 0.04 < t < onset + 1.25:
                pieces.append(spill(t, camera, pt, onset, 129, 1.5 if i >= 7 else 1.07))
    return merge(pieces)
