# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Shared facial rig. One unit is the radius of the head."""

from functools import lru_cache

import numpy as np

from fableframe.geometry import Material as M
from fableframe.geometry import merge, rgb, surface, tube, xyz


def bump(x, z, x0, z0, a, b):
    return np.exp(-(((x - x0) / a) ** 2) - ((z - z0) / b) ** 2)


def depth(x, z, monster):
    front = 0.895 * np.sqrt(np.maximum(0.001, 1 - x * x - z * z))
    nose = (0.09 if monster else 0.16) * bump(x, z, 0, -0.235, 0.133, 0.107)
    nose += 0.048 * bump(x, z, 0, -0.083, 0.095, 0.23)
    cheek = 0.054 * bump(abs(x), z, 0.46, -0.32, 0.26, 0.23)
    chin = 0.08 * bump(x, z, 0, -0.59, 0.48, 0.36)
    return front + nose + cheek + chin


@lru_cache
def skull(monster):
    skin = "8043bc" if monster else "f39e72"
    blush = "cd5088" if monster else "f45248"
    theta = np.linspace(-np.pi, np.pi, 181)
    angle = np.linspace(-1.57, 1.57, 125)[:, None]
    x, y, z = np.moveaxis(
        xyz(np.cos(angle) * np.sin(theta), -np.cos(angle) * np.cos(theta), np.sin(angle)), 2, 0
    )
    y = np.where(y < 0, -depth(x, z, monster), y * 0.895)
    tint = 0.65 * bump(abs(x), z, 0.53, -0.30, 0.26, 0.16) + 0.50 * bump(x, z, 0, -0.25, 0.125, 0.095)
    tint = np.where(y < 0, tint, 0)[..., None]
    colors = rgb(skin) * (1 - tint) + rgb(blush) * tint
    colors *= 1 - 0.34 * bump(abs(x), z, 0.365, 0.095, 0.3, 0.28)[..., None]
    parts = [surface(xyz(x, y, z), colors, M.SKIN, closed=True)]
    rng = np.random.default_rng(42)
    spots = []
    for side in (-1, 1):
        for k in range(10 if not monster else 4):
            px = side * rng.uniform(0.31, 0.67)
            pz = rng.uniform(-0.381, -0.305)
            spots.append((px, pz, rng.uniform(0.009, 0.018)))
        px = side * 0.079
        spots.append((px, -0.276, 0.025))
    # Flush markings follow the curved cheek instead of casting their own shadows.
    theta = np.linspace(0, 2 * np.pi, 13)
    for px, pz, r in spots:
        radius = np.array([0.01, 1])[:, None] * r
        x = px + radius * np.cos(theta)
        z = pz + radius * np.sin(theta) * (0.40 if r > 0.02 else 0.90)
        tint = ("361445" if monster else "8c3f37") if r > 0.02 else ("592373" if monster else "c46651")
        parts.append(surface(xyz(x, -depth(x, z, monster) - 0.0018, z), tint, M.SKIN))
    return merge(parts)


def eye(side, monster, gaze, blink, mood):
    cx = 0.382 * side
    cz = -0.045 if not monster else -0.005
    width = 0.236 if not monster else 0.241
    height = 0.188 if not monster else 0.182
    u = np.linspace(-0.9999, 0.9999, 49)
    v = np.linspace(-1, 1, 27)[:, None]
    arc = np.sqrt(1 - u * u)
    lift = 0.062 * max(0, mood) if monster else 0.014 * mood
    # Positive mood opens up the villain and relaxes his brows.
    skew = (0.070 * (1 - mood) if monster else 0.019) * side * u
    x = cx + width * u
    middle = cz + skew + lift - blink * (0.075 - 0.062 * u * u)
    top = middle + height * arc * (1 - blink)
    bottom = middle - height * arc * (1 - blink) * 0.83
    z = (top + bottom) * 0.5 + (top - bottom) * 0.5 * v
    y = -depth(x, z, monster) - 0.005 - 0.074 * arc**2 * (1 - v * v) * (1 - blink)
    point = xyz(x, y, z)
    pupil = 0.155 if not monster else 0.175
    ux = (x - cx - gaze[0] + side * 0.023) / pupil
    uy = (z - cz - gaze[1] - lift) / pupil
    coords = np.stack(np.broadcast_arrays(ux, uy), axis=-1)
    parts = []
    if blink < 0.98:
        parts.append(surface(point, "ff880a" if monster else "078797", M.EYE, uv=coords))
    # Eyeliner, warm waterline and sculpted brow.
    w = 0.003 + (0.017 + 0.010 * side * u) * arc
    if monster:
        t = np.linspace(0, 1, 9)[:, None]
        for line, sign in [(top, 1), (bottom, -1)]:
            lid = line + (0.066 + 0.066 * blink) * sign * t * arc
            dep = depth(x, lid, True) + (0.012 + 0.026 * np.sin(np.pi * t) - 0.018 * t) * arc
            parts.append(surface(xyz(x, -dep, lid), "60208d" if sign > 0 else "9643b7", M.SKIN))
    if not monster:
        edge = top + 0.043 * arc
        crease = xyz(x, -depth(x, edge, False) - 0.002, edge)
        parts.append(tube(crease, 0.001 + 0.004 * arc, "b65c4a", M.SKIN, n=6))
        for t in (0.85, 0.97):
            i = int((0.5 + 0.49 * t * side) * (len(u) - 1))
            p = point[-1, i]
            parts.append(
                tube(
                    [
                        p,
                        np.add(p, [0.039 * side, -0.026, 0.018]),
                        np.add(p, [0.054 * side, -0.028, 0.051]),
                    ],
                    [0.008, 0.006, 0.0001],
                    "4f1d20",
                    n=5,
                    steps=8,
                )
            )
    parts.append(tube(point[-1], w, "27132e" if monster else "411721", n=9))
    parts.append(tube(point[0], 0.003 + 0.009 * arc, "4b2070" if monster else "af5042", n=7))
    arch = np.linspace(-1, 1, 19)
    bx = cx + side * arch * (0.306 if monster else 0.229)
    bz = (0.196 if monster else 0.242) + 0.074 * (1 - arch**2)
    if monster:
        bz += (0.123 - 0.12 * mood) * arch + 0.068 * mood
    else:
        bz += -0.064 * arch * mood
    by = -depth(bx, bz, monster) - 0.03
    brow = (0.07 if monster else 0.038) * (0.13 + 0.87 * np.sqrt(1 - arch**2)) * (1 - 0.46 * arch)
    parts.append(
        tube(xyz(bx, by, bz), brow, "281139" if monster else "652427", M.HAIR, n=12, up=(0, 1, 0))
    )
    return parts


def mouth(monster, mood, speech):
    u = np.linspace(-0.999, 0.999, 57)
    v = np.r_[np.linspace(0, 0.68, 19), 0.681, np.linspace(0.72, 1, 7)][:, None]
    w = 0.385 + 0.14 * mood if monster else 0.187 - 0.073 * speech
    arc = np.sqrt(1 - u * u)
    x = w * u
    center = -0.477 + 0.048 * mood if monster else -0.466
    bend = 0.045 + 0.108 * mood if monster else -0.073 * mood
    height = 0.025 + 0.10 * mood + 0.19 * speech if monster else 0.009 + 0.127 * speech
    upper = center + bend * u * u + arc * height * 0.22
    lower = upper - arc * height
    z = upper - arc * height * v
    y = -depth(x, z, monster) - 0.008
    tongue = np.clip((v - 0.72 - u**2 * 0.48) * 23, 0, 1)[..., None]
    color = (1 - tongue) * rgb("320f2a") + tongue * rgb("ef5380")
    if monster:
        teeth = np.clip((0.21 - v) * 36, 0, 1)[..., None] * mood
        color = color * (1 - teeth) + rgb("fff4db") * teeth
    parts = [
        surface(xyz(x, y, z), color),
        tube(xyz(x, y[0], upper), 0.009 + 0.003 * arc, "381129", n=7),
    ]
    if not monster:
        parts.append(tube(xyz(x, y[-1], lower), 0.004 + 0.008 * arc, "b54d46", M.SKIN, n=7))
    else:
        for i in [9, 47]:
            px, py, pz = x[i], y[0, i], upper[i]
            parts.append(
                tube(
                    [
                        (px, py + 0.012, pz + 0.014),
                        (px, py - 0.028, pz - 0.03),
                        (px * 0.96, py - 0.053, pz - 0.103),
                        (px * 0.92, py - 0.056, pz - 0.144),
                    ],
                    [0.036, 0.056, 0.031, 0.001],
                    "fff0c8",
                    steps=14,
                    n=16,
                )
            )
    return parts


def face(monster, *, mood=0, gaze=(0, 0), speech=0, blink=0):
    parts = [skull(monster)]
    for side in (-1, 1):
        parts.extend(eye(side, monster, gaze, blink, mood))
    parts.extend(mouth(monster, mood, speech))
    return merge(parts)
