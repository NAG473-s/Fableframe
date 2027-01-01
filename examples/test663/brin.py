# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Brin's portrait rig with an asymmetric smile, lashes and layered eyelids."""

from functools import lru_cache

import numpy as np

from fableframe.geometry import Material as M
from fableframe.geometry import ball, merge, rgb, spline, surface, tube, xyz

from .faces import bump
from .hair import hair

# Horizontal skull sections from chin to crown: elevation, half width, depth, offset.
PROFILE = spline(
    [
        (-1.145, 0.005, 0.009, -0.42),
        (-1.106, 0.215, 0.242, -0.415),
        (-1.035, 0.365, 0.424, -0.331),
        (-0.913, 0.511, 0.611, -0.176),
        (-0.74, 0.673, 0.726, -0.064),
        (-0.53, 0.783, 0.791, -0.042),
        (-0.31, 0.861, 0.859, -0.004),
        (-0.12, 0.889, 0.885, 0.012),
        (0.13, 0.905, 0.94, 0.037),
        (0.367, 0.901, 0.94, 0.062),
        (0.65, 0.827, 0.891, 0.081),
        (0.91, 0.594, 0.68, 0.069),
        (1.07, 0.343, 0.468, 0.068),
        (1.142, 0.008, 0.015, 0.057),
    ],
    320,
)


def shape(z):
    return [np.interp(z, PROFILE[:, 0], col) for col in PROFILE.T[1:]]


def sculpt(x, z):
    w, r, offset = shape(z)
    ratio = np.minimum(0.9999999, abs(x / w))
    d = r * np.sqrt(1 - ratio**2.25) - offset
    a = abs(x)
    # Brow bone, orbital socket, cheek and lower eyelid.
    d += 0.047 * bump(a, z, 0.36, 0.158, 0.32, 0.115)
    d -= 0.065 * bump(a, z, 0.377, -0.035, 0.226, 0.139)
    d += 0.056 * bump(a, z, 0.533, -0.274, 0.25, 0.164)
    d += 0.035 * bump(a, z, 0.347, -0.209, 0.204, 0.062)
    # Nose bridge, tip and wings.
    d += 0.151 * bump(x, z, 0, -0.17, 0.102, 0.314)
    d += 0.177 * bump(x, z, 0, -0.333, 0.128, 0.108)
    d += 0.061 * bump(a, z, 0.118, -0.359, 0.068, 0.071)
    d -= 0.033 * bump(x, z, 0, -0.445, 0.121, 0.043)
    # Philtrum, lips and chin.
    d += 0.023 * bump(a, z, 0.047, -0.478, 0.028, 0.052)
    d += 0.052 * bump(x, z, 0, -0.552, 0.222, 0.063)
    d += 0.046 * bump(x, z, 0, -0.654, 0.194, 0.049)
    d -= 0.023 * bump(x, z, 0, -0.732, 0.186, 0.06)
    d += 0.053 * bump(x, z, 0, -0.895, 0.316, 0.144)
    return d


@lru_cache
def portrait():
    theta = np.linspace(-np.pi, np.pi, 229)
    z = np.linspace(-1.144, 1.141, 167)[:, None]
    width, radius, offset = shape(z)
    x = width * np.sin(theta)
    y = np.where(np.cos(theta) > 0, -sculpt(x, z), offset - radius * np.cos(theta))
    base = rgb("ed9c73")
    a = abs(x)
    warm = (
        0.63 * bump(a, z, 0.529, -0.302, 0.226, 0.153)
        + 0.51 * bump(x, z, 0, -0.343, 0.161, 0.12)
        + 0.30 * bump(x, z, 0, -0.608, 0.235, 0.09)
        + 0.30 * bump(a, z, 0.33, -0.141, 0.272, 0.036)
    )
    shade = (
        0.42 * bump(a, z, 0.36, 0.049, 0.27, 0.112)
        + 0.26 * bump(x, z, 0, -0.437, 0.202, 0.036)
        + 0.16 * bump(x, z, 0, -0.712, 0.20, 0.045)
    )
    mix = warm[..., None] * (y < 0)[..., None]
    skin = (base * (1 - mix) + rgb("ef5d4c") * mix) * (1 - shade[..., None])
    parts = [surface(xyz(x, y, z), skin, M.SKIN, closed=True)]
    rng = np.random.default_rng(42)
    # Fine, nearly flush freckles and nostrils.
    angles = np.linspace(0, np.pi * 2, 15)
    for k in (-1, 1):
        for j in range(32):
            if j:
                px, pz = k * rng.uniform(0.201, 0.676), rng.normal(-0.316, 0.043)
                rad = rng.uniform(0.002, 0.012)
                col = rng.choice(["c26449", "d47554", "b35e46"])
            else:
                px, pz, rad, col = k * 0.088, -0.393, 0.038, "8b3c38"
            rr = rad * np.array([0.01, 1])[:, None]
            x = px + rr * np.cos(angles)
            z = pz + rr * np.sin(angles) * (0.82 if j else 0.29)
            if not j:
                z += 0.009 * np.cos(angles) * k
            parts.append(surface(xyz(x, -sculpt(x, z) - 0.00096, z), col, M.SKIN))
        # Ear anatomy: pinna, helix and concha.
        parts.extend(
            [
                ball(
                    (k * 0.87, 0.009, -0.247),
                    (0.183, 0.132, 0.247),
                    "e47b5c",
                    M.SKIN,
                    n=38,
                    rot=(-11, k * 18, 0),
                ),
                ball((k * 0.907, -0.084, -0.217), (0.102, 0.054, 0.151), "b44838", M.SKIN, n=32),
                ball((k * 0.878, -0.11, -0.269), (0.067, 0.041, 0.087), "ef8e6e", M.SKIN),
            ]
        )
        parts.append(
            tube(
                [
                    (k * 0.847, -0.106, -0.127),
                    (k * 0.925, -0.12, -0.08),
                    (k * 0.994, -0.091, -0.118),
                    (k * 0.987, -0.093, -0.237),
                    (k * 0.943, -0.108, -0.315),
                ],
                [0.01, 0.031, 0.034, 0.023, 0.004],
                "f49a77",
                M.SKIN,
                n=9,
                steps=17,
            )
        )
        parts.append(ball((k * 0.927, -0.098, -0.394), (0.036, 0.024, 0.036), "f9c355", M.METAL, n=20))
    return merge(parts)


def eyes(side, gaze, blink, mood):
    u = np.linspace(-0.9999, 0.9999, 61)
    v = np.linspace(0, 1, 29)[:, None]
    x = side * (0.367 + 0.224 * u)
    arc = np.sqrt(1 - u * u)
    mid = -0.049 + 0.022 * u
    fold = mid - 0.071 * arc
    top = mid + (0.126 + 0.038 * mood) * arc * (1 - 0.18 * u)
    bot = mid - (0.088 + 0.036 * mood) * arc
    top += (fold - top) * blink
    bot += (fold - bot) * blink
    z = bot + v * (top - bot)
    bulge = (0.104 - 0.06 * blink) * arc**2 * (1 - (2 * v - 1) ** 2)
    y = -sculpt(x, z) - bulge - 0.012
    coords = np.stack(
        np.broadcast_arrays((x - side * 0.348 - gaze[0]) / 0.132, (z + 0.026 - gaze[1] * 0.84) / 0.132),
        axis=-1,
    )
    parts = []
    if blink < 0.993:
        parts.append(surface(xyz(x, y, z), "177078", M.EYE, uv=coords))
    for upper, line in [(True, top), (False, bot)]:
        # Rounded lids, bevelled into the orbit. Outer edge terminates inside skin.
        t = np.linspace(0, 1, 9)[:, None]
        height = (0.071 + 0.093 * blink) if upper else -0.047
        lid = line + height * arc * t
        dep = sculpt(x, lid) + (0.012 + 0.031 * np.sin(np.pi * t) - 0.018 * t) * arc
        parts.append(surface(xyz(x, -dep, lid), "ce7055" if upper else "ed8967", M.SKIN))
        parts.append(
            tube(
                xyz(x, -sculpt(x, line) - 0.014, line),
                0.001 + arc * ((0.014 + 0.009 * u) if upper else 0.004),
                "331320" if upper else "914032",
                n=8,
            )
        )
    # Short, tapered lashes.
    for i in (49, 52, 55, 57):
        point = np.array([x[i], -sculpt(x[i], top[i]) - 0.014, top[i]])
        parts.append(
            tube(
                [
                    point,
                    np.add(point, [0.037 * side, -0.028, 0.018]),
                    np.add(point, [0.047 * side, -0.036, 0.05]),
                ],
                [0.009, 0.004, 0.0002],
                "351620",
                n=6,
                steps=7,
            )
        )
    arch = np.linspace(-1, 1, 21)
    a = side * (0.373 + 0.284 * arch)
    z = 0.171 + 0.109 * mood * (0.34 - arch) + 0.057 * (1 - arch**2) + side * mood * 0.021
    b = -sculpt(a, z) - 0.021
    width = (0.007 + 0.035 * np.sqrt(1 - arch**2)) * (1 - 0.59 * arch)
    parts.append(tube(xyz(a, b, z), width, "59201a", M.HAIR, n=12, up=(0, 1, 0), flat=0.63))
    return parts


def lips(mood, speech):
    u = np.linspace(-0.9999, 0.9999, 61)
    v = np.linspace(0, 1, 19)[:, None]
    x = (0.276 - 0.086 * speech) * u
    arc = np.sqrt(1 - u * u)
    cupid = 0.012 * np.exp(-(((abs(u) - 0.25) / 0.25) ** 2))
    line = -0.595 - 0.044 * mood * u**2 + 0.009 * u
    upper = line + (0.013 + speech * 0.044) * arc + cupid
    lower = line - speech * 0.173 * arc
    z = (1 - v) * upper + v * lower
    y = -sculpt(x, z) - 0.011
    tongue = np.clip((v - 0.68 - u**2 * 0.63) * 17, 0, 1)[..., None]
    teeth = np.clip((0.21 - v) * 22, 0, 1)[..., None] * min(1, speech * 3.1)
    color = (1 - tongue) * rgb("3f1323") + tongue * rgb("e5606f")
    parts = [surface(xyz(x, y, z), color * (1 - teeth) + rgb("ffe6d3") * teeth)]
    for sign, edge in ((1, upper), (-1, lower)):
        t = np.linspace(0, 1, 9)[:, None]
        line = edge + arc * sign * t * (0.032 if sign > 0 else 0.047)
        d = sculpt(x, line) + (0.011 + 0.02 * np.sin(t * np.pi) - 0.016 * t) * arc
        color = rgb("b9544a" if sign > 0 else "dc6d5b")
        parts.append(
            surface(
                xyz(x, -d, line), (color * (1 - 0.35 * t) + rgb("e6956e") * 0.35 * t)[:, None], M.SKIN
            )
        )
    return parts


def expression(blink, mood, gaze, speech):
    return merge(
        [
            portrait(),
            *eyes(1, gaze, blink, mood),
            *eyes(-1, gaze, blink, mood),
            *lips(mood, speech),
            hair().place((0, 0.024, 0.03), scale=(0.912, 1.028, 0.99)),
        ]
    )
