# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Brin's portrait rig with an asymmetric smile, lashes and layered eyelids."""

from functools import lru_cache

import numpy as np

from fableframe.geometry import Material as M
from fableframe.geometry import ball, merge, rgb, spline, surface, tube, xyz

from .features import FacePose, brow, bump, mouth, open_features, orbital
from .hair import hair

# Horizontal skull sections from chin to crown: elevation, half width, depth, offset.
PROFILE = spline(
    [
        (-1.074, 0.005, 0.009, -0.448),
        (-1.041, 0.194, 0.216, -0.444),
        (-0.997, 0.321, 0.411, -0.332),
        (-0.921, 0.476, 0.595, -0.187),
        (-0.74, 0.646, 0.712, -0.092),
        (-0.53, 0.764, 0.792, -0.042),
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
    d += 0.058 * bump(a, z, 0.332, 0.164, 0.29, 0.121)
    d -= 0.034 * bump(a, z, 0.377, -0.035, 0.256, 0.139)
    d += 0.073 * bump(a, z, 0.516, -0.305, 0.275, 0.187)
    d += 0.021 * bump(a, z, 0.343, -0.204, 0.211, 0.078)
    # Nose bridge, tip and wings.
    d += 0.142 * bump(x, z, 0, -0.165, 0.13, 0.289)
    d += 0.165 * bump(x, z, 0, -0.332, 0.136, 0.106)
    d += 0.099 * bump(a, z, 0.112, -0.364, 0.072, 0.061)
    d -= 0.037 * bump(a, z, 0.091, -0.397 + 0.16 * (a - 0.091), 0.034, 0.017)
    d -= 0.019 * bump(x, z, 0, -0.452, 0.124, 0.052)
    # Philtrum, lips and chin.
    d += 0.011 * bump(a, z, 0.043, -0.489, 0.029, 0.048)
    d += 0.064 * bump(x, z, 0, -0.583, 0.288, 0.144)
    d -= 0.011 * bump(a, z, 0.248, -0.575, 0.043, 0.052)
    d -= 0.009 * bump(x, z, 0, -0.744, 0.148, 0.046)
    d += 0.053 * bump(x, z, 0, -0.858, 0.322, 0.127)
    return d


@lru_cache
def portrait():
    theta = np.linspace(-np.pi, np.pi, 317)
    z = np.linspace(-1.0739, 1.141, 195)[:, None]
    width, radius, offset = shape(z)
    x = width * np.sin(theta)
    y = np.where(np.cos(theta) > 0, -sculpt(x, z), offset - radius * np.cos(theta))
    base = rgb("ec9e82")
    a = abs(x)
    warm = (
        0.536 * bump(a, z, 0.553, -0.329, 0.239, 0.162)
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
    skin = (base * (1 - mix) + rgb("f05b56") * mix) * (1 - shade[..., None])
    parts = [surface(xyz(x, y, z), skin, M.SKIN, closed=True)]
    left, right, lips = open_features(
        parts[0],
        theta,
        z.ravel(),
        (
            (-0.902, -0.077, -0.273, 0.213),
            (0.077, 0.902, -0.273, 0.213),
            (-0.495, 0.495, -0.891, -0.457),
        ),
    )
    rng = np.random.default_rng(42)
    # Fine, nearly flush freckles and nostrils.
    angles = np.linspace(0, np.pi * 2, 15)
    for k in (-1, 1):
        for j in range(32):
            if j:
                px, pz = k * rng.uniform(0.220, 0.686), min(-0.282, rng.normal(-0.339, 0.044))
                rad = rng.uniform(0.002, 0.012)
                col = rng.choice(["c26449", "d47554", "b35e46"])
            else:
                px, pz, rad, col = k * 0.091, -0.397, 0.033, "66232f"
            rr = rad * np.array([0.01, 0.54, 1])[:, None]
            x = px + rr * np.cos(angles)
            z = pz + rr * np.sin(angles) * (0.82 if j else 0.29)
            if not j:
                z += 0.16 * (abs(x) - 0.091)
            parts.append(surface(xyz(x, -sculpt(x, z) - 0.0025, z), col, M.SKIN))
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
    return merge(parts), left, right, lips


def expression(actor, armored=False):
    rig = FacePose(actor)
    skull, left, right, lips = portrait()
    parts = [skull, *mouth(rig, lips, sculpt)]
    for side, rim in [(-1, left), (1, right)]:
        parts += orbital(side, rig, rim, sculpt)
        parts += brow(side, rig, sculpt)
    if not armored:
        parts.append(hair().place((0, 0.024, 0.03), scale=(0.912, 1.028, 0.99)))
    return merge(parts)
