# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""King Mallow's deep eye sockets, high cheekbones and smiling muzzle."""

from functools import lru_cache

import numpy as np

from fableframe.geometry import Material as M
from fableframe.geometry import ball, merge, rgb, spline, surface, xyz

from .features import FacePose, blend, brow, bump, mouth, open_features, orbital

PROFILE = spline(
    [
        (-1.025, 0.01, 0.01, -0.18),
        (-0.98, 0.342, 0.314, -0.189),
        (-0.899, 0.531, 0.448, -0.128),
        (-0.772, 0.716, 0.602, -0.085),
        (-0.611, 0.876, 0.717, -0.036),
        (-0.412, 0.961, 0.822, -0.005),
        (-0.144, 0.993, 0.884, 0.002),
        (0.115, 0.96, 0.881, 0.024),
        (0.343, 0.904, 0.82, 0.039),
        (0.63, 0.78, 0.712, 0.058),
        (0.821, 0.593, 0.534, 0.058),
        (0.98, 0.288, 0.269, 0.032),
        (1.02, 0.007, 0.007, 0.012),
    ],
    320,
)


def shape(z):
    return [np.interp(z, PROFILE[:, 0], col) for col in PROFILE.T[1:]]


def sculpt(x, z):
    width, r, off = shape(z)
    a = abs(x)
    front = r * np.sqrt(1 - np.minimum(0.9999999, a / width) ** 2.32) - off
    ridge = 0.075 * bump(a, z, 0.377, 0.238, 0.287, 0.128) - 0.044 * bump(
        a, z, 0.382, 0.021, 0.236, 0.146
    )
    nose = 0.177 * bump(x, z, 0, -0.224, 0.17, 0.117) + 0.065 * bump(x, z, 0, -0.058, 0.113, 0.22)
    nose += 0.096 * bump(a, z, 0.119, -0.24, 0.081, 0.09)
    nose -= 0.038 * bump(a, z, 0.091, -0.271 + 0.11 * (a - 0.091), 0.033, 0.021)
    cheek = 0.13 * bump(a, z, 0.54, -0.284, 0.246, 0.209) + 0.052 * bump(
        a, z, 0.319, -0.161, 0.264, 0.122
    )
    muzzle = 0.107 * bump(x, z, 0, -0.469, 0.423, 0.204) + 0.067 * bump(x, z, 0, -0.68, 0.342, 0.233)
    chin = 0.064 * bump(x, z, 0, -0.813, 0.446, 0.113)
    return front + ridge + nose + cheek + muzzle + chin


@lru_cache
def portrait():
    theta = np.linspace(-np.pi, np.pi, 273)
    z = np.linspace(-1.0249, 1.0199, 169)[:, None]
    width, radius, off = shape(z)
    x = width * np.sin(theta)
    y = np.where(np.cos(theta) > 0, -sculpt(x, z), off - radius * np.cos(theta))
    tint = 0.75 * bump(abs(x), z, 0.561, -0.289, 0.227, 0.162) + 0.61 * bump(
        x, z, 0, -0.221, 0.179, 0.119
    )
    colors = blend(rgb("7946bd"), rgb("e5608c"), tint * (y < 0))
    shade = 0.48 * bump(abs(x), z, 0.357, 0.14, 0.278, 0.14)
    shade += 0.31 * bump(x, z, 0, -0.337, 0.19, 0.05) + 0.26 * bump(x, z, 0, -0.715, 0.4, 0.14)
    colors *= 1 - (shade * (y < 0))[..., None]
    skin = surface(xyz(x, y, z), colors, M.SKIN, closed=True)
    left, right, lips = open_features(
        skin,
        theta,
        z.ravel(),
        (
            (-0.886, -0.056, -0.218, 0.321),
            (0.056, 0.886, -0.218, 0.321),
            (-0.994, 0.994, -0.808, -0.223),
        ),
    )
    parts = [skin]
    for side in (-1, 1):
        angle = np.linspace(0, 2 * np.pi, 27)
        r = np.array([0.008, 0.55, 1.0])[:, None]
        x = side * (0.091 + r * 0.036 * np.cos(angle))
        z = -0.271 + r * 0.016 * np.sin(angle) + 0.11 * (abs(x) - 0.091)
        colors = blend(rgb("291330"), rgb("672e5e"), r * r)
        parts.append(surface(xyz(x, -sculpt(x, z) - 0.003, z), colors, M.SKIN))
        for a, b, r in [
            (0.127, 0.547, 0.038),
            (0.241, 0.611, 0.041),
            (0.329, 0.515, 0.026),
            (0.639, -0.243, 0.025),
            (0.613, -0.308, 0.017),
            (0.696, -0.284, 0.018),
        ]:
            parts.append(
                ball(
                    (side * a, -sculpt(a, b) + 0.004, b),
                    (r, 0.43 * r, 1.21 * r),
                    "a765d0" if b > 0 else "dc6997",
                    M.SKIN,
                    n=16,
                    rot=(0, side * 23, 0),
                )
            )
    return merge(parts), left, right, lips


def face(actor):
    rig = FacePose(actor)
    skull, left, right, lips = portrait()
    parts = [skull, *mouth(rig, lips, sculpt)]
    for side, rim in [(-1, left), (1, right)]:
        parts += orbital(side, rig, rim, sculpt)
        parts += brow(side, rig, sculpt)
    return merge(parts)
