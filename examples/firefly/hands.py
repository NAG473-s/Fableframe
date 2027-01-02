# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Mira's palm, finger surfaces and the precise spot she checks for the landing."""

from functools import lru_cache

import numpy as np

from fableframe import SurfacePin, merge
from fableframe.biped import FINGERS
from fableframe.geometry import Material as M
from fableframe.geometry import rgb, spline, surface, transform, xyz
from fableframe.groom import frames

from .portrait import SKIN

# The centre of the beetle stays a little above the landing patch.
PERCH = (0, -0.0338, -0.070)


@lru_cache(maxsize=1)
def landing_patch():
    """Find the point on the skin beneath the perch in wrist space."""
    mesh = palm(1)
    pin = SurfacePin.cast(mesh, PERCH, (0, 1, 0), reach=0.034)
    if pin is None:
        raise ValueError("The landing site must be on the palm")
    return tuple(pin.point(mesh))


@lru_cache(maxsize=2)
def palm(side):
    # The metacarpals broaden towards the knuckles. Cup the hand and
    # sculpt the two muscle pads into the same surface as the wrist.
    z, rx, ry = spline(
        [
            (-0.102, 0.004, 0.003),
            (-0.093, 0.029, 0.009),
            (-0.085, 0.042, 0.013),
            (-0.068, 0.045, 0.018),
            (-0.046, 0.043, 0.020),
            (-0.022, 0.035, 0.021),
            (0, 0.030, 0.023),
            (0.023, 0.031, 0.023),
        ],
        67,
    ).T[:, :, None]
    theta = np.linspace(-np.pi, np.pi, 113)[None]
    x = rx * np.sin(theta)
    y = -ry * np.cos(theta)
    u = side * x
    v = -z
    muscle = np.exp(-(((u - 0.022) / 0.016) ** 2 + ((v - 0.038) / 0.031) ** 2))
    edge = np.exp(-(((u + 0.029) / 0.015) ** 2 + ((v - 0.044) / 0.029) ** 2))
    base = np.exp(-(((v - 0.078 + 0.17 * u) / 0.009) ** 2))
    inside = np.maximum(0, np.cos(theta))
    y -= inside * (0.009 * muscle + 0.005 * edge + 0.003 * base)
    y -= (u / 0.043) ** 2 * np.minimum(0.006, v * 0.12).clip(0)
    # Curved transverse crease, life line and two faint wrist folds.
    fold = np.exp(-(((v - 0.067 + 0.115 * u + 5 * u * u) / 0.00125) ** 2))
    fold += np.exp(-(((u - 0.008 - 14 * (v - 0.045) ** 2) / 0.0014) ** 2)) * np.exp(
        -(((v - 0.043) / 0.024) ** 4)
    )
    fold += 0.6 * np.exp(-(((v - 0.005 + u * 0.039) / 0.001) ** 2))
    y += 0.00054 * fold * inside
    # Blend thumb web into the heel of the hand. Low ridges follow the
    # metacarpals over the back of the hand as far as the wrist.
    web = np.exp(-(((u - 0.039) / 0.012) ** 2 + ((v - 0.042) / 0.025) ** 2))
    x += 0.0071 * side * web
    y -= 0.011 * web
    tendons = sum(
        np.exp(-(((u - lane * (0.012 + v * 0.123)) / 0.00473) ** 2)) for lane in (-1.5, -0.5, 0.5, 1.5)
    )
    tendons *= np.exp(-(((v - 0.043) / 0.030) ** 2))
    y += 0.00155 * tendons * np.maximum(0, -np.cos(theta))
    base = rgb(SKIN) + inside[..., None] * np.array([0.137, 0.081, 0.052])
    base = base + (edge + web + muscle)[..., None] * np.array([0.038, -0.018, -0.009])
    tint = base * (1 - 0.23 * fold[..., None] * inside[..., None])
    return surface(xyz(x, y, z), tint, M.SKIN, closed=True)


@lru_cache(maxsize=1)
def nail():
    u = np.linspace(-1, 1, 21)[None]
    v = np.linspace(0, 1, 19)[:, None]
    x = u * (0.626 - 0.092 * (1 - v) ** 3)
    y = 0.704 + 0.226 * (1 - u * u) - 0.16 * (v - 0.47) ** 2
    z = 1.643 - 1.55 * v + 0.216 * u * u * (2 * v - 1)
    color = rgb("dc886e") + (rgb("ffdab5") - rgb("dc886e")) * np.clip((v - 0.79) * 7, 0, 1)[..., None]
    color += np.array([0.1, 0.065, 0.041]) * np.exp(-(((v - 0.12) / 0.095) ** 2))[..., None]
    return surface(xyz(x, y, z), color, M.SKIN)


def hand(pose, sign, footprints=None):
    suffix = "." + sign
    side = 1 if sign == "L" else -1
    skin = palm(side).moved(pose.matrix("wrist" + suffix))
    if sign == "L" and footprints is not None:
        # Keep tiny contact shadows inside the skin pass. They dissipate
        # as each foot lifts between steps. Never edit the cached hand.
        shade = np.zeros(len(skin.vertices))
        up = -pose.matrix("wrist.L")[:3, 1]
        for tip in footprints:
            relative = skin.vertices[:, :3] - tip
            height = relative @ up
            lateral = np.maximum(0, np.sum(relative**2, axis=1) - height**2)
            shade += np.exp(-lateral / 0.00242**2 - (height / 0.0019) ** 2)
        skin.vertices[:, 6:9] *= 1 - 0.67 * np.minimum(1, shade)[:, None]
    parts = [skin]
    # Loft a single continuous surface per digit. Transport from the nail
    # backwards so the fleshy pads and transverse creases always face inward.
    paths, nail_axes = [], []
    radii = np.array([0.00864, 0.00894, 0.00843, 0.00747, 0.01092])
    for digit, size in zip((*FINGERS, "thumb"), radii, strict=True):
        thumb = digit == "thumb"
        base = "palm" if thumb else digit + "Base"
        a, b, c, d = [pose.point(digit + k + suffix) for k in ("1", "2", "3", "Tip")]
        axes = pose.matrix(digit + "3" + suffix)
        axes[:3, 3] = d
        if thumb:
            axes = axes @ transform(rot=(0, 0, -side * 43))
        nail_axes.append(axes[:3, 1])
        parts.append(nail().moved(axes @ transform(scale=size)))
        anchor = pose.point(base + suffix)
        if thumb:
            anchor += (a - anchor) * 0.47
        paths.append(
            [
                anchor,
                a * 0.72 + anchor * 0.28,
                a,
                a * 0.51 + b * 0.49,
                b,
                b * 0.51 + c * 0.49,
                c,
                c * 0.32 + d * 0.68,
                d,
                d - size * 0.631 * axes[:3, 2],
                d - size * 0.832 * axes[:3, 2],
            ]
        )
    paths = spline(np.swapaxes(paths, 0, 1), 81).swapaxes(0, 1)
    back, across = frames(paths[:, ::-1], normal=nail_axes)
    back = back[:, ::-1, None, :]
    across = across[:, ::-1, None, :]
    a = np.linspace(-np.pi, np.pi, 25)[None]
    u = np.linspace(0, 10, paths.shape[1])[:, None]
    pad = np.maximum(0, np.cos(a))
    width = spline([0.0, 1.063, 1.293, 1.094, 1.165, 1.008, 1.026, 1.008, 0.95, 0.604, 0.0], len(u))
    width = width[:, None]
    bump = np.exp(-(((u - 3.99) / 0.44) ** 2)) + 0.71 * np.exp(-(((u - 6) / 0.36) ** 2))
    fold = sum(
        np.exp(-(((u - v - 0.11 * np.sin(a) ** 2) / span) ** 2))
        for v, span in ((2.39, 0.079), (3.85, 0.097), (4.11, 0.066), (6.07, 0.083))
    )
    fold *= pad**2
    pulp = 0.171 * np.exp(-(((u - 7.72) / 0.87) ** 2))
    profile = (0.881 + 0.06 * bump + pulp * pad - 0.129 * fold) * width
    across_offset = across * (np.sin(a) * width)[..., None]
    depth = back * (np.cos(a) * profile)[..., None]
    points = paths[:, :, None, :] + radii[:, None, None, None] * (across_offset - depth)
    pink = np.minimum(1, bump * 0.63 + 4 * pulp + np.clip((u - 7) / 3, 0, 1))
    dye = rgb(SKIN) + np.array([0.129, 0.064, 0.04]) * pad[..., None]
    dye = dye + np.array([0.059, -0.022, -0.005]) * pink[..., None]
    dye *= 1 - 0.46 * fold[..., None]
    parts.extend(surface(grid, dye, M.SKIN, closed=True) for grid in points)
    return merge(parts)
