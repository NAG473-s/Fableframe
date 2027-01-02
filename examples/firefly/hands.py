# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Mira's palm, finger surfaces and the precise spot she checks for the landing."""

from functools import lru_cache

import numpy as np

from fableframe import SurfacePin, merge
from fableframe.biped import FINGERS
from fableframe.geometry import Material as M
from fableframe.geometry import normalize, rgb, spline, surface, transform, xyz
from fableframe.groom import frames

from .portrait import SKIN, mix, smooth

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
    # Keep the landing patch intact, then draw the outer rim back to
    # the shorter outer metacarpals and over the sides of the hand.
    chart = xyz(x, y, z)
    row0 = 12
    theta0 = np.abs(np.sin(theta))
    n = smooth((theta0 - 0.259) / 0.70) * 11.3
    row = np.arange(row0, len(z))[:, None]
    src = row + n * (1 - smooth((row - row0) / 29))
    cut = src.astype(int).clip(0, len(z) - 2)
    cols = np.arange(113)

    def sample(data):
        return data[cut, cols] + (data[cut + 1, cols] - data[cut, cols]) * (src - cut)[..., None]

    return surface(sample(chart), sample(tint), M.SKIN, closed=True)


@lru_cache(maxsize=1)
def nail_chart():
    """Rest coordinates on the dorsal seam, running from cuticle to free edge."""
    s = np.linspace(-1, 1, 31)[None]
    t = np.linspace(0, 1, 27)[:, None]
    # At the corners the cuticle and leading edge turn toward each other.
    # Work in stations along the curved finger and wrap past its UV seam.
    along = 6.289 + 2.141 * t + (0.32 - 0.578 * t) * (0.41 * s**2 + 0.59 * s**6)
    across = s * (0.697 + 0.045 * t - 0.066 * (2 * t - 1) ** 4)
    ramp = smooth(t / 0.145)
    side = smooth((1 - abs(s)) / 0.198)
    end = smooth((1 - t) / 0.112)
    # The rim sinks just below the skin, the centre carries a soft highlight.
    lift = -0.00013 + ramp * side * end * (0.000354 + 0.000239 * (1 - s**2) + 0.000091 * t)
    moon = smooth((0.212 - t - 0.092 * s**2) / 0.115)
    white = smooth((t - 0.798 + 0.032 * s**2) / 0.079)
    base = rgb("c7715e") + ramp[..., None] * (rgb("e48d77") - rgb("c7715e"))
    dye = base + np.array([0.082, 0.073, 0.053]) * moon[..., None]
    dye += (rgb("f8c492") - dye) * white[..., None]
    uv = np.stack((0.224 + 0.103 * (1 - side * end * ramp), 0.079 + 0.122 * white), -1)
    return along, across, lift, dye, uv


def nail(finger):
    """Raise a curved nail directly out of the last phalanx."""
    along, across, lift, dye, uv = nail_chart()
    # Follow the same triangle diagonal as the shaft. Interpolate the
    # surface position and its normal, including the seam on the back.
    rows, cols = finger.shape[:2]
    i, j = along * ((rows - 1) / 10), (across / (2 * np.pi) % 1) * (cols - 1)
    a, b = i.astype(int), j.astype(int)
    u, v = i - a, j - b
    upper = u + v > 1
    step = upper.astype(int)
    corner = finger[a + step, b + step]
    p = (finger[a + 1, b] - corner) * np.where(upper, 1 - v, u)[..., None]
    p += (finger[a, b + 1] - corner) * np.where(upper, 1 - u, v)[..., None]
    p += corner
    normal = normalize(np.cross(*np.gradient(p, axis=(1, 0))))
    return surface(p + normal * lift[..., None], dye, M.COMPLEXION, uv=uv)


@lru_cache(maxsize=2)
def openings(side):
    """Split the rim into four holes with three curved webs in wrist space."""
    rows = palm(side).vertices.reshape(-1, 113, 12)
    rim = rows[0, :112].astype(float)
    mids = np.linspace(0, 1, 9)[1:8, None]

    def web(a, b):
        arc = rim[a] * (1 - mids) + rim[b] * mids
        arc[:, 2] -= 0.0038 * np.sin(np.pi * mids[:, 0])
        arc[:, 3:6] = normalize(
            xyz(0 * mids[:, 0], np.sign(rim[a, 1] - rim[b, 1]) * 0.96 * np.cos(np.pi * mids[:, 0]), -1)
        )
        arc[:, 6:9] *= 1 - 0.127 * np.sin(np.pi * mids) ** 2
        return arc

    seam = np.vstack((rim, web(56, 0), web(12, 44), web(68, 100)))
    # Ring traversal follows the phalanx from dorsal to palmar surface.
    # Adjacent loops walk the same web in opposite directions.
    paths = [
        np.r_[68:101, 132:125:-1],
        np.r_[56:69, 126:133, 100:112, 0, 118:111:-1],
        np.r_[0:13, 119:126, 44:57, 112:119],
        np.r_[12:45, 125:118:-1],
    ]
    order = np.stack([r[(j - np.arange(41)) % 40] for r, j in zip(paths, (27, 26, 6, 5), strict=True)])
    if side < 0:
        order = order[::-1]
    rings = seam[order]
    # Rays from the web into the base of each finger start on opposite
    # sides. Round the dorsal knuckles before joining the finger shafts.
    middle = rings[:, :-1, 0].mean(axis=1, keepdims=True)
    split = np.sign(middle - rings[..., 0])
    web_weight = np.sin(np.pi * ((order - 112) % 7 + 1) / 8)
    web_weight *= order >= 112
    q = np.isin(order, (0, 12, 44, 56, 68, 100))
    web_weight = np.where(web_weight > 0, 0.622 + 0.378 * web_weight, q * 0.58)
    web_weight = np.maximum(web_weight, 0.253 * (np.roll(q, 1, axis=1) | np.roll(q, -1, axis=1)))
    tangent = normalize(xyz(split * web_weight, 0 * split, -1 + 0.832 * web_weight))
    return rings, tangent, order


def knuckles(tips, side):
    """Bridge the palm to the first phalanges with a cubic surface."""
    rings, direction, _ = openings(side)
    roots = rings[..., :3]
    end = tips[:, 27]
    t = np.linspace(0, 1, 28)[None, :, None, None]
    span = np.linalg.norm(end - roots, axis=2, keepdims=True)
    start = roots + direction * span * 0.172
    finish = end - normalize(tips[:, 28] - end) * span * 0.329
    u = 1 - t
    return (
        roots[:, None] * u**3
        + 3 * start[:, None] * t * u**2
        + 3 * finish[:, None] * u * t**2
        + end[:, None] * t**3
    )


def join_hand(shafts, skin, wrist, side):
    """Stitch all finger margins to each other and to the posed palm."""
    rings, _, order = openings(side)
    base = rings.copy()
    base[..., :3] = rings[..., :3] @ wrist[:3, :3].T + wrist[:3, 3]
    base[..., 3:6] = rings[..., 3:6] @ wrist[:3, :3].T
    # Reuse the actual world-space rim, including its filtered colour and
    # normals. Two matrix products with different rounding may leave a crack.
    outer = order < 112
    base[outer] = skin.vertices[order[outer]]
    for index, finger in enumerate(shafts):
        grid = finger.vertices.reshape(81, 41, 12)
        # One normal per pole. Drop the zero-area half of each end quad.
        grid[-1, :, 3:6] = normalize(grid[-2, :-1, 3:6].mean(0))
        finger.faces = finger.faces[finger.faces[:, 0] < 80 * 41]
        if index == 4:
            grid[0, :, 3:6] = normalize(grid[1, :-1, 3:6].mean(0))
            finger.faces = finger.faces[finger.faces[:, 1] >= 41]
            continue
        row = base[index]
        s = smooth(np.linspace(0, 1, 6)[:, None])
        grid[:6, :, 3:6] = normalize(mix(row[:, 3:6], grid[:6, :, 3:6], s))
        grid[:6, :, 6:9] = mix(row[:, 6:9], grid[:6, :, 6:9], s)
        grid[0] = row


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
        if thumb:
            axes = axes @ transform(rot=(0, 0, -side * 43))
        nail_axes.append(axes[:3, 1])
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
    # Let the skin follow a rounder path around the two interphalangeal joints.
    for _ in range(5):
        paths[:, 26:39] = (paths[:, 25:38] + 2 * paths[:, 26:39] + paths[:, 27:40]) * 0.25
    back, across = frames(paths[:, ::-1], normal=nail_axes)
    back = back[:, ::-1, None, :]
    across = across[:, ::-1, None, :]
    a = np.linspace(-np.pi, np.pi, 41)[None]
    u = np.linspace(0, 10, paths.shape[1])[:, None]
    pad = np.maximum(0, np.cos(a))
    width = spline([0.0, 1.063, 1.293, 1.094, 1.165, 1.008, 1.026, 1.008, 0.95, 0.604, 0.0], len(u))
    width = width[:, None]
    bump = np.exp(-(((u - 3.99) / 0.44) ** 2)) + 0.71 * np.exp(-(((u - 6) / 0.36) ** 2))
    fold = sum(
        np.exp(-(((u - v - 0.11 * np.sin(a) ** 2) / span) ** 2))
        for v, span in ((2.39, 0.129), (3.85, 0.157), (4.11, 0.127), (6.07, 0.136))
    )
    fold *= pad**2
    pulp = 0.171 * np.exp(-(((u - 7.72) / 0.87) ** 2))
    profile = (0.881 + 0.06 * bump + pulp * pad - 0.027 * fold) * width
    across_offset = across * (np.sin(a) * width)[..., None]
    depth = back * (np.cos(a) * profile)[..., None]
    points = paths[:, :, None, :] + radii[:, None, None, None] * (across_offset - depth)
    pink = np.minimum(1, bump * 0.63 + 4 * pulp + np.clip((u - 7) / 3, 0, 1))
    dye = rgb(SKIN) + np.array([0.129, 0.064, 0.04]) * pad[..., None]
    dye = dye + np.array([0.059, -0.022, -0.005]) * pink[..., None]
    dye *= 1 - 0.46 * fold[..., None]
    wrist = pose.matrix("wrist" + suffix)
    finger = (points[:4] - wrist[:3, 3]) @ wrist[:3, :3]
    bridge = knuckles(finger, side)
    points[:4, :28] = bridge @ wrist[:3, :3].T + wrist[:3, 3]
    parts.extend(nail(grid) for grid in points)
    shafts = [surface(grid, dye, M.SKIN, closed=True) for grid in points]
    join_hand(shafts, skin, wrist, side)
    parts.extend(shafts)
    return merge(parts)
