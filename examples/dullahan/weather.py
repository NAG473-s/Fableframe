# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""A moon, tumbling mist, a wall of rain, then the first light of dawn."""

from math import tau

import numpy as np

from fableframe import Lighting
from fableframe.animation import ease, track
from fableframe.effects import halos, streaks
from fableframe.geometry import Material as M
from fableframe.geometry import ball, merge, normalize, rgb, xyz

from .beats import SAFE
from .ford import bridge, current
from .moor import banks, distance, fires


def morning(t):
    return ease(t, 69.8, 89.83)


def storm(t):
    return ease(t, 53.42, 55.47) * (1 - ease(t, 65.9, 75.31))


def flash(t):
    return track(
        t,
        (54.83, 0),
        (54.984, 1.14),
        (55.14, 0.239),
        (55.26, 0.621),
        (55.67, 0),
        (58.03, 0),
        (58.19, 0.83),
        (58.45, 0.31),
        (58.78, 0),
        (65.02, 0),
        (65.16, 0.52),
        (65.46, 0),
    )


def mix(a, b, x):
    return (1 - x) * np.array(a) + x * np.array(b)


def heavens(t, camera):
    # The disc and its pitted regolith rotate as one, never following the lens.
    pos = np.array((8.5, 124.0, 35.2))
    sky = ball(pos, 10.05, "ffffff", M.UNLIT, 82)
    v = sky.vertices
    x, y, z = ((v[:, :3] - pos) / 10.05).T
    r = (
        0.847
        - 0.124 * np.sin(7 * x + 1.5 * np.cos(z * 10))
        - 0.13 * np.sin(17 * z + 9 * y) * np.cos(8 * x - 5 * z)
    )
    r += (
        0.085 * np.sin(x * 55 + 13 * y) * np.cos(z * 41)
        + 0.063 * np.sin(z * 61) * np.cos(x * 36)
        + 0.18 * z
    )
    tint = mix((1.29, 1.83, 2.14), (0.43, 0.58, 0.74), storm(t))
    v[:, 6:9] = r[:, None] * tint
    rng = np.random.default_rng(5353)
    a = rng.uniform(-np.pi, np.pi, 1860)
    h = rng.uniform(0.09, 1.04, len(a))
    dots = xyz(np.cos(a), np.sin(a), h) * 153
    c = rng.uniform(0.36, 2.75, len(a)) * (1 - storm(t)) * (1 - morning(t))
    c *= 0.81 + 0.19 * np.sin(t * rng.uniform(1, 2.2, len(a)) + a * 41)
    card = halos(
        camera, dots, rng.uniform(0.03, 0.134, len(a)), c[:, None] * rgb("d1f6ff"), power=1, sides=5
    )
    glow = halos(camera, pos - normalize(pos) * 11, 31, tint * 0.389, sides=32)
    haze = halos(camera, pos - normalize(pos) * 12, 72, tint * 0.077, sides=24)
    return merge([card, sky, glow, haze])


def vapour(t, camera):
    # Screen-facing falloffs have real depth, letting the silhouettes part them.
    rng = np.random.default_rng(5268)
    n = 218
    x = (rng.uniform(-20, 20, n) + 0.18 * t + 20) % 40 - 20
    y = rng.uniform(-27, 27, n)
    z = rng.uniform(0.04, 1.29, n) - 1.51 * (abs(y) < 3.5) + 0.113 * np.cos(t * 1.41 + x)
    d = np.linalg.norm(xyz(x, y, z) - camera.eye, axis=1)
    tint = mix((0.011, 0.026, 0.057), (0.098, 0.053, 0.026), morning(t))
    fog = halos(
        camera,
        xyz(x, y, z),
        rng.uniform(1.33, 6.1, n),
        tint * np.clip((d - 2) / 2.37, 0, 1)[:, None],
        aspect=rng.uniform(0.062, 0.21, n),
        angle=rng.normal(0, 0.041, n),
        sides=10,
    )
    n = 1225
    p = rng.uniform([-7, -12, -0.33], [7, 15, 4.76], (n, 3))
    a = rng.uniform(0, tau, n)
    p += xyz(0.539 * np.cos(t * 0.8 + a), 0.46 * np.cos(t * 1.27 - a), 0.119 * np.sin(t * 1.4 + a))
    d = np.linalg.norm(p - camera.eye, axis=1)
    subject = np.linalg.norm(p - camera.target, axis=1)
    c = np.clip((d - 0.84) / 1.44, 0, 1) * np.clip((10 - d) / 4.3, 0, 1)
    c *= np.clip((subject - 0.54) * 2, 0, 1)
    c *= 0.13 + 0.87 * (0.5 + 0.5 * np.cos(t * 1.94 + a)) ** 3
    c *= 1 - storm(t) * 0.98
    light = np.where((np.sin(a * 6) > 0)[:, None], rgb("ffe588") * 2.83, rgb("79f6fc") * 1.92)
    return merge(
        [
            fog,
            halos(camera, p, rng.uniform(0.004, 0.023, n), light * c[:, None], power=1, sides=7),
            halos(camera, p, 0.074, light * c[:, None] * 0.054, power=2, sides=6),
        ]
    )


def downpour(t, camera):
    r = storm(t)
    if r < 0.003:
        return merge([])
    rng = np.random.default_rng(83)
    n = 6714
    p = rng.uniform([-5, -8, 0], [5, 7, 9], (n, 3))
    v = rng.uniform([1.37, -0.43, -11.2], [2.12, 0.14, -7.3], (n, 3))
    p = (p + v * (t - 55) + np.array([5, 8, 0])) % [10, 15, 9] - [5, 8, 1.12]
    d = np.linalg.norm(p - camera.eye, axis=1)
    ok = (d > 0.49) & (d < 9)
    b = (
        r
        * np.clip((d[ok] - 0.49) * 1.25, 0, 1)
        * np.clip((9 - d[ok]) / 4, 0, 1)
        * rng.uniform(0.016, 0.273, n)[ok]
    )
    return streaks(
        camera,
        p[ok] - v[ok] * 0.013,
        p[ok],
        rng.uniform(0.0013, 0.0048, n)[ok],
        b[:, None] * rgb("a4ddff"),
    )


def stage(t, camera, objects=(), lamps=()):
    fire, practicals = fires(camera, t)
    dawn = morning(t)
    rain = storm(t)
    beam = flash(t)
    overcast = 0.29 + 0.71 * ease(t, 71.9, 82) if t >= SAFE else 1.0
    # Keep only the nearest practicals when portrait lighting fills the rig.
    practicals.sort(key=lambda p: np.linalg.norm(np.subtract(p.position, camera.target)))
    light = Lighting(
        key=(0.69, -0.86, 0.64),
        key_radius=0.214,
        sun=(-0.619, 1, 0.48 - dawn * 0.192),
        sun_radius=0.048,
        sky=mix((0.003, 0.009, 0.038), (0.087, 0.156, 0.247), dawn) + beam * 0.27,
        haze=mix((0.039, 0.099, 0.146), (0.72, 0.321, 0.163), dawn) + beam * 0.39,
        key_color=mix((0.394, 0.523, 0.792), (1.477, 1.19, 0.9), dawn) * (1 + beam * 3),
        sun_color=mix((1.031, 2.216, 3.54), (4.94, 1.98, 0.61), dawn) * (1 + beam * 1.73) * overcast,
        exposure=0.882,
        ambient=0.32 + 0.27 * dawn,
        bloom=0.364,
        mist=0.015 + rain * 0.012,
        bounce=1.05,
        fog=0.061 + 0.022 * rain,
        vignette=0.201,
        subsurface=0.0028,
        clouds=0.011 + rain * 0.033 + dawn * 0.153,
        lamps=(*lamps, *practicals[: 8 - len(lamps)]),
    )
    scenery = [
        banks(),
        distance(),
        heavens(t, camera),
        fire,
        bridge(t),
        current(t, camera),
        vapour(t, camera),
        downpour(t, camera),
    ]
    return merge([*objects, *scenery]), camera, light
