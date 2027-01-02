# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""One gold piece. A triskelion struck in relief on both sides."""

from functools import lru_cache
from math import cos, sin, tau

import numpy as np

from examples.hay_bridge.joinery import bunch
from fableframe import Lamp, merge
from fableframe import Material as M
from fableframe.animation import track
from fableframe.effects import halos, streaks
from fableframe.geometry import ball, hoop, normalize, rgb, rings, transform, tube, tubes, xyz

from .ford import COIN_FALL, DROP, LOW

SPIN = 42.644
GOLD = "f6a215"
POLISH = "ffdb65"
BRONZE = "b9680d"
FIRE = "ffba39"
RADIUS = 0.0335
PIN = (0.039, -0.026, 0.117)


@lru_cache(maxsize=1)
def die():
    h = 0.05
    disc = [
        rings(
            [
                (-h, 0.001, 0.001),
                (-h, 0.948, 0.948),
                (-0.084, 0.96, 0.96),
                (-0.079, 0.987, 0.987),
                (-0.042, 1, 1),
                (0.042, 1, 1),
                (0.079, 0.987, 0.987),
                (0.084, 0.96, 0.96),
                (h, 0.948, 0.948),
                (h, 0.001, 0.001),
            ],
            GOLD,
            M.METAL,
            n=92,
        )
    ]
    a = np.linspace(0, tau, 104, endpoint=False)
    disc.append(
        tubes(
            np.stack(
                (xyz(np.cos(a), np.sin(a), -0.046), xyz(np.cos(a + 0.009), np.sin(a + 0.009), 0.047)),
                axis=1,
            ),
            0.011,
            POLISH,
            M.METAL,
            n=5,
        )
    )
    for sign in (-1, 1):
        for r, w, c in (
            (0.967, 0.029, POLISH),
            (0.894, 0.016, BRONZE),
            (0.737, 0.029, POLISH),
            (0.665, 0.011, BRONZE),
        ):
            disc.append(hoop((0, 0, 0.071 * sign), r, w, c, M.METAL, n=68, sides=7))
        a = np.linspace(0, tau, 45, endpoint=False)
        disc.append(
            bunch(
                xyz(0.814 * np.cos(a), 0.814 * np.sin(a), sign * 0.064),
                (0.033, 0.032, 0.031),
                [POLISH] * len(a),
                M.METAL,
                8,
            )
        )
        for i in range(3):
            u = np.linspace(0, 1, 58)
            a = u * tau * 1.45 + np.pi
            r = 0.375 - 0.334 * u
            path = xyz(0.379 + r * np.cos(a), r * np.sin(a), sign * 0.082)
            turn = (0, 0, i * 120 + 90)
            disc.extend(
                [
                    tube(path, 0.075 - u * 0.042, BRONZE, M.METAL, 7).place(rot=turn),
                    tube(
                        path + np.array([0, 0, sign * 0.044]), 0.061 - u * 0.034, POLISH, M.METAL, 9
                    ).place(rot=turn),
                ]
            )
        disc.append(ball((0, 0, 0.147 * sign), (0.079, 0.079, 0.059), POLISH, M.METAL, n=17))
    return merge(disc).place(rot=(90, 0, 0), scale=RADIUS)


def pulse(t):
    return track(
        t,
        (0, 0.07),
        (0.219, 0.332),
        (0.448, 1),
        (0.741, 0.56),
        (1.064, 0.16),
        (1.51, 0),
        (19, 0.01),
        (20.26, 0.152),
        (21.22, 0.04),
        (22.734, 0.14),
        (22.917, 1),
        (23.26, 0.49),
        (24.8, 0.24),
        (26, 0.15),
        (27.7, 0.26),
        (28, 0.13),
        (28.81, 0.241),
        (29.62, 0),
        (35.8, 0.026),
        (35.97, 0.223),
        (36.119, 1),
        (36.65, 0.33),
        (37.45, 0.17),
        (38.17, 0.23),
        (38.433, 0.67),
        (38.692, 0.263),
        (40.063, 0.17),
        (42.38, 0.19),
        (42.94, 0.39),
        (43.21, 0.17),
        (43.73, 0.34),
        (44.13, 0.14),
        (44.56, 0),
    )


def release(raised, t):
    """Slow the uninterrupted ballistic arc for the macro shot of the slip."""
    if t < SPIN:
        return raised.copy()
    p = raised[:3, 3]
    goal = np.array((*COIN_FALL, LOW - 0.022))
    u = (t - SPIN) / (DROP - SPIN)
    # A shallow upward flick before gravity takes over.
    up = 0.159
    pos = p + u * (goal - p)
    pos[2] = p[2] + up * u + (goal[2] - p[2] - up) * u * u
    turn = transform(rot=(539 * u, 141 * u, 639 * u))
    m = raised @ turn
    m[:3, 3] = pos
    return m


def magic(center, t, camera, local=True):
    strength = pulse(t)
    toward = normalize(camera.eye - center)
    hot = center + toward * 0.041
    gold = rgb(FIRE)
    light = Lamp(
        center + toward * 0.052,
        gold * (0.0011 + 0.021 * strength + 0.162 * strength**6),
        0.108,
        reach=2.27,
    )
    sparks = []
    if not local:
        return merge([]), [light]
    if strength > 0.001:
        sparks.extend(
            [
                halos(
                    camera, hot, 0.123 + 0.063 * strength, gold * (0.037 + strength * 0.381), sides=18
                ),
                halos(camera, hot, 0.293 + 0.271 * strength, gold * strength * 0.205, sides=18),
            ]
        )
        glint = hot + 0.023 * np.array([cos(t * 6.23), 0, sin(t * 6.23)])
        flash = strength**2
        for a, w in ((0.121, 0.47), (1.709, 0.222), (0.745, 0.121)):
            sparks.append(
                halos(
                    camera,
                    glint,
                    w * (0.127 + flash),
                    [2.26 * strength, 1.77 * strength, 0.72 * strength],
                    sides=10,
                    aspect=0.026,
                    angle=a,
                )
            )
        rng = np.random.default_rng(998)
        n = 163
        u = rng.uniform(0, tau, n)
        pitch = rng.uniform(-1.11, 1.21, n)
        ray = xyz(np.cos(u) * np.cos(pitch), np.sin(u) * np.cos(pitch), np.sin(pitch))
        f = (rng.uniform(0, 1, n) + t * rng.uniform(0.49, 1.87, n)) % 1
        e = ray * (f * (0.084 + flash * 0.69))[:, None]
        colors = gold * (np.sin(f * np.pi) ** 2 * strength * 2.9)[:, None]
        pos = hot + e
        sparks.extend(
            [
                halos(camera, pos, rng.uniform(0.001, 0.006, n), colors, sides=6, power=1),
                streaks(camera, pos - 0.091 * flash * e, pos, 0.001 * flash, colors * 0.71),
            ]
        )
    return merge(sparks), [light]
