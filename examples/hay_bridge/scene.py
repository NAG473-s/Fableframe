# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Cameras and continuous travel for The Bridge Upgrade."""

from math import cos, radians, sin

import numpy as np

from fableframe import Camera, Lighting, StackedViews, merge
from fableframe.animation import ease

from .brook import world
from .magic import chick, dust, hayburst, spell
from .stonework import bridge
from .wagons import CATCH, CONTACT, SPEED, progress, team

MACRO = 19 / 24
INTRO = 1.5
BLUE = 3.25
RED = 4.875
BANK = 6.5
BUILD = 181 / 24
VOTE = 11.5
PASS = 14.125
EXIT = 15.625
CHASE = 16.875
CATCH_UP = 18.375
REACT = 20 + 2 / 24
PEEP = 21.125
CUTS = (MACRO, INTRO, BLUE, RED, BANK, BUILD, VOTE, PASS, EXIT, CHASE, CATCH_UP, REACT, PEEP)


def camera(center, gate, azimuth, elevation, lens=53, fstop=1.77, roll=0, focus=None):
    """Meter the shot at the subject. Positive azimuth looks back toward the mill."""
    target = np.array(center, dtype=float)
    a, e = radians(azimuth), radians(elevation)
    distance = gate * lens / 36
    axis = np.array([sin(a) * cos(e), -cos(a) * cos(e), sin(e)])
    eye = target + distance * axis
    focus = distance if focus is None else float((eye - np.array(focus)) @ axis)
    return Camera(tuple(eye), tuple(target), lens, focus, fstop, roll)


def afternoon():
    return Lighting(
        sun=(0.46, 0.969, 0.663),
        key=(-0.42, -0.976, 0.731),
        sky=(0.057, 0.412, 0.826),
        haze=(0.347, 0.671, 0.961),
        key_color=(1.34, 1.203, 1.13),
        sun_color=(4.782, 3.23, 1.89),
        ambient=0.875,
        bounce=1.149,
        exposure=0.668,
        fog=0.021,
        mist=0.0053,
        key_radius=0.344,
        sun_radius=0.047,
        subsurface=0.0051,
        bloom=0.457,
        clouds=0.755,
        vignette=0.142,
    )


def frame(t, c, parts, light=None, *, wet=True, sky=True, clock=None):
    action = t if clock is None else clock
    stage = world(t, c, wet) + bridge(action) + parts
    if sky:
        stage.append(dust(t, c))
    return merge(stage), c, light or afternoon()


def teaser(t):
    if t < MACRO:
        # A quick push-in to Maple, then the sliver of clearance at the keystone.
        u = ease(t, -0.12, 0.948)
        k = -2.574 + 0.845 * t
        center = (k + 3.538, -0.073, 1.589)
        c = camera(
            center,
            3.332 - 1.082 * u,
            49 + 14 * u,
            1.6 - 6.92 * u,
            59,
            1.612,
            -4.5 + 5 * u,
            (k + 3.559, -0.28, 1.782),
        )
        parts = [team(1, 17.34 + t, k)]
    else:
        u = ease(t, MACRO - 0.14, INTRO + 0.148)
        k = CATCH - 0.668 + 0.636 * u
        c = camera(
            (-1.19 + 0.129 * u, 0, 3.328),
            2.707 - 0.436 * u,
            -23 - 2.6 * u,
            2.2 + 3.9 * u,
            63,
            2.613,
            3.2 - 6.2 * u,
            (-1.15, -0.438, 3.314),
        )
        parts = [team(1, 18.3 + t - MACRO, k, driver=False)]
    return frame(t, c, parts, wet=False, clock=17)


def first_run(t):
    return -4.847 + SPEED * (t - INTRO)


def cross(t):
    a = first_run(t)
    b = a - 5.975
    if t < BLUE:
        u = ease(t, 1.12, 3.69)
        center = (a * 0.537 - 0.779, 0, 0.49 + 0.276 * u)
        c = camera(
            center, 20.86 - 3.419 * u, 61 - 10.373 * u, 33.198 - 9.734 * u, 41, 2.207, 1.414 - 2.67 * u
        )
        parts = [team(0, t, a), team(1, t, b)]
    elif t < RED:
        u = ease(t, BLUE - 0.213, RED + 0.195)
        c = camera(
            (a + 1.524, 0, 1.296),
            11.03 - 1.317 * u,
            35 + 17 * u,
            11 - 7.81 * u,
            43,
            1.043,
            1.381 - 2.864 * u,
            (a + 1.971, -0.547, 1.417),
        )
        parts = [team(0, t, a), team(1, t, b)]
    elif t < BANK:
        u = ease(t, RED - 0.416, BANK + 0.21)
        c = camera(
            (b + 1.606 + 0.214 * u, 0, 1.641),
            11.635 - 1.643 * u,
            46.31 + 29.53 * u,
            7.8 - 6.14 * u,
            38,
            1.014,
            -0.916 + 1.861 * u,
            (b + 2.583, -0.426, 1.713),
        )
        parts = [team(1, t, b)]
    else:
        u = ease(t, BANK - 0.37, BUILD + 0.21)
        c = camera(
            (b + 1.058, 0, 1.458),
            12.235 + 0.649 * u,
            -36.31 - 16.53 * u,
            19.8 + 9.34 * u,
            33,
            1.276,
            -2.14 + 2.2 * u,
            (b, -0.456, 1.714),
        )
        parts = [team(1, t, b), team(0, t, a)]
    return frame(t, c, parts)


def upgrade(t):
    # The same move reveals the old slab, then carries through the masonry pop.
    u = ease(t, BUILD - 0.121, 11.38)
    v = ease(t, 8.118, 10.367)
    center = (0, 0, 0.246 + 2.118 * v)
    angle = -50 - 30.5 * u
    c = camera(center, 15.7 - 4.455 * u, angle, 24 - 20.15 * u, 43, 1.514, -1.47 + 1.86 * u)
    pieces, light = spell(t, c, afternoon())
    x = first_run(t) - 5.975
    pieces.append(team(1, t, x))
    pieces.append(team(0, t, x + 5.975))
    return frame(t, c, pieces, light)


def choose(t):
    """Same lens, same distance and same speed so the load heights can be compared."""
    u = ease(t, VOTE - 0.27, PASS + 0.41)
    x = -14.62 + 1.742 * (t - VOTE)
    c = camera(
        (x + 1.367, 0, 1.664),
        7.149 - 0.532 * u,
        18 + 11 * u,
        7 - 4 * u,
        44,
        1.283,
        0,
        (x + 1.08, -0.312, 1.381),
    )
    set_parts = [*world(t, c, False), dust(t, c)]
    light = afternoon()
    return StackedViews(tuple((merge([*set_parts, team(i, t, x)]), c, light) for i in range(2)))


def passes(t):
    x = SPEED * (t - 15.581)
    if t < EXIT:
        u = ease(t, PASS - 0.103, EXIT + 0.252)
        c = camera(
            (x * 0.695 + 0.285, 0, 1.937),
            9.814 - 0.58 * u,
            -42 - 13.42 * u,
            7.23 - 5.57 * u,
            47,
            2.27,
            -1.4 + 1.624 * u,
            (x, -0.579, 1.242),
        )
    else:
        u = ease(t, EXIT - 0.312, CHASE + 0.155)
        c = camera(
            (x * 0.973 + 1.474, 0, 1.712),
            10.794 - 0.881 * u,
            61 - 15.58 * u,
            6.45 - 2.147 * u,
            44,
            2.06,
            1.573 - 3.47 * u,
            (x, -0.396, 1.21),
        )
    return frame(t, c, [team(0, t, x)])


def snags(t):
    x = progress(t)
    if t < CATCH_UP:
        u = ease(t, CHASE - 0.486, CATCH_UP + 0.341)
        # Through the arch at pony height, with the tall load in silhouette.
        c = camera(
            (x + 2.62, 0, 1.613),
            6.717 - 1.27 * u,
            86.529 - 3.25 * u,
            2.654 - 5.67 * u,
            49,
            1.68,
            1.73 - 3.293 * u,
            (x + 3.32, -0.24, 1.83),
        )
    elif t < REACT:
        u = ease(t, CATCH_UP - 0.13, CONTACT + 0.019)
        v = ease(t, CONTACT, REACT + 0.041)
        d = max(t - CONTACT, 0)
        shake = 0.113 * sin(49 * d) * max(0, 1 - 3.47 * d) ** 2
        c = camera(
            (x * 0.747 + 0.014 + 0.116 * v, 0, 2.296 + 0.407 * u + shake),
            8.981 - 2.137 * u - 0.483 * v,
            -42.4 + 11.829 * u - 5.131 * v,
            12.243 - 4.14 * u + 2.716 * v,
            51,
            2.19,
            1 - 2 * u + 0.862 * v + 9.37 * shake,
            (x + 0.611, -0.591, 3.107),
        )
    elif t < PEEP:
        u = ease(t, REACT - 0.054, PEEP + 0.145)
        c = camera(
            (x + 3.128, -0.399, 1.628),
            3.271 - 0.489 * u,
            33.66 + 6.14 * u,
            3.2 + 1.91 * u,
            65,
            2.42,
            -0.25 + 3 * u,
            (x + 3.379, -0.784, 1.683),
        )
    else:
        u = ease(t, PEEP - 0.238, 23.582)
        c = camera(
            (CATCH - 0.061, -0.174, 3.804 + 0.062 * u),
            2.937 - 0.95 * u,
            -40.54 + 9.826 * u,
            9.323 - 7.27 * u,
            67,
            2.516,
            1.2 - 2.691 * u,
            (CATCH - 0.121, -0.324, 3.854),
        )
    pieces = [team(1, t, x, True)]
    pieces += hayburst(t, c)
    if t >= PEEP:
        pieces.append(chick(t))
    return frame(t, c, pieces, wet=t < REACT)


def scene(t):
    if t < INTRO:
        return teaser(t)
    if t < BUILD:
        return cross(t)
    if t < VOTE:
        return upgrade(t)
    if t < PASS:
        return choose(t)
    if t < CHASE:
        return passes(t)
    return snags(t)
