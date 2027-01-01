# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Same action, two replays. All cameras sample the original rig animation."""

from dataclasses import replace
from math import cos, radians, sin

import numpy as np

from examples.test663.camera import portrait
from examples.test663.fx import glint, pollen
from examples.test663.scene import outdoor
from fableframe import Camera, StackedViews, merge
from fableframe.animation import ease
from fableframe.geometry import rgb, transform

from .cast import legs, player
from .motion import FACING, LANE, introduction, reaction, strike
from .yard import powder, yard

INTRO = 1.5
EYES = 3.5
FIRST = 5.5
SECOND = 8.5
BOTH = 11.5
HINT = 14.5
SLOW = 15.5
FREEZE = 20.5
OUT = 23.125
CUTS = (INTRO, EYES, FIRST, SECOND, BOTH, HINT, SLOW, FREEZE, OUT)


def cam(center, gate, angle, elevation, lens=53, fstop=1.82, focus=None, roll=0):
    """Specify the long-axis field of view at the subject in metres."""
    target = np.array(center, dtype=float)
    a, e = radians(angle), radians(elevation)
    distance = gate * lens / 36
    axis = np.array([sin(a) * cos(e), -cos(a) * cos(e), sin(e)])
    eye = target + distance * axis
    focus = distance if focus is None else float((eye - np.array(focus)) @ axis)
    return Camera(tuple(eye), tuple(target), lens, focus, fstop, roll)


def sun():
    return replace(
        outdoor(),
        sun=(0.71, 0.89, 0.545),
        key=(-0.41, -0.94, 0.62),
        key_color=(1.61, 1.235, 1.011),
        sun_color=(4.86, 2.77, 1.221),
        ambient=0.945,
        bounce=1.154,
        exposure=0.692,
        fog=0.023,
        mist=0.012,
        bloom=0.507,
        vignette=0.142,
    )


def two_shot(t, last=False):
    """Anticipation at the starting line, then a late reaction in the same eyeline."""
    u = ease(t, 0, 2.375 if last else 2.1)
    if last:
        camera = cam(
            (0.014 + 0.058 * u, -0.056, 1.279 - 0.035 * u),
            2.161 - 0.22 * u,
            5 - 5 * u,
            5 + 1.12 * u,
            63,
            3.56,
            focus=(0.26, -0.357, 1.319),
            roll=2 * u,
        )
    else:
        camera = cam(
            (0.012 - 0.014 * u, -0.033, 1.123 + 0.114 * u),
            2.547 - 0.417 * u,
            -8 + 14 * u,
            4 - 6 * u,
            68,
            2.59,
            focus=(0, -0.235, 1.366),
            roll=-1.42 + 1.87 * u,
        )
    parts = [*yard(t), pollen(camera, t)]
    for i in range(2):
        who = bool(i)
        actor = reaction(t * 1.173, who) if last else introduction(t, who)
        side = 1 if i else -1
        at = (side * (0.343 if last else 0.356), 0.181 if not i else -0.156, 0)
        mat = transform(at, rot=(0, 0, -side * 7))
        parts.append(player(actor, who, t).moved(mat))
    return merge(parts), camera, sun()


def eyes(t, second, background):
    actor = introduction(t, second)
    side = 1 if second else -1
    u = ease(t, 2, 4)
    camera = portrait(
        actor,
        -side * (19 - 9 * u),
        3 - 5 * u,
        0.718 - 0.127 * u,
        63,
        0.431,
        -side * (2.5 - u),
        0.934,
        2.3,
    )
    return merge([*background, player(actor, second, t), pollen(camera, t)]), camera, sun()


def play(t, second, paired=False, background=None):
    beat = ease(t, 0.486, 1.27) - ease(t, 2.234, 2.948)
    if paired:
        camera = cam(
            (0.276 + 0.203 * beat, -0.032, 0.841 - 0.154 * beat),
            2.388 - 0.206 * beat,
            24 - 0.34 * beat,
            5,
            50,
            2.34,
            focus=(0.12, -0.054, 0.76),
        )
    else:
        camera = cam(
            (0.209 + 0.223 * beat, -0.066, 0.817 - 0.129 * beat),
            2.457 + 0.236 * beat,
            24 + 7 * beat,
            8 - 5 * beat,
            58,
            1.77,
            focus=(0.125, -0.072, 0.86),
            roll=-1.61 * beat,
        )
    actor = strike(t, second)
    stage = yard(t) if background is None else background
    body = player(actor, second, t).moved(FACING)
    parts = [body, *stage, pollen(camera, t)]
    flare = ease(t, 0.8, 1.088) - ease(t, 1.129, 1.36)
    if flare > 0:
        edge = (FACING @ actor.weapon @ [0, -0.021, 0.312, 1])[:3]
        parts.append(glint(camera, edge, 0.077, rgb("ffefb9"), flare * 2))
    return merge(parts), camera, sun()


def close(t, second, shot, background=None):
    actor = strike(t, second)
    if shot == "teaser":
        dive = ease(t, 0.984, 1.221)
        camera = cam(
            (0.363 + 0.128 * dive, LANE, 0.169 - 0.04 * dive),
            0.853 - 0.134 * dive,
            24 - 19 * dive,
            12 - 7 * dive,
            56,
            3.8,
            focus=(0.477, LANE - 0.056, 0.072),
            roll=-5 + 6 * dive,
        )
    elif shot == "line":
        camera = cam((0.369, LANE, 0.046), 0.656, 33, 41, 60, 3.5, focus=(0.368, LANE, 0.005), roll=-6)
    else:
        camera = cam((0.552, LANE, 0.063), 0.7, 0, 19, 68, 6.6, focus=(0.54, LANE - 0.042, 0.045))
    stage = yard(t) if background is None else background
    return (
        merge([legs(actor, second).moved(FACING), *stage, *powder(t, actor)]),
        camera,
        replace(sun(), subsurface=0.0028, mist=0.002, bloom=0.403),
    )


def moment(t):
    if t < INTRO:
        return 0.986 + 0.172 * t + 0.202 * ease(t, 0.132, 0.718)
    if t < FIRST:
        return t - INTRO
    if t < HINT:
        return (t - FIRST) % 3
    if t < SLOW:
        return 0.878 + 0.12 * (t - HINT)
    if t < OUT:
        return 0.95 + 0.2 * (min(t, FREEZE) - SLOW)
    return t - OUT


def scene(t):
    u = moment(t)
    if t < INTRO:
        return close(u, False, "teaser")
    if t < EYES:
        return two_shot(u)
    if t < FIRST:
        background = yard(u)
        return StackedViews(tuple(eyes(u, b, background) for b in (False, True)))
    if t < BOTH:
        return play(u, t >= SECOND)
    if t < HINT:
        background = yard(u)
        return StackedViews(tuple(play(u, b, True, background) for b in (False, True)))
    if t < SLOW:
        return close(u, False, "line")
    if t < OUT:
        background = yard(u)
        return StackedViews(tuple(close(u, b, "split", background) for b in (False, True)))
    return two_shot(u, True)
