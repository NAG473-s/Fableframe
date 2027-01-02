# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""The Sliding Boot. A second performance to the original narration and score."""

from dataclasses import replace
from math import exp, sin

import numpy as np

from examples.test663.fx import glint, pollen
from examples.test663.props import point
from fableframe import Expression, Lamp, Mouth, StackedViews, merge
from fableframe.animation import blink, ease
from fableframe.finish import thread_safe
from fableframe.geometry import rgb

from . import AUDIO, CUTS, DURATION, FPS, SIZE, after, exposure, rehearsal, scene_time
from .fencing import EDGE, equip, fencer
from .motion import CONTACT, FACING, strike
from .players import player
from .rehearsal import STATIONS, courtyard_lights, world
from .scene import BOTH, EYES, FIRST, HINT, INTRO, OUT, SECOND, cam, moment, sun
from .scene import scene as original
from .titles import composite as original_titles
from .yard import yard

__all__ = [
    "AUDIO",
    "CUTS",
    "DURATION",
    "FPS",
    "SHOT_SOURCES",
    "SIZE",
    "SOURCES",
    "composite",
    "exposure",
    "scene",
    "scene_time",
]

SOURCES = ("__init__.py", *rehearsal.SOURCES)
_CAST = ("rehearsal.py",)
SHOT_SOURCES = ((), _CAST, _CAST, (), (), (), (), (), (), (*_CAST, "after.py"))


def drill(t, second):
    """The same cues set the rhythm. The faces anticipate the thrust."""
    set_up = ease(t, 0.266, 0.685) - ease(t, 0.783, 1.076)
    push = ease(t, 0.761, 1.183) - ease(t, 2.284, 2.661)
    impact = max(0, t - CONTACT)
    settle = 0.5 + 0.5 * sin(29 * impact) * exp(-9 * impact)
    relax = ease(t, 2.417, 2.857)
    nerve = 0.5 + 0.5 * sin(6.11 * t + int(second) * 0.63)
    exhale = ease(t, 1.032, 1.245) - ease(t, 1.293, 1.749)

    def lid(offset):
        return blink(t + offset, 0.379, 2.474, duration=0.152, closing=0.355, hold=0.021)

    e = Expression(
        smile=-0.08 - 0.212 * push + 0.155 * relax,
        brows=-0.127 - 0.31 * set_up - 0.114 * push,
        asymmetry=0.111 + 0.211 * nerve - 0.176 * push,
        blink_left=lid(0.004),
        blink_right=lid(-0.004),
        mouth=Mouth(
            0.079 + 0.044 * nerve + 0.221 * exhale,
            roundness=0.242 * exhale,
            seal=set_up,
            spread=0.064 * push,
        ),
        smile_bias=(-0.127 if second else 0.124) * (1 - push),
        furrow=0.214 + 0.481 * set_up + 0.314 * push,
        squint=0.173 + 0.138 * set_up + push * (0.175 + 0.352 * settle),
        flare=0.167 + 0.182 * nerve + 0.419 * exhale,
    )
    k = player(strike(t, second), second, expression=e, target=mark(second))
    return equip(k, t, drill=True)


def mark(second):
    return np.array((-0.162, -1.827, 1.196 if second else 1.074))


def drill_camera(t, paired=False):

    beat = ease(t, 0.486, 1.27) - ease(t, 2.234, 2.948)
    if paired:
        camera = cam(
            (0.394 + 0.046 * beat, -0.032, 0.868 - 0.066 * beat),
            2.599 - 0.033 * beat,
            23,
            5,
            50,
            2.61,
            focus=(0.12, -0.054, 0.76),
        )
    else:
        camera = cam(
            (0.243 + 0.248 * beat, -0.066, 0.841 - 0.104 * beat),
            2.398 + 0.254 * beat,
            19 + 10 * beat,
            8 - 5 * beat,
            58,
            1.87,
            focus=(0.125, -0.072, 0.86),
            roll=-1.42 * beat,
        )
    return camera


def play(t, second, paired=False, background=None):
    k = drill(t, second)
    camera = drill_camera(t, paired)
    parts = [
        fencer(k, t, drill, 3.0).moved(FACING),
        *(yard(t) if background is None else background),
        pollen(camera, t),
    ]
    flare = ease(t, 0.8, 1.088) - ease(t, 1.129, 1.36)
    if flare > 0:
        edge = point(FACING @ k.actor.weapon, EDGE)
        parts.append(glint(camera, edge, 0.067, rgb("ffefb9"), flare * 1.83))
    return merge(parts), camera, replace(sun(), subsurface=0.00227)


def pair(t):
    knights = rehearsal.cast(t)
    u = ease(t, 0, 2)
    camera = cam(
        (0.008, -0.117, 1.034 + 0.062 * u),
        3.939 - 0.278 * u,
        8 - 11 * u,
        3 - u,
        67,
        3.287,
        focus=(0, -0.193, 1.442),
        roll=-1.21 + 1.66 * u,
    )
    parts = [
        *yard(t),
        *(
            fencer(k, t, rehearsal.performance, rehearsal.DURATION).moved(STATIONS[i])
            for i, k in enumerate(knights)
        ),
    ]
    return merge(parts), camera, courtyard_lights(knights)


def portrait_camera(t, k, last=False):
    i = k.second
    side = 1 - 2 * i
    center = world(i, k.pose.point("head", (0, -0.031, 0.0)))
    if last:
        rise = ease(t, 0.294 + 0.487 * i, 1.141 + 0.402 * i)
        u = ease(t, 0.197, 2.284)
        target = np.add(center, (side * (0.023 + 0.026 * u), 0, -0.025 + 0.018 * i))
        gate = 0.638 - 0.077 * u + 0.036 * i
        yaw = side * (21 + 19 * u)
        height = (-16 - 11 * i) * (1 - rise) + 2 * rise
    else:
        u = ease(t, 2.09, 3.946)
        target = np.add(center, (side * (0.038 - 0.022 * u), 0, -0.031 + 0.017 * i))
        gate = 0.716 - 0.085 * u + 0.016 * i
        yaw = side * (36 - 17 * u)
        height = 4 - 6 * u
    return cam(target, gate, yaw, height, 73, 2.817, focus=world(i, k.eyes))


def closeups(t, last=False):
    knights = after.cast(t) if last else rehearsal.cast(t)
    light = courtyard_lights(knights)
    if last:
        # A patch of limestone returns warm light under the helmet rim.
        eyes = world(1, knights[1].eyes)
        weight = 1 - ease(t, 0.976, 1.426)
        if weight > 0:
            floor = Lamp(
                np.add(eyes, (-0.219, -0.618, -0.491)),
                np.multiply((0.294, 0.236, 0.19), weight),
                0.195,
                reach=1.41,
                target=eyes,
                beam=38,
            )
            light = replace(light, lamps=(*light.lamps, floor))
    views = []
    background = yard(t)
    action, duration = (
        (after.reaction, DURATION - OUT) if last else (rehearsal.performance, rehearsal.DURATION)
    )
    for i, k in enumerate(knights):
        camera = portrait_camera(t, k, last)
        actor = fencer(k, t, action, duration)
        parts = [*background, actor.moved(STATIONS[i]), pollen(camera, t)]
        views.append((merge(parts), camera, light))
    return StackedViews(tuple(views))


@thread_safe
def composite(frame, t):
    return original_titles(frame, t, split_reaction=True)


def scene(t):
    if t < INTRO or HINT <= t < OUT:
        return original(t)
    u = moment(t)
    if t < EYES:
        return pair(u)
    if t < FIRST:
        return closeups(u)
    if t < BOTH:
        return play(u, t >= SECOND)
    if t < HINT:
        background = yard(u)
        return StackedViews(tuple(play(u, b, True, background) for b in (False, True)))
    return closeups(u, last=True)
