# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""A silent acting rehearsal. A challenge, a raised eyebrow and a shared laugh."""

from dataclasses import replace
from math import cos, exp, sin

import numpy as np

from examples.test663.actors import Action, animate
from fableframe import Exposure, Expression, GazeTrack, Lamp, Mouth, Shot, Timeline, merge
from fableframe.animation import blink, curve, ease
from fableframe.finish import film_finish, thread_safe
from fableframe.geometry import transform

from . import SOURCES as TOURNAMENT
from .fencing import equip, fencer
from .players import player
from .scene import cam, sun
from .yard import yard

FPS = 24
SIZE = (1080, 1920)
EDIT = Timeline(
    Shot("The challenge", 1.25, 0),
    Shot("Trying not to laugh", 1.5, 1.25),
    Shot("The reply", 1.0, 2.75),
    Shot("Back to practice", 1.0, 3.75),
)
CUTS, DURATION = EDIT.cuts, EDIT.duration
SOURCES = (
    "players.py",
    "fencing.py",
    "silk.py",
    "../sparring/grip.py",
    "../firefly/portrait.py",
    *TOURNAMENT,
)
STATIONS = (
    transform((-0.758, 0.071, 0), rot=(0, 0, 34)),
    transform((0.758, -0.071, 0), rot=(0, 0, -34)),
)
GLANCES = (
    GazeTrack(
        (0, "flag"),
        (0.625, "eyes", 0.154),
        (1.322, "mouth", 0.062),
        (1.552, "eyes"),
        (3.681, "flag", 0.246),
    ),
    GazeTrack(
        (0, "flag"),
        (1.151, "eyes", 0.209),
        (2.149, "mouth", 0.059),
        (2.395, "eyes", 0.068),
        (3.938, "flag", 0.246),
    ),
)


def performance(t, second):
    """Eyes move first. Let the shoulders arrive last and recover on the next breath."""
    side = -1 if second else 1
    cue = 0.726 if second else 0.259
    back = 3.563 if second else 3.303
    look = ease(t, cue, cue + 0.531) - ease(t, back, back + 0.595)
    lean = ease(t, cue + 0.213, cue + 0.768) - ease(t, back + 0.133, back + 0.703)
    tilt = ease(t, cue + 0.223, cue + 0.713) - ease(t, cue + 1.032, cue + 1.492)
    start = 2.341 if second else 2.723
    u = max(0, t - start)
    laugh = ease(t, start, start + 0.293) - ease(t, start + 0.65, start + 1.206)
    jolt = sin(u * 23.5) * exp(-2.70 * u) * ease(u, 0, 0.088)
    breath = sin(t * (4.17 if second else 3.38) + side) * (0.99 - 0.84 * laugh)
    anticipate = ease(t, back + 0.278, back + 0.687)
    nod = ease(t, 1.08 + second * 0.19, 1.323 + second * 0.24) - ease(
        t, 1.356 + second * 0.24, 1.656 + second * 0.15
    )
    pitch = side * (-4.365 * look) + nod * (5.6 if second else -3.2) + breath * 0.973 + 1.98
    roll = side * (-2.47 - 6.43 * tilt + 3.711 * laugh + 2.3 * nod)
    turn = side * (
        -14.0 + (54.8 if second else 47.8) * look - 1.61 * nod + 0.749 * breath + 4.89 * tilt
    )
    a = Action(
        shift=(
            side * (0.012 + 0.026 * lean),
            -0.009 * breath - 0.021 * lean,
            0.004 * breath + 0.016 * jolt - 0.025 * anticipate,
        ),
        chest=(
            2.91 + 0.81 * breath - 3.17 * lean + 6.46 * anticipate + 7.69 * jolt,
            side * (3.74 * lean - 2.95 * laugh),
            side * (10.5 * lean - 4.1 * anticipate),
        ),
        face=(pitch - 6.75 * laugh + 12.6 * jolt, roll + 4.71 * jolt, turn),
        right=(
            -0.34 + side * 0.035 * lean + 0.054 * second,
            -0.25 - 0.146 * anticipate - 0.019 * second,
            0.706 + 0.046 * breath + 0.184 * anticipate,
            113.0 - 35 * anticipate - 4 * breath,
            -7 + 7.0 * lean,
            41 if second else -21,
        ),
        left=(
            0.319 if second else 0.264,
            -0.231 - 0.102 * anticipate + 0.019 * (1 - second),
            0.774 + 0.019 * breath - 0.063 * lean + 0.112 * anticipate,
            -1 - 8 * lean,
            2.127 * breath,
            24 + 9 * lean,
        ),
        wind=0.135 + 0.22 * cos(3.646 * t) + 0.4 * look,
        recoil=0.452 * jolt + 0.49 * tilt,
    )
    if second:
        amount, brow, lift = curve(
            t,
            (0, (0.016, -0.307, 0.09)),
            (0.799, (-0.12, -0.136, -0.11)),
            (1.261, (-0.042, 0.16, 0.241)),
            (1.613, (-0.13, 0.37, 0.747)),
            (1.913, (-0.21, -0.062, 0.53)),
            (2.213, (0.129, -0.134, 0.31)),
            (2.545, (0.693, 0.109, 0.142)),
            (3.115, (0.531, -0.067, 0.33)),
            (3.702, (0.48, 0.052, 0.23)),
            (4.111, (0.207, -0.127, -0.11)),
            (4.62, (0.103, -0.211, 0.113)),
        )
        blinks = (0.196, 1.837, 2.493, 3.911)
    else:
        amount, brow, lift = curve(
            t,
            (0, (0.084, -0.175, 0.06)),
            (0.49, (0.118, 0.052, -0.15)),
            (0.833, (0.365, 0.401, -0.576)),
            (1.078, (0.572, 0.294, -0.371)),
            (1.373, (0.239, -0.089, -0.33)),
            (1.873, (0.461, -0.148, -0.201)),
            (2.387, (0.32, 0.19, 0.076)),
            (2.849, (0.77, 0.481, -0.145)),
            (3.093, (0.837, 0.036, -0.157)),
            (3.483, (0.698, 0.112, -0.161)),
            (3.976, (0.356, -0.11, 0.217)),
            (4.72, (0.227, -0.174, 0.094)),
        )
        blinks = (0.417, 1.729, 2.918, 3.593)

    def lid(offset):
        close = blink(t + offset, *blinks, duration=0.162, closing=0.347, hold=0.019)
        return close + (1 - close) * (0.076 * laugh + 0.022 * abs(tilt))

    # Brow and mouth cues lead each other at different points. The held
    # lip seal buys Tavi a beat of restraint even as one cheek rises.
    if second:
        lead, pinch, tighten = curve(
            t,
            (0, (0.06, 0.37, 0.11)),
            (0.952, (-0.07, 0.48, 0.23)),
            (1.308, (0.06, 0.13, 0.011)),
            (1.648, (0.02, 0.69, 0.219)),
            (1.894, (-0.22, 0.581, 0.342)),
            (2.121, (-0.619, 0.27, 0.281)),
            (2.381, (-0.38, 0.063, 0.069)),
            (2.612, (-0.13, 0.0, 0.375)),
            (3.0, (0.19, 0.159, 0.206)),
            (4.42, (-0.046, 0.342, 0.21)),
        )
    else:
        lead, pinch, tighten = curve(
            t,
            (0, (0.121, 0.36, 0.166)),
            (0.486, (-0.06, 0.127, 0.069)),
            (0.777, (0.467, 0.14, 0.021)),
            (1.22, (0.17, 0.035, 0.298)),
            (2.749, (-0.33, 0.007, 0.118)),
            (2.993, (-0.15, 0.161, 0.483)),
            (3.116, (0.13, 0.034, 0.241)),
            (3.386, (0.269, 0.18, 0.466)),
            (3.659, (0.046, 0.06, 0.19)),
            (4.45, (-0.09, 0.57, 0.359)),
        )
    lips = Mouth(
        opening=0.021 + (0.387 + 0.168 * sin(23.5 * u - 0.783)) * laugh + 0.015 * breath,
        seal=ease(t, start - 0.788, start - 0.469) - ease(t, start - 0.121, start + 0.036),
        spread=0.172 * laugh,
    )
    expression = Expression(
        smile=amount,
        brows=brow,
        asymmetry=lift,
        blink_left=lid(0.004),
        blink_right=lid(-0.004),
        mouth=lips,
        smile_bias=lead,
        furrow=pinch,
        squint=tighten,
        flare=0.135 + 0.113 * breath + 0.341 * laugh + 0.26 * anticipate,
    )
    return equip(player(animate(a, t), second, expression=expression), t)


def world(i, point):
    placement = STATIONS[i]
    return placement[:3, :3] @ point + placement[:3, 3]


def focus(knights, i, t):
    """Sample both performances before looking at a partner's moving face."""
    a, b = knights[i], knights[1 - i]
    partner = 1 - i
    lip = b.pose.point("head", np.multiply((0, -0.967, -0.557), b.actor.body.head_radius))
    marks = {
        "flag": np.array((-0.15, -3.01, 1.509)),
        "eyes": world(partner, b.eyes),
        "mouth": world(partner, lip),
    }
    midpoint = world(i, a.eyes)
    target = GLANCES[i].at(t, midpoint, marks)
    placement = STATIONS[i]
    return placement[:3, :3].T @ (target - placement[:3, 3])


def cast(t):
    knights = performance(t, False), performance(t, True)
    for i, knight in enumerate(knights):
        knight.expression.apply(knight.pose, focus(knights, i, t))
    return knights


def camera_at(t, knights):
    for i, (start, end) in enumerate(((0, 1.25), (1.25, 2.75), (2.75, 3.75))):
        if t < end:
            second = i == 1
            a = knights[second]
            center = world(second, a.pose.point("head", (0, -0.031, 0.0)))
            eyes = world(second, a.eyes)
            side = -1 if second else 1
            u = ease(t, start, end)
            angle = side * ((42 - 12 * u) if i == 2 else ((46 - 6 * u) if second else (13 + 19 * u)))
            gate = (0.68 - 0.078 * u) if i == 0 else 0.613 + 0.093 * (u if second else 1 - u)
            return cam(
                np.add(center, (side * (0.036 if second else 0.027), 0, -0.033)),
                gate,
                angle,
                3 + u,
                66,
                2.99,
                eyes,
            )
    u = ease(t, 3.75, 4.75)
    return cam(
        (0, -0.127, 1.165 - 0.083 * u),
        3.665 - 0.174 * u,
        10 - 5 * u,
        2,
        63,
        3.27,
        focus=(0, -0.202, 1.467),
    )


def scene(t):
    knights = cast(t)
    camera = camera_at(t, knights)
    lights = courtyard_lights(knights)
    parts = [
        *yard(t),
        *(fencer(a, t, performance, DURATION).moved(STATIONS[i]) for i, a in enumerate(knights)),
    ]
    return merge(parts), camera, lights


def courtyard_lights(knights):
    brin, tavi = (world(i, k.eyes) for i, k in enumerate(knights))
    return replace(
        sun(),
        key=(-0.718, -0.675, 0.489),
        sun=(0.238, 0.88, 0.764),
        sun_color=(4.141, 2.4, 1.128),
        key_radius=0.184,
        key_color=(1.81, 1.44619, 1.23985),
        ambient=0.414,
        bounce=1.09,
        exposure=0.703,
        bloom=0.303,
        subsurface=0.001781,
        lamps=(
            Lamp(
                np.add(brin, (0.876, -0.144, 0.361)),
                (0.36668, 0.30694, 0.27192),
                0.234,
                target=brin,
                beam=54,
                reach=1.99,
            ),
            Lamp(
                np.add(tavi, (-0.85, -0.16, 0.24)),
                (0.357, 0.314, 0.298),
                0.233,
                target=tavi,
                beam=55,
                reach=2.04,
            ),
            Lamp(
                np.add(brin, (-0.23, -0.923, 0.186)),
                (0.124528, 0.218648, 0.393132),
                0.243,
                target=brin,
                beam=44,
                reach=1.74,
            ),
            Lamp(
                np.add(tavi, (0.281, -0.924, 0.199)),
                (0.110352, 0.135432, 0.315172),
                0.231,
                target=tavi,
                beam=51,
                reach=1.77,
            ),
            Lamp(
                np.add(brin, (0.756, 0.212, 0.117)),
                (0.42112, 0.46848, 0.58624),
                0.159,
                target=brin,
                beam=31,
                reach=1.27,
            ),
            Lamp(
                np.add(tavi, (-0.735, 0.286, 0.072)),
                (0.391608, 0.351204, 0.453768),
                0.123,
                target=tavi,
                beam=30,
                reach=1.31,
            ),
        ),
    )


def exposure(t):
    return Exposure(10, 104, 12)


@thread_safe
def composite(frame, t):
    return film_finish(frame)
