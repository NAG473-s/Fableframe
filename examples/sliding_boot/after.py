# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""The foils settle. Tavi studies the chalk on his boot and catches Brin smiling."""

from math import cos, exp, sin

import numpy as np

from examples.test663.actors import Action, animate
from fableframe import Expression, GazeTrack, Mouth
from fableframe.animation import blink, curve, ease

from .fencing import equip
from .motion import PLANT, SLIP
from .players import player
from .rehearsal import STATIONS, world

# Both targets move during the shot. Brin spots the error first and
# watches his partner discover it. Tavi only joins in after a long beat.
LOOK = (
    GazeTrack((0, "sole"), (0.693, "eyes", 0.179), (1.377, "mouth"), (1.58, "eyes")),
    GazeTrack((0, "sole"), (1.257, "eyes", 0.314), (1.816, "mouth"), (2.063, "eyes")),
)


def reaction(t, second):
    phase = t - (1.812 if second else 1.121)
    if second:
        lift = ease(t, 0.895, 1.467)
        beat = ease(t, 0.079, 0.452) - ease(t, 0.693, 0.989)
        wince = ease(t, 1.453, 1.674) - ease(t, 1.72, 1.987)
        raise_head = ease(t, 0.956, 1.408)
        turn = ease(t, 0.821, 1.237)
        face = (
            55 - 59 * raise_head + 4 * beat + 9 * wince,
            -3 + 8 * lift - 11 * wince,
            -13 - 34 * turn,
        )
        eyes = (0.327, 1.04, 1.72)
        smile, brows, corner, opening = curve(
            t,
            (0, (0.169, 0.186, 0.092, 0.15)),
            (0.44, (-0.15, 0.412, 0.145, 0.43)),
            (0.698, (-0.113, 0.34, 0.318, 0.26)),
            (0.987, (-0.221, -0.142, 0.398, 0.015)),
            (1.432, (-0.146, 0.451, 0.264, 0.077)),
            (1.706, (-0.107, -0.131, 0.055, 0.029)),
            (1.916, (0.229, 0.236, -0.611, 0.088)),
            (2.167, (0.667, 0.081, -0.274, 0.539)),
            (2.404, (0.714, -0.082, -0.074, 0.211)),
        )
        pinch = 0.21 + 0.38 * beat + 0.321 * wince
        shift = (-0.031, -0.156 - 0.024 * lift, -0.152 + 0.014 * lift)
        chest = (29 + 4 * beat - 22 * raise_head, -3 * wince, -12 * lift)
        right = (-0.424, -0.465, 0.682 - 0.037 * beat, 92, 0, 0)
        left = (0.357, -0.319, 0.688, 0, 0, 0)
        feet = ((-0.035, -PLANT - SLIP, 0, 0), (0.024, 0.208, 0, 31))
        press = ease(t, 0.617, 0.874) - ease(t, 1.277, 1.397)
    else:
        lift = ease(t, 0.417, 0.991)
        beat = ease(t, 0.17, 0.641)
        face = (47 - 38 * lift, 7 * beat - 3.15, -4 + 40 * lift)
        eyes = (0.521, 1.256, 1.635)
        smile, brows, corner, opening = curve(
            t,
            (0, (0.062, 0.081, 0.094, 0.146)),
            (0.53, (0.278, 0.223, 0.501, 0.058)),
            (0.891, (0.264, 0.19, 0.419, 0.051)),
            (1.126, (0.514, 0.421, 0.251, 0.239)),
            (1.327, (0.817, 0.207, 0.251, 0.544)),
            (1.469, (0.621, 0.054, 0.169, 0.274)),
            (1.664, (0.791, -0.031, 0.23, 0.437)),
            (2.19, (0.515, 0.251, 0.027, 0.164)),
        )
        pinch = 0.291 - 0.216 * beat
        shift = (0.017, -0.069, -0.038)
        chest = (12 - 11 * lift, 4 * beat, 11 * lift)
        right = (-0.349, -0.328, 0.722, 102, 0, 0)
        left = (0.259, -0.29, 0.762, 0, 0, 0)
        feet = None
        press = ease(t, 0.39, 0.712) - ease(t, 0.947, 1.108)
    laugh = ease(phase, -0.106, 0.155) - ease(phase, 0.403, 0.971)
    jolt = sin(20 * phase) * exp(-2.39 * max(0, phase)) * laugh
    breath = sin(t * 3.65 + second * 2.7) * (1 - laugh)
    a = Action(
        shift=np.add(shift, (0, 0, 0.005 * breath + 0.011 * jolt)),
        chest=np.add(chest, (4.7 * jolt + 1.417 * breath, 1.271 * jolt, 0)),
        face=np.add(face, (12 * jolt - 4.1 * laugh + breath, 2.426 * jolt, 0.618 * breath)),
        feet=feet,
        right=tuple(np.add(right, (0, -0.04 * lift, 0.029 * breath + 0.038 * jolt, 0, 0, 0))),
        left=tuple(
            np.add(
                left, (0.011 * beat, -0.04 * lift, 0.03 * breath + 0.058 * lift + 0.027 * jolt, 0, 0, 0)
            )
        ),
        wind=0.191 + 0.248 * cos(3.2 * t) + 0.167 * lift,
        recoil=0.227 * jolt + 0.445 * beat,
    )

    def lid(offset):
        close = blink(t + offset, *eyes, duration=0.162, closing=0.36, hold=0.016)
        return close + (1 - close) * 0.084 * laugh

    expression = Expression(
        smile=smile,
        brows=brows,
        asymmetry=(-0.376 if second else 0.341) * beat,
        blink_left=lid(0.004),
        blink_right=lid(-0.004),
        mouth=Mouth(
            opening, roundness=0.314 * beat if second else 0.018, seal=press, spread=0.183 * laugh
        ),
        smile_bias=corner,
        furrow=pinch,
        squint=0.036 + 0.331 * laugh,
        flare=0.173 + 0.123 * breath + 0.29 * laugh,
    )
    return equip(player(animate(a, t), second, expression=expression), t)


def focus(knights, i, t):
    k, partner = knights[i], knights[1 - i]
    marks = {
        "sole": world(1, knights[1].pose.point("ankle.R", (0, -0.154, -0.031))),
        "eyes": world(1 - i, partner.eyes),
        "mouth": world(
            1 - i,
            partner.pose.point(
                "head", np.multiply((0, -0.967, -0.557), partner.actor.body.head_radius)
            ),
        ),
    }
    target = LOOK[i].at(t, world(i, k.eyes), marks)
    placement = STATIONS[i]
    return placement[:3, :3].T @ (target - placement[:3, 3])


def cast(t):
    knights = reaction(t, False), reaction(t, True)
    for i, k in enumerate(knights):
        k.expression.apply(k.pose, focus(knights, i, t))
    return knights
