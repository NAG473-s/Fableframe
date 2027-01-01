# SPDX-License-Identifier: Apache-2.0
"""A standalone armature study with a tracked wrist and planted feet."""

from math import cos, sin, tau

import numpy as np

from fableframe import Camera, Lighting, Material, human_skeleton, merge
from fableframe.biped import SIDES, fingers
from fableframe.geometry import ball, hoop

DURATION = 4
FPS = 24
SIZE = (720, 960)
BODY = human_skeleton()


def scene(t):
    angle = t * tau / DURATION
    sway = 0.06 * sin(angle)
    pose = BODY.pose((sway, 0, -0.084 + 0.032 * cos(angle)))
    pose.turn("chest", (5, -12 * sin(angle), 16 * sin(angle)))
    pose.turn("head", (-6, 8, 24 - 17 * sin(angle)))
    for side, sign in SIDES:
        pose.reach(
            "hip." + sign,
            "knee." + sign,
            "ankle." + sign,
            (0.193 * side, 0, 0.09),
            (0.42 * side, -1, 0.52),
        )
        pose.orient("ankle." + sign, np.eye(3))
    pose.reach("shoulder.R", "elbow.R", "wrist.R", (-0.24, -0.16, 0.97), (-0.54, 0.14, 1.07))
    pose.orient("wrist.R", np.eye(3))
    fingers(pose, "R", 0.34)
    target = (0.35 + 0.137 * sin(angle), -0.297, 1.44 + 0.259 * cos(angle))
    pose.reach("shoulder.L", "elbow.L", "wrist.L", target, (0.73, 0.14, 1.1))
    pose.orient("wrist.L", np.diag([-1, 1, -1]))
    fingers(pose, "L", 0.22, 0.67, t)
    marker = ball(pose.point("wrist.L"), 0.035, "ff8b38", Material.GLOW)
    stage = ball((0, 0, -0.065), (0.932, 0.932, 0.048), "245162", Material.METAL, n=54)
    band = hoop((0, 0, -0.036), 0.815, 0.006, "03eee6", Material.GLOW, n=64)
    camera = Camera((0.42 * cos(angle), -3.54, 1.3), (0, 0, 0.94), 54, fstop=5)
    light = Lighting(haze=(0.008, 0.018, 0.049), sky=(0.035, 0.096, 0.152), fog=0)
    return merge([pose.debug_mesh(0.009), marker, stage, band]), camera, light
