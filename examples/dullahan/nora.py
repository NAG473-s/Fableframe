# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Nora Flynn. Road performance, right-hand pinch, waterline acting and contact."""

from dataclasses import dataclass
from functools import lru_cache
from math import cos, sin, tau

import numpy as np

from examples.firefly.costume import traveller
from examples.firefly.performance import REST, WALK
from fableframe import Expression, Lamp, SpringTrack, fingers, merge
from fableframe import Material as M
from fableframe.animation import blink, curve, ease, track
from fableframe.geometry import ball, normalize, rgb, transform
from fableframe.skeleton import basis

from . import guinea
from .beats import DAWN, INTRO, NIGHT_THREE, NIGHT_TWO, SAFE
from .ford import spill
from .rider import grasp, point
from .speech import NORA, breath


def dread(t):
    return track(
        t,
        (0, 0.92),
        (1.5, 0.87),
        (9, 0.36),
        (11.87, 0.91),
        (17.92, 0.86),
        (19.69, 0.55),
        (21.89, 0.81),
        (22.91, 1),
        (24.69, 0.47),
        (27.11, 0.16),
        (30.29, 0.19),
        (33.4, 0.61),
        (34.89, 0.46),
        (36.08, 0.22),
        (36.96, 0),
        (41.53, 0),
        (42.79, 0.893),
        (44.37, 0.78),
        (45.51, 0.51),
        (47.9, 0.26),
        (50, 0.17),
        (52.51, 0.32),
        (54.27, 0.15),
        (55, 0.29),
        (58.27, 0.81),
        (59.9, 1),
        (63, 0.93),
        (64.61, 0.91),
        (66.76, 0.66),
        (68, 0.57),
        (70, 0.47),
        (72, 0.33),
        (74.53, 0.14),
        (80, 0.061),
        (82.12, 0.148),
        (84, 0.03),
        (85.86, 0),
    )


def emotion(t):
    fear = dread(t)
    relief = curve(
        t,
        (0, 0),
        (24.52, 0.07),
        (26.87, 0.48),
        (28.7, 0.67),
        (30, 0.085),
        (32.4, 0.01),
        (35.4, 0.03),
        (36.53, 0.61),
        (37.7, 0.89),
        (39, 0.78),
        (40.71, 0.97),
        (42.18, 0.67),
        (42.68, 0),
        (49.18, 0.11),
        (51.12, 0.31),
        (52.13, 0.14),
        (54.18, 0.21),
        (55, 0),
        (69, 0),
        (70.42, 0.14),
        (71.57, 0.013),
        (74.19, 0.1),
        (77.69, 0.31),
        (80.37, 0.53),
        (82.51, 0.24),
        (84.46, 0.65),
        (85.32, 0.81),
        (86.13, 0.87),
        (88, 0.45),
    )
    breathless = track(
        t,
        (0, 0.49),
        (1, 0.57),
        (12, 0.18),
        (17, 0.07),
        (17.86, 0.34),
        (19.16, 0.116),
        (22.58, 0.24),
        (23.12, 0.47),
        (24.4, 0.14),
        (26, 0.04),
        (29, 0),
        (34, 0.2),
        (36, 0),
        (41.96, 0.013),
        (42.72, 0.54),
        (43.48, 0.29),
        (44.19, 0.36),
        (45.23, 0.117),
        (49.69, 0.071),
        (50.76, 0),
        (54, 0.01),
        (57, 0.08),
        (58.46, 0.58),
        (59, 0.68),
        (60.1, 0.11),
        (60.64, 0.66),
        (61.49, 0.47),
        (62.33, 0),
        (63.53, 0.21),
        (63.91, 0),
        (64.94, 0.37),
        (66.49, 0.33),
        (68, 0.27),
        (68.39, 0.03),
        (70.1, 0.03),
        (72, 0.07),
        (74, 0.13),
        (77.8, 0.019),
        (82, 0.012),
        (83.61, 0.16),
        (84, 0),
    )
    close = blink(
        t,
        0.357,
        6.21,
        9.12,
        11.44,
        14.23,
        16.76,
        18.43,
        19.41,
        20.54,
        21.56,
        22.94,
        23.34,
        24.78,
        26.21,
        28.17,
        29.3,
        30.29,
        31.8,
        33.47,
        34.69,
        36.11,
        37.93,
        38.52,
        40.31,
        41.71,
        42.64,
        43.99,
        44.69,
        45.68,
        47.79,
        49.12,
        50.43,
        52.32,
        54.27,
        55.19,
        57.46,
        58.41,
        59.87,
        60.43,
        61.51,
        62.63,
        64.57,
        66.25,
        67.57,
        68.14,
        69.43,
        70.54,
        72.27,
        74.18,
        75.37,
        77.18,
        79.7,
        81.29,
        83.57,
        84.63,
        86.2,
        88.6,
        duration=0.197,
        closing=0.35,
        hold=0.021,
    )
    close = max(close, blink(t, 25.09, 36.17, 45.74, 60.29, 67.77, 85.94, duration=0.401, hold=0.096))
    brows = 0.53 * fear + 0.263 * relief + 0.093 * sin(t * 3.1)
    if 36.3 < t < 38.58:
        brows -= 0.396 * sin(np.pi * (t - 36.3) / 2.28)
    return Expression(
        -0.341 * fear + 0.87 * relief,
        brows,
        0.139 * sin(t * 1.692) + 0.22 * relief,
        close,
        min(1, close * 1.029),
        breath(NORA, t, breathless),
        smile_bias=0.163 * relief - 0.093 * direness(t),
        squint=0.097 * relief + 0.469 * direness(t),
        furrow=0.476 * fear + 0.16 * direness(t),
        flare=0.413 * fear,
    )


def direness(t):
    return ease(t, 58, 60.14) * (1 - ease(t, 66.51, 69.23))


def lift(t):
    return track(
        t,
        (0, 0.93),
        (1.51, 0.98),
        (2, 0),
        (17.71, 0),
        (18.74, 0.19),
        (19.69, 0.6),
        (20.67, 0.67),
        (21.9, 0.69),
        (22.48, 0.67),
        (22.934, 1),
        (23.86, 0.947),
        (25.21, 0.86),
        (26.41, 0.63),
        (27.44, 0.59),
        (28.46, 0.83),
        (29.39, 0.64),
        (29.77, 0),
        (34.57, 0),
        (35.62, 0.12),
        (36.13, 0.968),
        (36.83, 0.914),
        (37.67, 1),
        (38.35, 0.96),
        (39.51, 0.897),
        (40.8, 0.774),
        (41.78, 0.709),
        (42.69, 0.61),
        (43.11, 0.23),
        (45.4, 0.1),
        (46.62, 0),
    )


def blocking(t):
    """Place both soles on the road, then change to a buoyant root below deck."""
    x, y, z, yaw, speed = 0.412, -1.62, 0, 188, 0
    if NIGHT_TWO <= t < NIGHT_THREE:
        # Begin and end on double support seven steps apart. Each planted
        # foot stays fixed on a plank even as the stride slows before the horse.
        path = 7 * WALK.step
        speed = path * (1 - ease(t, 30.03, 34.61))
        angle = np.arcsin(0.441 / path)
        x = 0.652 - speed * sin(angle) + 0.287 * ease(t, 39.17, 42.66) - 0.28 * ease(t, 44.8, 48.66)
        y = -1.507 - speed * cos(angle)
        heading = 180 - np.degrees(angle)
        yaw = (
            heading
            + (192 - heading) * ease(t, 34.61, 35.27)
            - 12 * ease(t, 39.51, 42.35)
            + 27 * ease(t, 45.65, 48.57)
        )
    elif NIGHT_THREE <= t < SAFE:
        x, y, yaw = 0.44, -0.667, 174
        if t >= 58.2:
            z = curve(
                t,
                (58.2, 0),
                (58.58, -0.172),
                (59.11, -0.466),
                (59.64, -0.493),
                (60.13, -1.6),
                (60.34, -1.863),
                (60.7, -1.562),
                (61.38, -1.442),
                (62.28, -1.496),
                (62.96, -1.388),
                (63.74, -1.433),
                (64.37, -1.372),
                (65.12, -1.487),
                (66.18, -1.532),
                (66.57, -1.493),
                (67.09, -1.172),
                (67.59, -0.727),
                (68, -0.46),
            )
            z += 0.032 * sin(t * 7.33) * ease(t, 60.17, 60.76)
            z += 0.132 * ease(t, 67.17, 67.959)
            x = curve(
                t,
                (58.2, 0.44),
                (59.38, 0.493),
                (60.53, 0.287),
                (61.88, 0.085),
                (63, 0.131),
                (64.41, 0.017),
                (65.83, 0.141),
                (66.51, 0.147),
                (68, 0.043),
            )
            y = curve(
                t,
                (58.21, -0.667),
                (59.77, -0.331),
                (60.63, -0.43),
                (62.44, -0.4),
                (64.49, -0.261),
                (65.47, -0.16),
                (66.531, 0.069),
                (67.109, 0.162),
                (67.633, 0.536),
                (68, 0.763),
            )
            yaw = 184 + 7.61 * sin(t * 3.72) * (1 - ease(t, 65.04, 66.28))
    elif SAFE <= t < DAWN:
        x, y, z, yaw = 0.423, 4.039, 0.0, 191
    elif t >= DAWN:
        x, y, z, yaw = 0.697, 4.87 + 0.792 * (t - DAWN), 0, 180
        speed = -0.792 * (t - DAWN)
    return transform((x, y, z), (0, 0, yaw)), speed


def gesture(t):
    # Pitch above the horizontal is negative. The eyes leave the coin a few
    # frames before her nose does, and track the horse even when the head bobs.
    pitch, yaw, roll = curve(
        t,
        (0, (-9, -7, -3)),
        (1.37, (-15, 3, 5)),
        (9, (2, 6, 0)),
        (12.1, (-12, 1, 1)),
        (17.49, (-9, 6, -3)),
        (18.47, (8, -15, 2)),
        (19.73, (12, -26, 6)),
        (20.98, (6, -27, 4)),
        (21.54, (-14, 4, -3)),
        (22.91, (-6, -4, -1)),
        (23.41, (-13, 6, 4)),
        (24.82, (-9, 1, 6)),
        (25.46, (-3, -8, 2)),
        (26.56, (13, -28, 6)),
        (27.79, (9, -22, 5)),
        (28.64, (-8, -1, -7)),
        (29.42, (-13, 8, -9)),
        (30.09, (2, 9, 1)),
        (31.62, (7, 12, 2)),
        (32.8, (-17, 11, -4)),
        (34.15, (-13, 5, 4)),
        (35.56, (-12, 3, 1)),
        (36.13, (-7, -3, 3)),
        (36.65, (-13, 7, 9)),
        (37.36, (-6, 13, 13)),
        (38.08, (-9, 9, 4)),
        (38.54, (-1, -18, -3)),
        (39.77, (-4, 6, 4)),
        (40.61, (-8, 8, 7)),
        (41.8, (6, -29, 3)),
        (42.59, (13, -35, 0)),
        (42.89, (24, -38, -9)),
        (44.14, (31, -39, -9)),
        (45.12, (26, -12, -6)),
        (46.43, (-4, 4, 0)),
        (47.96, (-13, -3, 4)),
        (49.43, (-11, 1, 4)),
        (50.7, (-7, 1, 7)),
        (51.34, (-11, -5, -3)),
        (51.94, (-12, -7, -8)),
        (53.68, (-9, -8, -4)),
        (54.65, (3, 6, 0)),
        (56.82, (10, -14, -8)),
        (58.51, (13, -16, 11)),
        (59.61, (-12, 17, -8)),
        (60.34, (9, -5, 9)),
        (61.19, (-24, 17, -11)),
        (62.21, (-27, 13, -8)),
        (63.07, (-36, 7, -4)),
        (63.71, (-23, -2, 7)),
        (64.39, (-35, 3, 11)),
        (65.33, (-24, -8, 4)),
        (66.06, (-16, -23, -10)),
        (67.72, (13, -14, -13)),
        (68, (-1, -2, 4)),
        (68.77, (8, -4, 4)),
        (69.71, (-4, -9, -3)),
        (70.49, (-2, 1, -6)),
        (71.14, (-4, 1, -9)),
        (71.78, (-8, -3, -5)),
        (72.68, (-4, 1, 1)),
        (74.29, (-1, 4, 4)),
        (76.97, (-4, -1, 7)),
        (78.55, (-8, -3, 2)),
        (80.31, (-3, -3, -5)),
        (82.33, (-3, 6, -7)),
        (83.76, (4, 4, 0)),
        (84.36, (-3, -2, 2)),
        (84.77, (4, -3, 5)),
        (85.43, (-6, 1, 4)),
        (86.1, (-1, 5, 1)),
        (87.32, (-9, 39, -8)),
        (89.75, (1, 1, 3)),
    )
    return (
        pitch + 0.763 * sin(2.42 * t),
        yaw + 1.23 * sin(1.77 * t + 0.39),
        roll + 0.376 * sin(2.59 * t),
    )


def body(t):
    root, remaining = blocking(t)
    pace = REST - remaining
    travel = 1 if t >= DAWN else ease(t, 29.74, 30.03) * (1 - ease(t, 34.61, 34.92))
    fallen = direness(t)
    air = sin(3.41 * t) + 0.481 * sin(5.127 * t + 1.2)
    tension = dread(t)
    shift = 0.018 * sin(t * 1.767) + 0.01 * lift(t)
    bend = 0.019 + 0.011 * tension + 0.004 * air + 0.038 * fallen
    bend += 0.135 * ease(t, 58.1, 59.18) * (1 - ease(t, 59.67, 60.18)) + 0.118 * ease(
        t, 67.15, 67.96
    ) * (1 - ease(t, 68, 70))
    balance = 0.022 * tension + 0.021 * cos(t * 2.087)
    pose = WALK.at(
        pace,
        origin=(0, pace, 0),
        plant=1 - travel,
        crouch=bend,
        balance=(shift, balance),
        swing=0.79 - 0.392 * (1 - travel),
    )
    chest = -3.48 * tension - 0.86 * air + 3.4 * sin(2.14 * t) + 6 * fallen
    chest += track(
        t,
        (41.8, 0),
        (42.85, 18),
        (44.7, 21),
        (46.6, 1),
        (54, 1),
        (58, 4),
        (59, 12),
        (60.45, -7),
        (62, -4),
        (65, -7),
        (66.61, 7),
        (67.93, 13),
        (69.44, 5),
        (70.22, 0),
    )
    roll = 1.6 * cos(t * 3.9) - 3.6 * lift(t) + 5.2 * fallen * sin(4.5 * t)
    twist = -7.64 * lift(t) + 3.6 * air + travel * 4.87 * sin(tau * pace / 0.82)
    pitch, turn, tilt = gesture(t)
    pitch -= 0.83 * chest
    turn -= 0.83 * twist
    tilt -= 0.76 * roll
    pose.turn_many(
        {
            "L4": (0.14 * chest, 0.27 * roll, 0.22 * twist),
            "L2": (0.11 * chest, 0.35 * roll, 0.19 * twist),
            "T10": (0.16 * chest, 0.16 * roll, 0.17 * twist),
            "chest": (0.59 * chest, 0.22 * roll, 0.42 * twist),
            "neck": (0.27 * pitch, 0.16 * tilt, 0.28 * turn),
            "C5": (0.092 * pitch, 0.092 * tilt, 0.117 * turn),
            "C3": (0.117 * pitch, 0.135 * tilt, 0.157 * turn),
            "head": (0.521 * pitch, 0.613 * tilt, 0.446 * turn),
            "clavicle.R": (
                -2.61 * tension - 10.8 * fallen,
                3.71 * lift(t) + 1.62 * air + 26.6 * fallen,
                3.84 * lift(t) + 6.117 * fallen,
            ),
            "clavicle.L": (1.8 * tension, -2.14 * fallen - 0.98 * air, -3.39 * fallen),
            "wrist.R": (4, 1, 69),
            "wrist.L": (-4, 2, -77),
        }
    )
    return pose, root


def in_hand(pose, root, t):
    amount = lift(t)
    h = amount - 0.585
    slip = ease(t, 42.446, 42.713)
    grip = (1 - slip) * ease(t, 16.3, 17.4)
    if t < INTRO:
        grip = 1.0
    v = track(
        t,
        (0, -11),
        (17, -1),
        (19.64, -11),
        (21.64, -7),
        (22.91, 3),
        (24.8, 11),
        (27, 19),
        (28.42, 3),
        (30, 2),
        (35, -11),
        (36.13, 15),
        (37.73, -3),
        (38.55, 14),
        (39.65, -4),
        (41.32, -12),
        (42.38, 1),
        (42.711, 32),
        (43.32, 54),
    )
    tilt = -46 * (1 - amount) + 5.11 * sin(t * 3.18) + 14 * slip
    axes = transform(rot=(tilt, 177 - 11.42 * sin(t * 1.436) - 42 * (1 - amount), v))[:3, :3]
    xy = curve(
        t,
        (0, (-0.289, -0.334)),
        (17.38, (-0.329, -0.211)),
        (18.64, (-0.261, -0.326)),
        (19.87, (-0.116, -0.376)),
        (20.21, (-0.145, -0.399)),
        (21.54, (-0.178, -0.352)),
        (22.91, (-0.275, -0.448)),
        (23.93, (-0.229, -0.414)),
        (25.28, (-0.197, -0.339)),
        (26.77, (-0.162, -0.39)),
        (28.89, (-0.236, -0.322)),
        (31, (-0.319, -0.23)),
        (34.56, (-0.271, -0.183)),
        (36.17, (-0.268, -0.431)),
        (37.49, (-0.268, -0.317)),
        (38.64, (-0.247, -0.305)),
        (39.56, (-0.226, -0.314)),
        (41.38, (-0.258, -0.262)),
        (42.54, (-0.374, -0.239)),
        (42.89, (-0.499, -0.287)),
        (43.27, (-0.497, -0.274)),
        (44.58, (-0.426, -0.169)),
        (46.36, (-0.366, -0.224)),
    )
    goal = np.array((*xy, 1.128 + 0.399 * h + 0.012 * sin(t * 4.68) + 0.01 * sin(t * 6.87)))
    peak = 1.293 if t < 28 else 1.343
    if 0.0 <= t < INTRO:
        goal[2] = 1.345
    if t > 35.67:
        goal[2] += 0.05 * amount
    goal[2] = min(peak + 0.083, goal[2])
    if t < INTRO or 17.12 <= t < NIGHT_TWO or 33.67 <= t < 46.91:
        w = (
            1
            if t < INTRO
            else (
                ease(t, 17.12, 17.57)
                if t < NIGHT_TWO
                else ease(t, 33.67, 34.34) * (1 - ease(t, 45.68, 46.91))
            )
        )
        pose.reach("shoulder.R", "elbow.R", "wrist.R", goal, [-0.518, -0.11, 0.672], weight=w)
        pose.orient("wrist.R", axes, weight=w)
        fingers(
            pose,
            "R",
            0.4 - 0.273 * slip,
            0.041 + 0.35 * slip,
            t,
            curls={
                "thumb": 0.357 * grip + 0.027,
                "index": 0.047 + 0.055 * slip,
                "middle": 0.064 + 0.029 * slip,
                "ring": 0.361 - 0.283 * slip,
                "little": 0.458 - 0.324 * slip,
            },
        )
    return (
        root
        @ pose.matrix("wrist.R")
        @ transform((-guinea.PIN[0], guinea.PIN[1], -guinea.PIN[2]), rot=(0, 180, 0))
    )


@lru_cache(maxsize=1)
def takeoff():
    pose, root = body(guinea.SPIN)
    return in_hand(pose, root, guinea.SPIN)


def hands(t, pose, root):
    for sign in ("L", "R"):
        fingers(pose, sign, 0.241 + 0.046 * cos(t * 4.2), 0.11, t)
    if 54.83 < t < SAFE:
        # Keep the right palm in the same frame as the glove during the catch.
        close = ease(t, 66.55, 66.813)
        reach = ease(t, 64.7, 66.539)
        panic = direness(t)
        for s, sign in ((1, "L"), (-1, "R")):
            pulse = sin(5.23 * t + 1.53 * s)
            spread = ease(t, 57.46, 58.74) * (1 - ease(t, 67.31, 68))
            w = max(spread, reach)
            goal = pose.point("shoulder." + sign) + np.array(
                [
                    s * (0.213 + 0.119 * pulse),
                    -0.289 - 0.10 * cos(3.2 * t),
                    0.021 + 0.311 * pulse * panic,
                ]
            )
            pole = np.array([0.518 * s, 0, 0.853])
            q = grasp(t)
            q = root[:3, :3].T @ (q - root[:3, 3])
            # The hand extends slightly past the wrist under the gauntlet.
            forearm = normalize(q - pose.point("shoulder." + sign))
            axes = basis(-forearm, (-0.667, -1, 0.29))
            offset = q - axes @ np.array([0.006, -0.013, -0.089])
            if s == -1:
                goal = goal * (1 - reach) + offset * reach
                pole = pole * (1 - reach) + np.asarray([-0.543, -0.377, 1.064]) * reach
            pose.reach("shoulder." + sign, "elbow." + sign, "wrist." + sign, goal, pole, weight=w)
            if s == -1:
                pose.orient("wrist.R", axes, weight=reach)
            fingers(pose, sign, 0.044 + 0.547 * close if s < 0 else 0.126, 0.96 - 0.83 * close, t)
    elif SAFE <= t < DAWN:
        hold = track(
            t,
            (68, 0.27),
            (68.73, 0.86),
            (69.61, 0.64),
            (70.54, 0.71),
            (71.77, 0.16),
            (73, 0),
            (81.21, 0),
            (83.31, 0.41),
            (84.07, 0.94),
            (85.46, 0.92),
            (86.13, 0.37),
        )
        for s, sign in ((1, "L"), (-1, "R")):
            weight = max(0.28, 0.92 * hold) if s == -1 else 0.126 + 0.29 * hold
            goal = pose.point("neck", (0.113 * s, -0.199, -0.163))
            pose.reach(
                "shoulder." + sign,
                "elbow." + sign,
                "wrist." + sign,
                goal,
                [s * 0.463, -0.018, 0.723],
                weight=weight,
            )
            axes = transform(rot=(-159, 37 * s, -24 * s))[:3, :3]
            pose.orient("wrist." + sign, axes, weight=weight)
            fingers(pose, sign, 0.189 + 0.13 * hold, 0.23, t)
    else:
        pose.turn("shoulder.R", (2.1, 19.36 + 1.38 * sin(4 * t), 0))
    return in_hand(pose, root, t)


@dataclass
class Traveller:
    t: float
    pose: object
    face: Expression
    root: np.ndarray
    token: np.ndarray

    @property
    def eyes(self):
        return point(self.root, self.pose.point("head", (0, -0.116, -0.007)))

    @property
    def coin(self):
        return self.token[:3, 3]

    @property
    def right(self):
        return point(self.root, self.pose.point("wrist.R", (0.006, -0.013, -0.089)))


def acting(t, other=None):
    pose, root = body(t)
    token = hands(t, pose, root)
    if guinea.SPIN <= t <= 44.8:
        token = guinea.release(takeoff(), t)
    target = other if other is not None else (0.193, 0.531, 1.981)
    if t >= DAWN:
        target = np.array([-0.62, root[1, 3] + 2.03, 1.796])
    change = track(
        t,
        (17, 0),
        (18.34, 0),
        (18.466, 1),
        (21.039, 1),
        (21.223, 0),
        (25.17, 0),
        (25.36, 1),
        (27.87, 1),
        (28.08, 0),
        (38.11, 0),
        (38.251, 1),
        (38.72, 1),
        (38.861, 0),
        (41.19, 0),
        (41.371, 1),
        (45.49, 1),
        (45.71, 0),
    )
    if change:
        token_position = token[:3, 3] if t < 44.33 else (*guinea.COIN_FALL, -1.34)
        target = np.asarray(target) * (1 - change) + np.asarray(token_position) * change
    if NIGHT_THREE <= t < 60.6:
        target = (0.262, -0.109, -0.91)
    if 64.93 < t < SAFE:
        target = grasp(t)
    focus = root[:3, :3].T @ (np.asarray(target) - root[:3, 3])
    focus += np.array((0.023 * sin(3.73 * t), 0, 0.017 * cos(2.84 * t)))
    e = emotion(t)
    e.apply(pose, focus)
    return Traveller(t, pose, e, root, token)


def token_at(a, camera):
    t = a.t
    at = a.coin
    if t < INTRO or 17.4 <= t < NIGHT_TWO or 34.18 <= t < 44.2:
        mesh = guinea.die().moved(a.token)
        particles, lights = guinea.magic(at, t, camera)
        return merge([mesh, particles]), lights
    return merge([]), []


# Paired response to the coin, lightning and sunrise. The delay and slow
# recovery are independent of frame order, including on separate workers.
PUPIL = SpringTrack(
    (0, -0.074),
    (0.56, -0.074),
    (0.69, 0.339),
    (1.2, 0.14),
    (1.81, -0.068),
    (18.9, -0.068),
    (20.46, 0.027),
    (21.64, -0.013),
    (23.064, 0.014),
    (23.19, 0.353),
    (23.83, 0.166),
    (25.3, 0.055),
    (26.87, 0.097),
    (28.13, 0.052),
    (29.98, -0.079),
    (36.21, -0.064),
    (36.344, 0.376),
    (36.867, 0.167),
    (37.9, 0.063),
    (38.57, 0.087),
    (38.72, 0.229),
    (39.88, 0.059),
    (42.93, 0.017),
    (44.71, -0.084),
    (55.08, -0.082),
    (55.38, 0.211),
    (56.7, -0.064),
    (58.27, -0.071),
    (58.5, 0.249),
    (60.56, -0.093),
    (64.98, -0.083),
    (65.42, 0.135),
    (66.37, -0.057),
    (69.77, -0.043),
    (79.61, 0.062),
    (83.1, 0.116),
    (86.13, 0.18),
    (90, 0.206),
    frequency=2.41,
    damping=0.97,
)


def rivulets(model, t):
    """Sample the moving cheek surface and slide small lenses over it.

    The first surface in the traveller is the animated face. Work directly
    in its posed vertex chart so each drop follows the jaw, smile and turns.
    Ridges of the face split the flow. Lingering drops thin as she dries.
    """
    wet = ease(t, 55, 60) * (1 - ease(t, 69, 85.5))
    if wet < 0.005:
        return merge([])
    face = model.vertices[: 193 * 321].reshape(193, 321, 12)
    drops = []
    for i, (column, start, size, rate) in enumerate(
        (
            (202, 91, 0.00134, 1.79),
            (231, 129, 0.00191, 1.21),
            (104, 93, 0.00166, 1.32),
            (85, 126, 0.00114, 1.14),
            (159, 153, 0.00097, 0.68),
            (105, 87, 0.00092, 0.54),
            (187, 92, 0.00081, 0.61),
            (143, 147, 0.00112, 0.81),
        )
    ):
        phase = ((t - 56) * rate * 0.41 + i * 0.836) % 1
        radius = size * wet * ease(phase, 0, 0.136) * (1 - ease(phase, 0.673, 1))
        if radius < 0.00014:
            continue
        row = start - (start - 47 if start <= 129 else start - 138) * phase**1.61
        col = column + 1.77 * sin(phase * 5.623 + i)
        j, k = int(row), int(col)
        a, b = row - j, col - k
        p = (1 - a) * ((1 - b) * face[j, k] + b * face[j, k + 1]) + a * (
            (1 - b) * face[j + 1, k] + b * face[j + 1, k + 1]
        )
        tangent = normalize(face[j + 1, k, :3] - face[j, k, :3])
        normal = normalize(p[3:6])
        cross = normalize(np.cross(normal, tangent))
        orient = transform(p[:3] + 0.19 * radius * normal)
        orient[:3, :3] = np.column_stack([cross, normal, np.cross(cross, normal)])
        base = rgb("b28d78") * 0.48 + 0.84 * p[6:9]
        drops.append(
            ball((0, 0, 0), radius * np.array([1, 0.717, 1.43 + 0.75 * phase]), base, M.GEM, 12).moved(
                orient
            )
        )
        drops.append(
            ball(
                (0.25 * radius, 0.624 * radius, 0.512 * radius),
                radius * 0.227,
                rgb("addaf2") * 0.91,
                M.GLOW,
                8,
            ).moved(orient)
        )
    return merge(drops)


def traveller_mesh(a, camera, *, with_gold=True):
    t = a.t
    model = traveller(a, t, pupil=PUPIL.at(t))
    v = model.vertices
    tint = v[:, 6:9]
    hair = v[:, 11] == M.HAIR
    tint[hair] *= [0.623, 0.445, 0.419]
    cloth = v[:, 11] == M.FABRIC
    scarf = cloth & (tint[:, 0] > tint[:, 1] * 2.1)
    tint[scarf] *= [0.493, 0.35, 0.52]
    tint[cloth & ~scarf] *= [0.79, 1.118, 0.489]
    tint[v[:, 11] == M.CORNEA] = rgb("45784e")
    tint[v[:, 11] == M.METAL] *= [0.61, 0.661, 0.928]
    wet = ease(t, 54, 60) * (1 - ease(t, 70, 86.11) * 0.53)
    if wet:
        tint[cloth | hair] *= 1 - 0.311 * wet
        skin = v[:, 11] == M.COMPLEXION
        v[skin, 9] *= 1 - 0.307 * wet
    parts = [model.moved(a.root)]
    if wet:
        parts.append(rivulets(model, t).moved(a.root))
    eye = a.eyes
    lights = [
        Lamp(
            eye + np.array([-0.511, 0.69, 0.371]),
            (0.936, 0.527, 0.28),
            0.284,
            reach=2.3,
            target=eye,
            beam=75,
            feather=0.47,
        ),
        Lamp(
            eye + np.array([0.544, -0.49, 0.353]),
            (0.284, 0.878, 1.48),
            0.134,
            reach=2.1,
            target=eye,
            beam=78,
            feather=0.47,
        ),
        Lamp(
            eye + np.array([0.53, 0.61, 0.11]),
            (0.129, 0.151, 0.239),
            0.27,
            reach=1.87,
            target=eye,
            beam=61,
        ),
    ]
    if with_gold:
        mesh, gold = token_at(a, camera)
        parts.append(mesh)
        lights.extend(gold)
    if 60.2 < t < 67.89:
        for i in range(13):
            at = 60.33 + 0.562 * i
            if at - 0.029 < t < at + 0.63:
                hand = a.right if i % 2 else point(a.root, a.pose.point("wrist.L"))
                source = (hand[0], hand[1], -0.273)
                parts.append(spill(t, camera, source, at, 43, 0.543))
    return merge(parts), lights
