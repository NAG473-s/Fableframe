# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Mira notices a firefly, offers it a landing place and lets it go."""

from dataclasses import dataclass
from math import cos, sin, tau

import numpy as np

from fableframe import Anatomy, Expression, Mouth, VisemeTrack, Walk
from fableframe.animation import blink, curve, ease
from fableframe.biped import FINGERS, fingers
from fableframe.geometry import transform

from .portrait import EYES, RADIUS

RIG = Anatomy(
    hip=0.82,
    knee=0.443,
    ankle=0.084,
    hip_width=0.174,
    foot=0.192,
    shoulder=1.274,
    shoulder_width=0.341,
    upper_arm=0.283,
    forearm=0.241,
    palm=0.092,
    neck=1.356,
    head=1.509,
    head_radius=RADIUS,
    eye_spacing=2 * EYES * RADIUS,
).skeleton()
WALK = Walk(RIG, step=0.41, lift=0.071)
REST = 4.1 * WALK.step
LANDING = 4.32
LAUNCH = 5.96
# Target of the abdomen above the local hand surface.
PERCH = (0, -0.0338, -0.070)


def hand_angle(t):
    return -99 + 5 * sin(t * 3.2 - 0.44), -9, -38


BREATH = VisemeTrack(
    (0, "rest"),
    (1.01, "rest"),
    (1.43, Mouth(0.22, 0.35)),
    (1.85, Mouth(0.33, 0.56)),
    (2.49, Mouth(0.137, 0.27)),
    (3.3, "rest"),
    (4.11, Mouth(0.16, 0.3)),
    (4.38, "rest"),
    (4.71, Mouth(0.22, 0.09, 0.18)),
    (5.16, Mouth(0.39, 0, 0.49)),
    (5.73, Mouth(0.19, 0, 0.4)),
    (6.14, Mouth(0.045, 0.6)),
    (6.6, Mouth(0.41, 0.34)),
    (7.06, Mouth(0.18, 0.05, 0.22)),
    (7.5, Mouth(0.23, 0, 0.27)),
)


@dataclass
class Acting:
    pose: object
    face: Expression
    bug: np.ndarray
    palm: np.ndarray
    distance: float
    pulse: float
    flight: float

    @property
    def eyes(self):
        return self.pose.point("head", (0, -RADIUS * 0.926, -RADIUS * 0.042))


def offer(pose, t, lift):
    # Relax from the little finger inwards. It curls again when she feels the
    # feet, the index follows last. Release her thumb before the beetle leaves.
    rest = 0.309 - 0.288 * lift + 0.085 * ease(t, 6.42, 7.29)
    curls = {}
    for i, digit in enumerate(FINGERS):
        delay = (3 - i) * 0.042
        cup = curve(
            t - delay,
            (3.15, 0),
            (3.78, 0.019),
            (4.28, 0.002),
            (4.57, 0.123),
            (4.89, 0.077),
            (5.54, 0.109),
            (6.06, 0.002),
            (6.5, 0),
        )
        curls[digit] = rest + cup * (0.694 + 0.119 * i)
    curls["thumb"] = rest + curve(t, (3.14, 0), (4.31, 0.024), (4.61, 0.175), (5.54, 0.13), (5.9, 0))
    fingers(pose, "L", rest, 0.23 + 0.047 * lift, t, curls=curls)


def performance(t):
    # The feet are in double support when the traveller stops.
    distance = curve(t, (-0.29, -0.263), (0, 0), (1.2, 1.103), (1.77, 1.54), (2.28, REST))
    raise_arm = ease(t, 1.58, 3.54)
    breathe = sin(t * 3.2 - 0.44)
    bend = 0.058 * ease(t, 1.88, 3.97) * (1 - ease(t, 5.57, 6.53))
    settle = ease(t, 1.7, 2.4)
    chest = 1.25 * breathe + 6.5 * ease(t, 2.19, 4.0) - 9 * ease(t, 5.83, 6.41)
    pose = WALK.at(
        distance,
        origin=(0, REST, 0),
        swing=0.89 - 0.62 * settle,
        crouch=bend + settle * (0.014 + 0.004 * breathe),
    )
    phase = tau * (distance / (2 * WALK.step) - 0.04)
    pose.turn("chest", (chest, -3 * raise_arm, -7.5 * cos(phase) + 13 * raise_arm))
    yaw = curve(
        t,
        (0, -7),
        (0.72, -1),
        (1.22, 21.5),
        (1.75, 33),
        (2.48, 24),
        (3.19, 9.5),
        (3.81, 19.5),
        (4.326, 16),
        (5.07, 12),
        (5.72, 13),
        (6.37, 18),
        (6.87, 2),
        (7.5, -24),
    )
    pitch = curve(
        t,
        (0, 1),
        (0.89, 2),
        (1.44, -7),
        (2.36, 1),
        (2.79, 3.2),
        (3.12, -9.5),
        (3.34, -6.5),
        (3.86, 4.1),
        (4.31, 8),
        (4.64, 9),
        (5.14, 3),
        (5.76, 10),
        (6.12, 8),
        (6.745, -22),
        (6.98, -25),
        (7.53, -49.5),
    )
    tilt = curve(
        t, (0, -2), (1.28, -7), (2.28, 1), (3.43, 4), (4.28, -4), (5.2, -8), (6.8, 2), (7.5, 5)
    )
    # Let the lower neck lead the skull into a turn. A small delayed nod
    # follows the catch, then the shoulders release as the beetle leaves.
    nod = 1.8 * ease(t, 4.27, 4.45) - 1.8 * ease(t, 4.45, 4.77)
    pitch += 0.57 * breathe - 0.77 * chest + nod
    yaw += -7 * raise_arm + 4.4 * cos(phase)
    pose.turn_many(
        {
            "neck": (0.36 * pitch, 0.21 * tilt, 0.34 * yaw),
            "head": (0.64 * pitch, 0.79 * tilt, 0.66 * yaw),
            "clavicle.L": (-1.6 * breathe, -4.7 * raise_arm, -4.2 * raise_arm),
            "clavicle.R": (0.6 * breathe, -1.32 * settle, 1.67 * settle),
        }
    )
    # Turn the palms inward during the walk, allowing the right thumb to
    # brush the outer flap instead of letting the fingers enter the bag.
    pose.turn("wrist.R", (-4, 4, 68 + 33 * settle))
    pose.turn("wrist.L", (-3, -3, -65))
    pose.turn("shoulder.R", (4 + 20 * (0.89 - 0.62 * settle) * cos(phase), 11 + 3 * cos(phase) ** 2, 0))
    # Relax the far hand against the pouch and present the near palm.
    if settle:
        relaxed = np.array([-0.278, -0.157, 0.865 - bend])
        pose.reach("shoulder.R", "elbow.R", "wrist.R", relaxed, (-0.49, 0.136, 1.04), weight=settle)
    if raise_arm:
        goal = curve(
            t,
            (1.58, (0.33, -0.24, 0.94)),
            (2.91, (0.243, -0.41, 1.16)),
            (3.94, (0.234, -0.395, 1.218)),
            (4.44, (0.218, -0.381, 1.201)),
            (5.24, (0.163, -0.373, 1.267)),
            (5.83, (0.176, -0.36, 1.241)),
            (6.28, (0.232, -0.37, 1.39)),
            (7.04, (0.275, -0.316, 1.286)),
            (7.5, (0.236, -0.253, 1.184)),
        )
        goal = np.add(goal, (0.006 * sin(4 * t), REST - distance, 0.006 * breathe))
        pose.reach(
            "shoulder.L",
            "elbow.L",
            "wrist.L",
            goal,
            (0.516, -0.052, 0.716),
            weight=raise_arm,
        )
        # Palm normal -Y rotates toward +Z, fingers point toward the centre line.
        end = transform(rot=hand_angle(t))[:3, :3]
        pose.orient("wrist.L", end, weight=raise_arm)
    offer(pose, t, raise_arm)
    fingers(pose, "R", 0.315 + 0.095 * settle, 0.05, t)
    palm = pose.point("wrist.L", PERCH)
    approach = curve(
        t,
        (0, (-0.31, -0.23, 1.03)),
        (0.48, (0.13, -0.09, 1.26)),
        (1.02, (0.445, 0.061, 1.549)),
        (1.69, (0.473, -0.27, 1.608)),
        (2.53, (0.294, -0.481, 1.434)),
        (3.12, (0.127, -0.443, 1.538)),
        (3.76, (0.274, -0.43, 1.399)),
        (4.12, (0.219, -0.42, 1.358)),
        (LANDING, (0.164, -0.491, 1.281)),
    )
    flight = 1 - ease(t, 4.10, LANDING) + ease(t, LAUNCH, 6.25)
    bob = (0.008 * sin(12 * t), 0.009 * cos(16 * t), 0.009 * sin(t * 21))
    bug = np.add(approach, bob)
    bug += (palm - bug) * ease(t, 3.82, LANDING)
    if t >= LAUNCH:
        escape = curve(
            t,
            (LAUNCH, (0, 0, 0)),
            (6.28, (0.118, -0.09, 0.17)),
            (6.65, (-0.067, -0.17, 0.423)),
            (7.02, (-0.32, -0.17, 0.566)),
            (7.5, (-0.441, -0.032, 1.033)),
        )
        bug = palm + escape + np.multiply(flight, bob)
    smile = curve(
        t,
        (0, 0.06),
        (1.12, 0.13),
        (1.69, -0.03),
        (2.54, 0.02),
        (3.38, 0.29),
        (4.31, 0.035),
        (4.59, 0.23),
        (5.16, 0.83),
        (5.76, 0.69),
        (6.11, 0.22),
        (6.91, 0.73),
        (7.49, 0.84),
    )
    brows = curve(
        t,
        (0, 0.04),
        (1.38, 0.81),
        (2.25, 0.25),
        (3.42, 0.09),
        (4.43, 0.48),
        (5.34, 0.1),
        (6.58, 0.72),
        (7.5, 0.4),
    )
    closures = (0.752, 2.168, 3.54, 4.479, 5.923)
    face = Expression(
        smile,
        brows,
        0.26 * cos(2 * t - 0.265),
        blink(t, *closures, duration=0.189, closing=0.364, hold=0.026),
        blink(t - 0.009, *closures, duration=0.196, closing=0.372, hold=0.023),
        BREATH.at(t),
    )
    # Eyes acquire the new target first. Break the pursuit briefly to
    # glance at the open palm and refocus just before contact.
    target = pose.point("head", (0.052 * sin(5 * t), -2, -0.12))
    target += (bug - target) * ease(t, 0.769, 0.936)
    glance = ease(t, 2.638, 2.767) * (1 - ease(t, 2.899, 3.015))
    target += (palm - target) * 0.347 * glance
    target += np.array([0.0021 * sin(18 * t), 0.0015 * cos(24 * t), 0.0017 * sin(13 * t + 0.43)])
    face.apply(pose, target)
    pulse = 0.9 + 0.107 * sin(10 * t) + 0.18 * (1 - flight) + 0.37 * ease(t, 5.77, 6.28)
    return Acting(pose, face, bug, palm, distance, pulse, flight)
