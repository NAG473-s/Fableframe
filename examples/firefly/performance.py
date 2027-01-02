# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Mira notices a firefly, offers it a landing place and lets it go."""

from dataclasses import dataclass
from math import cos, sin, tau

import numpy as np

from fableframe import Anatomy, Expression, GazeTrack, Mouth, SpringTrack, VisemeTrack, Walk
from fableframe.animation import blink, curve, ease
from fableframe.biped import FINGERS, fingers
from fableframe.geometry import transform

from .hands import PERCH, landing_patch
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
EXTENDED = 2.927
LANDING = 4.32
LAUNCH = 5.96


def hand_angle(t):
    return -99 + 5 * sin(t * 3.2 - 0.44), -9, -38


# Both pupils respond together after a short latency. The closer the
# firefly comes, the more light reaches the eyes. Release more slowly.
PUPIL = SpringTrack(
    (0, 0),
    (1.35, 0.016),
    (2.31, 0.039),
    (3.33, 0.087),
    (4.02, 0.096),
    (4.59, 0.141),
    (5.16, 0.156),
    (5.98, 0.193),
    (6.34, 0.158),
    (6.96, 0.062),
    (7.5, 0.017),
    frequency=1.62,
    damping=1,
)


def respiration(t):
    # Positive as the ribs fill. Catch a breath on seeing the light and
    # keep the chest quiet for the landing. A little double exhale follows
    # the tickle of six feet. Catch the next breath on the upward flutter.
    return curve(
        t,
        (0, 0.41),
        (0.79, -0.75),
        (1.097, -0.87),
        (1.62, 0.89),
        (1.86, 0.92),
        (2.76, -0.72),
        (3.85, 0.64),
        (4.28, 0.69),
        (4.56, 0.66),
        (4.87, 0.02),
        (5.047, 0.23),
        (5.34, -0.634),
        (5.97, -0.752),
        (6.34, 0.94),
        (6.61, 0.89),
        (7.5, -0.78),
    )


BREATH = VisemeTrack(
    (0, "rest"),
    (1.01, "rest"),
    (1.43, Mouth(0.22, 0.35)),
    (1.85, Mouth(0.33, 0.56)),
    (2.49, Mouth(0.137, 0.27)),
    (3.3, "rest"),
    (4.11, Mouth(0.16, 0.3)),
    (4.38, "rest"),
    (4.86, Mouth(0.327, 0.06, 0.28)),
    (5.017, Mouth(0.219, 0.01, 0.386)),
    (5.21, Mouth(0.452, 0, 0.504)),
    (5.73, Mouth(0.146, 0, 0.4)),
    (5.973, Mouth(0.073, 0.26)),
    (6.197, Mouth(0.39, 0.642)),
    (6.44, Mouth(0.36, 0.37)),
    (6.657, Mouth(0.44, 0.09, 0.21)),
    (7.06, Mouth(0.18, 0.05, 0.22)),
    (7.5, Mouth(0.23, 0, 0.27)),
)


@dataclass
class Acting:
    pose: object
    face: Expression
    bug: np.ndarray
    axes: np.ndarray
    palm: np.ndarray
    distance: float
    pulse: float
    flight: float
    plant: float

    @property
    def eyes(self):
        return self.pose.point("head", (0, -RADIUS * 0.926, -RADIUS * 0.042))


UP = transform(rot=(90, 0, 0))[:3, :3]


def beetle_axes(pose, t, flight):
    # Rotate the insect with the supporting hand. Compose its own pitch and yaw
    # without inheriting the wrist's downward bind direction.
    roll = curve(
        t,
        (0, -9),
        (0.65, 10),
        (1.72, -15),
        (2.51, 13),
        (3.4, -12),
        (4.14, 0),
        (LAUNCH, 0),
        (6.38, 21),
        (7.2, -11),
    )
    yaw = curve(
        t,
        (0, 81),
        (1.1, 47),
        (1.8, -18),
        (2.23, -73),
        (3.15, -46),
        (3.84, -7),
        (LANDING, -23),
        (4.78, -36),
        (5.62, -66),
        (LAUNCH, -46),
        (6.27, 16),
        (6.87, -58),
        (7.45, -121),
    )
    pitch = -5 - flight * (12 + 5 * sin(t * 13))
    # Once the hand is fully extended, follow the actual rig.
    wrist = pose.matrix("wrist.L") if t >= EXTENDED else transform(rot=hand_angle(t))
    return wrist[:3, :3] @ UP @ transform(rot=(pitch, roll, yaw))[:3, :3]


# Mira checks the path, notices the airborne glint, then checks the
# landing site on her own palm. The shorter looks follow details of
# the shell as the insect turns in place. Times are arrivals in seconds.
ATTENTION = GazeTrack(
    (0.0, "tree"),
    (0.493, "path", 0.064),
    (0.906, "shell", 0.129),
    (1.322, "light", 0.045),
    (1.946, "shell", 0.046),
    (2.342, "wing", 0.042),
    (2.767, "palm", 0.129),
    (3.015, "shell", 0.159),
    (3.496, "light", 0.047),
    (4.209, "wing", 0.044),
    (4.57, "shell", 0.039),
    (4.93, "light", 0.047),
    (5.389, "wing", 0.05),
    (5.827, "shell", 0.044),
    (6.097, "light", 0.048),
    (6.788, "shell", 0.05),
)


def watch(pose, t, bug, axes):
    """Fixate a common point with both eyes, including changes in depth."""
    center = (pose.point("eye.R") + pose.point("eye.L")) / 2
    targets = {
        "tree": (-0.5, -2.104, 1.606),
        "path": (-0.218, -2.718, 1.238),
        "shell": bug + axes @ (0.0007, -0.0015, 0.0008),
        "light": bug + axes @ (0.0002, 0.0023, -0.0003),
        "wing": bug + axes @ (-0.0019, -0.0003, 0.0013),
        "palm": pose.point("wrist.L", landing_patch()),
    }
    return ATTENTION.at(t, center, targets)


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


def satchel_frame(pose):
    # The upper hinge is sewn to a belt loop. Ride up over the forward
    # thigh without copying the entire hip rotation into the flap.
    pelvis = pose.matrix("pelvis")
    x, y, z = pelvis[:3, :3].T @ (pose.point("knee.R") - pose.point("hip.R"))
    pitch = np.degrees(np.arctan2(y, -z))
    swing = min(0, pitch - 1.8) * 0.72
    hinge = (-0.165, -0.062, 0.076)
    offset = (-0.179 + 0.22 * x, -0.084 + 0.062 * y, 0.073)
    return pelvis @ transform(offset, (swing, -2.6, -7.5)) @ transform(-np.array(hinge))


def rest_hand(pose, t, settle):
    # Two grips in the bag's local frame. Each key gives wrist position
    # (mm), Euler rotation (degrees), four finger curls, thumb curl and
    # elbow swivel (degrees). Move the elbow without pulling on the flap.
    grip = curve(t, (2.66, 0), (3.53, 0.9), (4.39, 0.16), (4.72, 0.01), (5.46, 0.93), (5.92, 0.29))
    hold = ease(t, 2.1, 2.85) * (1 - ease(t, 5.94, 6.46))
    a = np.array(
        [-260.14, -134.54, 119.89, 9.35, 42.06, 160.61, 0.3579, 0.2551, 0.1356, 0.1413, 0.4179, -12.04]
    )
    b = np.array(
        [-254.31, -138.96, 116.86, 6.90, 43.24, 160.57, 0.3517, 0.2464, 0.1290, 0.1248, 0.4248, -14.58]
    )
    target = a * (1 - grip) + b * grip
    bag = satchel_frame(pose)
    contact = bag[:3, 3] + bag[:3, :3] @ (0.001 * target[:3])
    free = curve(
        t,
        (1.7, (-0.397, -0.143, 0.038)),
        (2.073, (-0.368, -0.204, 0.088)),
        (2.51, (-0.332, -0.232, 0.107)),
        (5.92, (-0.338, -0.234, 0.118)),
        (6.43, (-0.331, -0.232, 0.111)),
        (7.04, (-0.354, -0.179, 0.057)),
        (7.52, (-0.372, -0.149, 0.035)),
    )
    relaxed = pose.point("pelvis", free)
    pole = pose.point("pelvis", (-0.511, 0.145, 0.241))
    pose.reach(
        "shoulder.R", "elbow.R", "wrist.R", relaxed + (contact - relaxed) * hold, pole, weight=settle
    )
    twist = curve(t, (1.53, 63), (2.7, 57), (5.88, 56), (6.54, 41), (7.48, 23))
    normal = pose.matrix("pelvis")[:3, :3] @ transform(rot=(11, twist, 131))[:3, :3]
    pose.orient("wrist.R", normal, weight=ease(t, 1.528, 2.656))
    pose.orient("wrist.R", bag[:3, :3] @ transform(rot=target[3:6])[:3, :3], weight=hold)
    pose.swivel("shoulder.R", "elbow.R", "wrist.R", hold * target[-1])
    curls = {}
    for i, digit in enumerate((*FINGERS, "thumb")):
        curl = curve(
            t - i * 0.026, (1.7, 0.315), (2.32, 0.194), (5.84, 0.217), (6.52, 0.143), (7.38, 0.267)
        )
        curls[digit] = curl * (1 - hold) + target[6 + i] * hold
    fingers(pose, "R", 0.315, 0.05, 0, curls=curls)


def performance(t):
    # The feet are in double support when the traveller stops.
    distance = curve(t, (-0.29, -0.263), (0, 0), (1.2, 1.103), (1.77, 1.54), (2.28, REST))
    # Bring the palm into view before the glance. Rotate the forearm
    # as the elbow opens so the hand reaches its mark without a wrist flick.
    raise_arm = ease(t, 1.58, EXTENDED)
    inhale = respiration(t)
    # Shoulder rise trails the ribs. Tiny delays let the neck and hand
    # cushion the impulse without adding a separate repeating idle loop.
    shoulders = respiration(t - 0.081)
    bend = 0.058 * ease(t, 1.88, 3.97) * (1 - ease(t, 5.57, 6.53))
    settle = ease(t, 1.7, 2.4)
    # Bring both soles down before leaning over the forward right foot.
    # A shift onto the back leg leads the upward glance as the insect leaves.
    plant = ease(t, 2.06, 2.496)
    sway, lean = curve(
        t,
        (1.84, (0, 0)),
        (2.27, (-0.018, 0.035)),
        (2.75, (-0.009, 0.027)),
        (3.53, (-0.023, 0.054)),
        (4.39, (-0.028, 0.063)),
        (4.92, (-0.019, 0.051)),
        (5.66, (-0.012, 0.056)),
        (6.32, (0.009, 0.025)),
        (6.97, (0.017, -0.035)),
        (7.5, (0.007, -0.024)),
    )
    startle = curve(t, (5.84, 0), (6.12, 1), (6.536, -0.11), (6.91, 0))
    chest = -1.53 * inhale + 6.5 * ease(t, 2.19, 4.0) - 9 * ease(t, 5.83, 6.41)
    pose = WALK.at(
        distance,
        origin=(0, REST, 0),
        swing=0.89 - 0.62 * settle,
        crouch=bend + settle * (0.014 - 0.0037 * inhale),
        plant=plant,
        balance=(sway, lean),
    )
    phase = tau * (distance / (2 * WALK.step) - 0.04)
    # Carry the turn through the spine. Stagger the ribs, shoulders and head
    # so the first reaction travels down the body and eases back out.
    roll = curve(t, (1.42, 0), (2.4, 1.6), (3.7, 3.1), (5.03, 1.6), (6.2, 2.6), (7.4, -0.9))
    twist = curve(t, (1.26, 0), (2.08, 3.6), (2.97, -0.67), (5.76, 1.14), (6.37, 4.2), (7.5, -6.4))
    pose.turn_many(
        {
            "L4": (chest * 0.13, roll * 0.42, twist * 0.22),
            "L2": (chest * 0.11, roll * 0.39, twist * 0.2),
            "T10": (chest * 0.12, roll * 0.19, twist * 0.24),
            "chest": (chest * 0.64, -3 * raise_arm, -7.5 * cos(phase) + 13 * raise_arm + twist * 0.34),
        }
    )
    yaw = curve(
        t,
        (0, -7),
        (0.72, -1),
        (1.22, 21.5),
        (1.75, 33),
        (2.48, 24),
        (3.19, 9.5),
        (3.58, 21),
        (3.844, 26.4),
        (4.326, 15.1),
        (4.843, 16.97),
        (5.134, 18.16),
        (5.452, 19.27),
        (5.72, 16.67),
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
        (2.64, 2.1),
        (2.805, 10.403),
        (3.022, -8.55),
        (3.12, -9.5),
        (3.34, -6.5),
        (3.86, 4.1),
        (4.31, 8),
        (4.64, 9),
        (5.14, 3),
        (5.76, 9.24),
        (5.97, 8.74),
        (6.14, 1.15),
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
    pitch += -0.68 * respiration(t - 0.129) - 0.77 * chest + nod
    yaw += -7 * raise_arm + 4.4 * cos(phase) - 0.69 * twist
    tilt -= 0.56 * roll
    pose.turn_many(
        {
            "neck": (0.27 * pitch, 0.16 * tilt, 0.28 * yaw),
            "C5": (0.092 * pitch, 0.092 * tilt, 0.117 * yaw),
            "C3": (0.117 * pitch, 0.135 * tilt, 0.157 * yaw),
            "head": (0.521 * pitch, 0.613 * tilt, 0.446 * yaw),
            "clavicle.L": (
                1.6 * shoulders,
                -4.7 * raise_arm - 2.4 * startle - 1.57 * shoulders,
                -4.2 * raise_arm + twist * 0.47,
            ),
            "clavicle.R": (
                -0.6 * shoulders,
                -1.32 * settle + 3.1 * startle + 1.41 * shoulders,
                1.67 * settle - 0.498 * twist,
            ),
        }
    )
    # Turn the palms inward during the walk, allowing the right thumb to
    # brush the outer flap instead of letting the fingers enter the bag.
    pose.turn("wrist.R", (-4, 4, 68 + 11 * settle))
    pose.turn("wrist.L", (-3, -3, -65))
    pose.turn(
        "shoulder.R",
        (
            4 + 20 * (0.89 - 0.62 * settle) * cos(phase),
            18.37 + 2.18 * cos(phase) ** 2 - 0.54 * sin(phase),
            0,
        ),
    )
    # Relax the far hand against the pouch and present the near palm.
    rest_hand(pose, t, settle)
    if raise_arm:
        goal = curve(
            t,
            (1.58, (0.33, -0.24, 0.94)),
            (2.777, (0.226, -0.418, 1.239)),
            (3.031, (0.232, -0.409, 1.223)),
            (3.94, (0.234, -0.395, 1.218)),
            (4.44, (0.218, -0.381, 1.201)),
            (5.24, (0.188, -0.374, 1.261)),
            (5.807, (0.199, -0.36, 1.232)),
            (6.12, (0.245, -0.37, 1.323)),
            (6.29, (0.267, -0.37, 1.39)),
            (7.04, (0.275, -0.316, 1.286)),
            (7.5, (0.236, -0.253, 1.184)),
        )
        goal = np.add(goal, (0.006 * sin(4 * t), REST - distance, 0.0046 * respiration(t - 0.157)))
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
        # Open the elbow before turning the palm up. Rotate around the line
        # to the wrist so the landing point and the insect stay in place.
        swivel = curve(
            t, (2.15, 0), (2.597, 21.97), (3.4, 8), (4.39, 5), (5.38, 1), (6.28, 13), (7.5, 6)
        )
        pose.swivel("shoulder.L", "elbow.L", "wrist.L", swivel)
    offer(pose, t, raise_arm)
    # Forearm roll follows the rotation of the hand. Isolate pronation
    # from wrist flexion, and let the loose cloth turn less than the palm.
    for sign in "LR":
        twist = pose.axial_twist("wrist." + sign)
        pose.turn("foreTwist." + sign, (0, 0, 0.53 * twist))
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
            (6.28, (0.082, -0.09, 0.17)),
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
        (5.96, 0.46),
        (6.183, 0.116),
        (6.46, 0.34),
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
        (5.89, 0.209),
        (6.201, 0.869),
        (6.58, 0.596),
        (7.5, 0.4),
    )
    # Lift the nearer brow a few frames ahead of its partner.
    asymmetry = curve(
        t,
        (0, 0.106),
        (1.18, -0.36),
        (1.56, -0.083),
        (2.68, 0.29),
        (3.86, 0.09),
        (4.831, -0.302),
        (5.49, -0.16),
        (5.95, 0.119),
        (6.05, -0.42),
        (6.24, 0.169),
        (7.49, -0.123),
    )
    # A corner catches just before the smile. The far cheek follows
    # several frames later and both relax when she draws breath.
    lead, furrow, squint = curve(
        t,
        (0.0, (0.11, 0.06, 0.07)),
        (0.763, (0.09, 0.34, 0.24)),
        (1.178, (-0.07, 0.17, 0.02)),
        (1.709, (0.04, 0.00, 0.00)),
        (2.671, (0.11, 0.26, 0.19)),
        (3.128, (0.43, 0.05, 0.05)),
        (3.55, (0.07, 0.08, 0.07)),
        (4.303, (-0.11, 0.27, 0.16)),
        (4.62, (-0.52, 0.06, 0.13)),
        (4.94, (-0.17, 0.02, 0.48)),
        (5.22, (-0.23, 0.01, 0.32)),
        (5.62, (0.04, 0.12, 0.49)),
        (5.95, (0.13, 0.10, 0.24)),
        (6.151, (-0.071, 0.01, 0.00)),
        (6.643, (0.271, 0.04, 0.084)),
        (7.5, (0.022, 0.01, 0.293)),
    )
    inhale = max(0, respiration(t + 0.092) - respiration(t - 0.051))
    flare = min(1.0, 0.081 + 0.704 * inhale + 0.18 * max(0, smile))
    closures = (0.752, 2.168, 3.54, 4.479, 5.923)
    face = Expression(
        smile,
        brows,
        asymmetry,
        blink(t, *closures, duration=0.189, closing=0.364, hold=0.026),
        blink(t - 0.009, *closures, duration=0.196, closing=0.372, hold=0.023),
        BREATH.at(t),
        smile_bias=lead,
        furrow=furrow,
        squint=squint,
        flare=flare,
    )
    axes = beetle_axes(pose, t, flight)
    face.apply(pose, watch(pose, t, bug, axes))
    pulse = 0.9 + 0.107 * sin(10 * t) + 0.18 * (1 - flight) + 0.37 * ease(t, 5.77, 6.28)
    return Acting(pose, face, bug, axes, palm, distance, pulse, flight, plant)
