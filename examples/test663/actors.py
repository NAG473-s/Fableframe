# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Two independent character rigs and the controls for a single animation pose."""

from dataclasses import dataclass
from math import sin

import numpy as np

from fableframe import Anatomy, Joint, Pose
from fableframe.biped import CERVICAL, LUMBAR, SIDES, THORACIC, TOES, fingers
from fableframe.geometry import transform

BRIN = Anatomy(
    hip=0.702,
    knee=0.38,
    ankle=0.088,
    hip_width=0.231,
    foot=0.178,
    shoulder=1.074,
    shoulder_width=0.446,
    upper_arm=0.288,
    forearm=0.252,
    palm=0.109,
    neck=1.156,
    head=1.441,
    head_radius=0.206,
    eye_spacing=0.137,
)
MALLOW = Anatomy(
    hip=0.78,
    knee=0.465,
    ankle=0.149,
    hip_width=0.701,
    foot=0.335,
    shoulder=1.539,
    shoulder_width=1.336,
    upper_arm=0.585,
    forearm=0.538,
    palm=0.288,
    neck=1.755,
    head=2.283,
    head_radius=0.711,
    eye_spacing=0.52,
)
KNIGHT = BRIN.skeleton(
    (
        Joint("scarf", "chest", (-0.095, 0.079, 1.132)),
        Joint("fringe", "head", (0.035, -0.164, 1.611)),
        Joint("fringeTip", "fringe", (-0.029, -0.241, 1.598)),
        Joint("crest", "head", (0, -0.077, 1.645)),
        Joint("crestTip", "crest", (-0.07, -0.087, 1.703)),
        Joint("temple.R", "head", (-0.161, -0.138, 1.552)),
        Joint("templeTip.R", "temple.R", (-0.203, -0.121, 1.481)),
        Joint("temple.L", "head", (0.161, -0.138, 1.552)),
        Joint("templeTip.L", "temple.L", (0.203, -0.121, 1.481)),
        Joint("nape", "head", (0, 0.137, 1.429)),
        Joint("napeTip", "nape", (0, 0.138, 1.343)),
        Joint("scarf.2", "scarf", (-0.247, 0.192, 1.127)),
        Joint("scarf.3", "scarf.2", (-0.444, 0.258, 1.072)),
        Joint("scarf.4", "scarf.3", (-0.635, 0.402, 1.062)),
        Joint("scarf.tip", "scarf.4", (-0.795, 0.467, 1.078)),
    )
)
KING = MALLOW.skeleton(
    (
        Joint("ear.R", "head", (-0.557, -0.13, 2.314)),
        Joint("ear.L", "head", (0.557, -0.13, 2.314)),
        Joint("crown", "head", (0, -0.15642, 2.892)),
        Joint("beard", "jaw", (0, -0.541, 1.819)),
        Joint("beardTip", "beard", (0, -0.593, 1.589)),
        Joint("beard.R", "jaw", (-0.372, -0.61, 1.961)),
        Joint("beardTip.R", "beard.R", (-0.443, -0.57, 1.739)),
        Joint("beard.L", "jaw", (0.372, -0.61, 1.961)),
        Joint("beardTip.L", "beard.L", (0.443, -0.57, 1.739)),
        Joint("whisker.R", "head", (-0.55, -0.478, 2.25)),
        Joint("whiskerTip.R", "whisker.R", (-0.735, -0.451, 2.137)),
        Joint("whisker.L", "head", (0.55, -0.478, 2.25)),
        Joint("whiskerTip.L", "whisker.L", (0.735, -0.451, 2.137)),
        Joint("cape", "chest", (0, 0.446, 1.51)),
        Joint("cape.2", "cape", (0, 0.636, 1.154)),
        Joint("cape.3", "cape.2", (0, 0.701, 0.805)),
        Joint("cape.4", "cape.3", (0, 0.751, 0.476)),
        Joint("cape.tip", "cape.4", (0, 0.83, 0.187)),
        Joint("earTip.R", "ear.R", (-0.894, -0.13, 2.402)),
        Joint("earTip.L", "ear.L", (0.894, -0.13, 2.402)),
    )
)


@dataclass(frozen=True)
class Action:
    """All targets are in actor space. Tool controls are (x, y, z, pitch, tilt, turn)."""

    # Body motion relative to the planted feet. Angles are in degrees.
    shift: tuple = (0, 0, 0)
    chest: tuple = (0, 0, 0)
    face: tuple = (0, 0, 0)
    right: tuple | None = None
    left: tuple | None = None
    # Each step specifies lateral, fore-aft and vertical displacement and foot yaw.
    feet: tuple | None = None
    gaze: tuple = (0, 0)
    speech: float = 0.0
    squint: tuple = (0, 0)
    seal: float = 0
    tongue: float = 0
    blink: float = 0.0
    mood: float = 0.5
    curl: float = 0.77
    spread: float = 0
    pull: float = 0
    wind: float = 0
    recoil: float = 0


@dataclass
class Actor:
    pose: Pose
    body: Anatomy
    action: Action
    weapon: np.ndarray
    shield: np.ndarray | None

    @property
    def king(self):
        return self.pose.skeleton is KING

    @property
    def head(self):
        return self.pose.matrix("head") @ transform(scale=self.body.head_radius)


def rotation(angles):
    return transform(rot=angles)[:3, :3].astype(float)


def grip_axes(side):
    # The four curled fingers run along the grip, with the index nearest the guard.
    return np.array([[0, side, 0], [0, 0, 1], [side, 0, 0]], dtype=float)


def grasp(pose, body, side, sign, target, pole):
    """Solve around the hilt, then derive the prop from the actual wrist frame."""
    axes = rotation(target[3:])
    hand = axes @ grip_axes(side)
    offset = hand @ np.array([0, -0.24, -0.772]) * body.palm
    wrist = pose.reach("shoulder." + sign, "elbow." + sign, "wrist." + sign, target[:3] - offset, pole)
    pose.orient("wrist." + sign, hand)
    fingers(pose, sign, 1)
    result = transform(wrist + offset)
    result[:3, :3] = axes
    return result


def animate(action, t, king=False):
    a = action
    body, skeleton = (MALLOW, KING) if king else (BRIN, KNIGHT)
    cycle = sin(t * (2.92 if king else 3.78))
    rise = 0.009 * cycle if king else 0.004 * cycle
    dip = 0.094 if king else 0.064
    pose = skeleton.pose(np.add(a.shift, (0, 0, rise - dip)))
    angles = np.asarray(a.chest)
    flex = np.asarray(a.face) - angles
    turns = {
        "pelvis": angles * (0.17, 0.17, 0.28),
        "jaw": (a.speech * (10.5 if king else 8.6), 0, 0),
        "tongue": (-10 * a.speech, 0, 0),
        "tongueTip": (-15 * a.speech - 31 * a.tongue, 0, 0),
        "lipTop": (6 * a.speech, 0, 13 * a.seal),
        "lipBottom": (-7 * a.speech, 0, -13 * a.seal),
        "chin": (-6 * a.speech, 0, 0),
        "nose": (3 * a.mood, 0, 0),
    }
    for chain, motion in (
        ((*LUMBAR, "spine"), angles * (0.37, 0.37, 0.27)),
        ((*THORACIC, "chest"), angles * (0.46, 0.46, 0.45)),
        (("neck", *CERVICAL), flex * 0.79),
    ):
        for name in chain:
            turns[name] = motion / len(chain)
    for side, sign in SIDES:
        tension = a.mood - 0.5
        for bone, amount in (("browInner", 21), ("brow", 8), ("browOuter", -9)):
            turns[bone + "." + sign] = (amount * tension + side * a.pull * 7, 0, 0)
        narrow = a.squint[0 if side < 0 else 1] * (1 - a.blink)
        turns["lidTop." + sign] = (-57 * (a.blink + narrow * 0.47), 0, 0)
        turns["lidBottom." + sign] = (27 * (a.blink + narrow), 0, 0)
        turns["cheek." + sign] = (12 * tension, 0, 0)
        turns["lipCorner." + sign] = (a.mood * (22 if king else -8), 0, 0)
        turns["lipUpper." + sign] = (6 * a.speech + 2 * a.pull * side, 0, 0)
        turns["lipLower." + sign] = (-7 * a.speech, 0, 0)
        turns["nostril." + sign] = (0, side * (4 * a.recoil + 2.5 * cycle), 0)
        if king:
            turns["earTip." + sign] = (0, side * (8.5 * a.recoil - 3 * a.mood + 2 * cycle), 0)
    for i, suffix in enumerate((".2", ".3", ".4", ".tip")):
        if king:
            turns["cape" + suffix] = (3.4 * sin(t * 3 - 0.72 * i) - a.wind * 2.2, 0, a.wind * 3)
        else:
            turns["scarf" + suffix] = (0, 7.3 * sin(5 * t - i) + a.wind * 3.2, 4 * sin(3 * t - i))
    # The loose ends follow the base motion with a phase lag. Two links
    # per tuft keep the hairline and the beard roots seated against the skin.
    if king:
        turns["beardTip"] = (5 * cycle + 13 * a.recoil, 2 * a.wind, -0.12 * a.chest[2])
    else:
        turns["fringeTip"] = (4.5 * sin(5 * t - 0.59) + 7 * a.recoil, 3.8 * a.wind, -0.131 * a.face[2])
        turns["crest"] = (3 * cycle + a.recoil * 4, a.wind * 3, 0)
        turns["crestTip"] = (4.5 * sin(5 * t - 0.79), a.wind * 4, 0.09 * a.face[2])
        turns["nape"] = (-4 * cycle + a.recoil * 7, 2 * a.wind, 0.11 * a.face[2])
        turns["napeTip"] = (7 * sin(4 * t - 0.52), 3 * a.wind, 0.15 * a.face[2])
    for side, sign in SIDES:
        roll = sin(4.4 * t + side)
        if king:
            turns["beard." + sign] = (4 * roll + 7 * a.recoil, -3 * a.wind * side, -0.06 * a.chest[2])
            turns["beardTip." + sign] = (6 * cycle + 11 * a.recoil, 4 * roll, -0.15 * a.chest[2])
            turns["whisker." + sign] = (1.6 * roll, side * (3 * a.recoil + 3 * a.mood), 0)
            turns["whiskerTip." + sign] = (3.8 * roll, side * (5 * a.recoil + 5 * a.mood), 1.2 * cycle)
        else:
            turns["temple." + sign] = (4 * roll + 4 * a.recoil, 2 * side * a.wind, 0.07 * a.face[2])
            turns["templeTip." + sign] = (5 * cycle + 5 * a.recoil, 3 * side * a.wind, 0.11 * a.face[2])
    pose.turn_many(turns)
    pose.orient("head", rotation(a.face))
    if king:
        pose.turn("beard", (2.7 * cycle + 9 * a.recoil, 0, -a.chest[2] * 0.12))
        pose.turn("crown", (-4.2 + a.recoil * 5, 1.8 * cycle - a.face[1] * 0.26, 0))
        pose.turn("cape", (3 * cycle + a.wind * 12, 0, 0))
    else:
        pose.turn("fringe", (4 * a.recoil + 1.4 * cycle, a.wind * 4, 0))
        pose.turn("scarf", (4 * cycle, 7 * a.wind, -0.26 * a.chest[2]))
    stance = a.feet
    if stance is None:
        stance = (
            ((-0.09, 0.155, 0, -22), (0.112, -0.145, 0, 11))
            if king
            else ((-0.062, 0.123, 0, -24), (0.057, -0.102, 0, 10))
        )
    for (side, sign), step in zip(SIDES, stance, strict=True):
        pose.turn("eye." + sign, (-a.gaze[1] * 185, 0, a.gaze[0] * 190 - side * 2.5))
        if king:
            pose.turn(
                "ear." + sign,
                (0, side * (7.5 - 16 * a.mood + 12 * a.recoil + 3.6 * sin(t * 6 + side)), 0),
            )
        dx, dy, dz, yaw = step
        foot_x = side * body.hip_width * 0.5 + dx
        pose.reach(
            "hip." + sign,
            "knee." + sign,
            "ankle." + sign,
            (foot_x, dy, dz + body.ankle),
            (foot_x + 0.35 * side, -1.02, body.knee),
        )
        flex = min(dz * 144, 25.0)
        pose.orient("ankle." + sign, rotation((flex, 0, yaw)))
        pose.turn("toe." + sign, (-flex, 0, 0))
        for toe in TOES:
            pose.turn(toe + "1." + sign, (flex * 0.18, 0, 0))
        pose.turn("thighTwist." + sign, (0, 0, 0.31 * yaw))
        pose.turn("patella." + sign, (0.20 * flex, 0, 0))
    if king:
        right = a.right or (-1.10, -0.72, 0.875, 118, -24, 0)
        left = a.left or (1.32, -0.53, 0.85, 0, 24, 21)
    else:
        right = a.right or (-0.314, -0.363, 0.836, 16, -24, 0)
        left = a.left or (0.276, -0.342, 0.898, -9, 0, 17)
    for (side, sign), target in zip(SIDES, (right, left), strict=True):
        up = np.clip((target[2] - body.shoulder + 0.3) / body.upper_arm * 0.5, 0, 1)
        reach = np.clip(-target[1] / body.forearm * 0.5, 0, 1)
        pose.turn("clavicle." + sign, (0, -side * up * 16, -side * reach * 19))
    # Poles stay outside the ribcage even during cross-body swings.
    elbow_r = (-1.78, 0.37, 0.89) if king else (-0.78, 0.306, 0.505)
    weapon = grasp(pose, body, -1, "R", right, elbow_r)
    shield = None
    if king:
        pose.reach("shoulder.L", "elbow.L", "wrist.L", left[:3], (1.78, 0.4, 0.81))
        pose.orient("wrist.L", rotation(left[3:]))
        fingers(pose, "L", a.curl, a.spread, t)
    else:
        shield = grasp(pose, body, 1, "L", left, (0.82, 0.29, 0.59))
    for side, sign in SIDES:
        # Roll the sleeve toward the hand, without twisting the elbow joint.
        forearm = pose.matrix("elbow." + sign)[:3, :3]
        wrist = pose.matrix("wrist." + sign)[:3, :3]
        x = forearm.T @ wrist[:, 0]
        roll = 67 * x[1]
        pose.turn("foreTwist." + sign, (0, 0, 0.49 * roll))
        pose.turn("upperTwist." + sign, (0, 0, 0.18 * roll))
    return Actor(pose, body, action, weapon, shield)
