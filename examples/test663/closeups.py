# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Brin tries to read the cards while a hammer keeps interrupting."""

from functools import lru_cache

import numpy as np

from examples.sliding_boot.players import player
from examples.sparring.grip import grip
from examples.sparring.king import practice_hammer
from examples.sparring.performance import MAUL_FACE, SHIELD_FACE
from fableframe import Camera, Expression, GazeTrack, Mouth, VisemeTrack, pull_focus, unproject
from fableframe.animation import SpringTrack, blink, curve, ease
from fableframe.geometry import transform

from . import fx
from .cards import H, W, layout
from .choice import choice
from .opening import opening
from .props import point
from .reaction import reaction
from .teaser import teaser

# The first half of the line is heard over the grid. Brin takes the
# question on camera. Cue peaks anticipate the vowels by a fraction of a frame.
QUESTION = VisemeTrack(
    (2.24, Mouth(0.12)),
    (2.42, Mouth(0.59, 0.19, 0.09)),
    (2.556, "SZ"),
    (2.711, "TDN"),
    (2.83, Mouth(0.158, 0.06)),
    (3.022, Mouth(0.081, 0.074)),
    (3.119, "KG"),
    (3.174, Mouth(0.263, 0.818)),
    (3.249, Mouth(0.461, 0.054, 0.619)),
    (3.33, "KG"),
    (3.426, Mouth(0.075, 0.067, 0.148)),
    (3.702, Mouth(0.148, 0.069, 0.061)),
    (3.846, "OO"),
    (3.935, Mouth(0.373, 0.102, 0.755)),
    (4.041, "SH"),
    (4.146, "KG"),
    (4.256, Mouth(0.839, 0.163, 0.311)),
    (4.37, "R"),
    (4.46, "TDN"),
    (4.574, Mouth(0.04, 0.023, 0.04)),
    (4.762, Mouth(0.034, 0.009, 0.021)),
    (4.882, Mouth(0.308, 0.029, 0.383)),
    (4.984, "EE"),
    (5.098, "L"),
    (5.16, "SZ"),
    (5.206, "MBP"),
    (5.247, "MBP"),
    (5.303, "EE"),
    (5.399, Mouth(0.207, 0.027, 0.69)),
    (5.601, Mouth(0.386, 0.179, 0.046)),
)


def strain(t):
    return ease(t, 0.09, 0.43) - ease(t, 0.51, 0.871)


def effort(t):
    return ease(t, 9.791, 10.177) - ease(t, 10.223, 10.584)


def expression(t):
    def eyes(lag):
        slow = blink(
            t - lag,
            2.721,
            3.664,
            5.263,
            10.173,
            11.419,
            12.612,
            20.464,
            21.387,
            22.69,
            23.923,
            duration=0.181,
            closing=0.342,
            hold=0.017,
        )
        fast = blink(t - lag, -1.314, -0.864, duration=0.156, closing=0.318, hold=0.009)
        return max(slow, fast)

    if t < 0:
        u = t + 1.5
        brace = strain(u)
        smile = -0.349 - 0.364 * brace
        brow = 0.51 - 0.902 * brace
        asym = 0.49 - 0.48 * brace
        lead = 0.46 - 0.647 * brace
        squint = 0.089 + 0.569 * brace
        furrow = 0.345 + 0.476 * brace
        breath = 0.364 + 0.377 * brace
        mouth = Mouth(0.159 + 0.373 * brace + 0.249 * ease(u, 0.69, 1.26), 0.201 + 0.261 * brace, 0.138)
    elif t < 9.5:
        flinch = ease(t, 2.37, 2.75) - ease(t, 2.8, 3.33)
        plea = ease(t, 4.637, 5.326)
        smile = curve(
            t,
            (2.25, -0.365),
            (2.71, -0.697),
            (3.144, -0.126),
            (3.71, -0.207),
            (4.33, 0.012),
            (4.86, -0.18),
            (5.424, -0.331),
        )
        brow = curve(
            t,
            (2.28, 0.61),
            (2.75, -0.126),
            (3.105, 0.781),
            (3.38, 0.354),
            (3.88, 0.097),
            (4.44, 0.345),
            (4.82, 0.248),
            (5.194, 0.64),
            (5.67, 0.59),
        )
        asym = curve(
            t,
            (2.37, 0.18),
            (3.185, 0.49),
            (3.86, -0.453),
            (4.327, 0.65),
            (4.871, -0.153),
            (5.47, 0.473),
        )
        lead = curve(t, (2.381, -0.39), (2.93, 0.347), (3.755, 0.163), (4.624, -0.229), (5.37, 0.094))
        squint = 0.411 * flinch + 0.283 * (ease(t, 3.348, 3.614) - ease(t, 3.972, 4.349))
        furrow = 0.399 + 0.373 * flinch - 0.239 * plea
        breath = 0.25 + 0.309 * flinch + 0.135 * plea
        mouth = QUESTION.at(t)
    elif t < 19:
        brace = effort(t)
        hover = ease(t, 10.217, 10.584) - ease(t, 10.974, 11.47)
        shock = ease(t, 11.318, 11.652) - ease(t, 12.148, 12.875)
        stop = ease(t, 12.164, 12.376) - ease(t, 12.763, 13.119)
        smile = -0.236 - 0.353 * brace + 0.497 * hover - 0.42 * shock - 0.239 * stop
        brow = 0.377 - 0.377 * brace - 0.113 * hover + 0.534 * shock
        asym = curve(
            t,
            (9.647, 0.349),
            (10.217, -0.2),
            (10.652, 0.418),
            (11.631, -0.179),
            (12.401, 0.531),
            (13.28, 0.07),
        )
        lead = 0.614 * hover + 0.099 * brace - 0.288 * stop
        squint = 0.493 * brace + 0.234 * hover + 0.108 * stop
        furrow = 0.157 + 0.356 * hover + 0.471 * brace + 0.448 * stop
        breath = 0.27 + 0.364 * brace + 0.248 * shock
        mouth = Mouth(
            0.059
            + 0.293 * brace
            + 0.812 * shock
            + (0.467 * stop + 0.27 * ease(t, 12.833, 13.236)) * (1 - shock),
            0.076 + 0.659 * shock + 0.398 * stop * (1 - shock),
            0.073,
            hover * 0.86,
        )
    else:
        pause = ease(t, 20.276, 20.712) - ease(t, 23.213, 23.671)
        read = ease(t, 21.272, 21.61) - ease(t, 21.793, 22.317)
        brace = ease(t, 23.628, 23.978)
        smile = -0.271 + 0.384 * pause - 0.377 * read - 0.31 * brace
        brow = 0.724 - 0.591 * pause + 0.105 * read - 0.78 * brace
        asym = curve(
            t,
            (19.9, 0.155),
            (20.437, -0.227),
            (20.896, 0.664),
            (21.541, -0.12),
            (22.371, 0.789),
            (23.143, 0.733),
            (23.552, 0.146),
            (24, -0.151),
        )
        lead = curve(
            t,
            (19.9, 0),
            (20.578, -0.106),
            (21.196, -0.383),
            (21.734, -0.173),
            (22.495, 0.689),
            (23.21, 0.606),
            (23.975, -0.318),
        )
        squint = 0.378 * pause + 0.481 * brace
        furrow = 0.25 + 0.347 * pause + 0.326 * brace
        breath = 0.78 - 0.543 * pause
        mouth = Mouth(
            0.758 - 0.709 * pause - 0.241 * brace, 0.646 - 0.533 * pause, 0.015, 0.967 * pause
        )
    return Expression(
        smile,
        brow,
        asym,
        eyes(0),
        eyes(0.0094),
        mouth,
        smile_bias=lead,
        squint=squint,
        furrow=furrow,
        flare=breath,
    )


TRACK = GazeTrack(
    (-1.5, "heal"),
    (-1.342, "incoming", 0.091),
    (-0.971, "heal", 0.105),
    (-0.647, "block", 0.091),
    (-0.412, "heal", 0.083),
    (2.301, "boss"),
    (2.799, "heart", 0.128),
    (3.036, "viewer", 0.101),
    (3.609, "left", 0.112),
    (4.175, "right", 0.087),
    (4.81, "left", 0.079),
    (5.183, "viewer", 0.138),
    (5.431, "boss", 0.097),
    (9.508, "block"),
    (9.788, "heal", 0.071),
    (9.996, "incoming", 0.092),
    (10.378, "heal", 0.104),
    (11.056, "target", 0.1),
    (11.512, "boss", 0.139),
    (12.195, "target", 0.13),
    (12.802, "light", 0.083),
    (13.083, "boss", 0.127),
    (19.92, "boss"),
    (20.495, "viewer", 0.103),
    (21.422, "verdict", 0.102),
    (21.937, "viewer", 0.098),
    (22.476, "near", 0.041),
    (22.623, "viewer", 0.067),
    (23.325, "boss", 0.114),
)


# A sudden light changes both eyes after a short neural delay. Let the
# pupils reopen more slowly as the sparks and the card glow fade.
PUPIL = SpringTrack(
    (-1.5, 0.085),
    (-1.12, 0.085),
    (-1.03, 0.257),
    (-0.61, 0.111),
    (0, 0.085),
    (10.35, 0.085),
    (10.47, 0.243),
    (10.96, 0.123),
    (11.51, 0.085),
    (11.98, 0.042),
    (13.05, 0.042),
    (13.23, 0.306),
    (13.75, 0.194),
    (15.16, 0.156),
    (16.71, 0.085),
    (19.92, 0.085),
    (20.487, 0.033),
    (21.12, 0.046),
    (21.71, 0.103),
    (22.61, 0.085),
    frequency=2.49,
    damping=1,
)


def impact(t):
    return -1.282 if t < 0 else 10.191


def label(pose, x, y):
    # The compositor rotates an expanded image around its centre. Rotate
    # the print position in the same frame (screen Y increases downward).
    cx, cy, width, angle = pose
    a = np.deg2rad(angle)
    dx, dy = (x - 270) * width / 540, (y - 301) * width / 540
    return cx + dx * np.cos(a) + dy * np.sin(a), cy - dx * np.sin(a) + dy * np.cos(a)


def focus(t, knight, cam):
    # The cards are composited later, in an 810 x 1440 design. Place the
    # actors' fixation marks along the same camera rays as the printed text.
    a = 9.5 + (t + 1.5) * 1.09 / 1.5 if t < 0 else min(12.78, max(9.5, t))
    left, right, *_ = layout(a, t < 0)
    plane = cam.focus * (0.437 - 0.184 * ease(t, 11.38, 11.96))

    def mark(x, y):
        return unproject(cam, (x, y, plane), (W, H))

    destinations = {
        "viewer": np.asarray(cam.eye),
        "near": np.add(cam.eye, (0.045, 0.0, -0.013)),
        "boss": np.array((1.164, -2.16, 2.104)),
        "incoming": np.array((0.594, -1.47, 1.554)),
        "left": np.array((-0.244, -1.147, 1.141)),
        "right": np.array((0.348, -1.066, 1.148)),
        "heart": mark(338, 109),
        "heal": mark(*label(left, 133, 454)),
        "block": mark(*label(right, 270, 454)),
        "target": mark(*label(left, 361, 455)),
        "light": mark(473, 861),
        "verdict": mark(434, 1034),
    }
    return TRACK.at(t, knight.eyes, destinations)


def shot(t, knight, cam):
    # Follow the old edit, with an extra arc around the teaser block. Move in to keep
    # the face legible above the published card and verdict graphics.
    delta = np.subtract(cam.eye, cam.target)
    direction = delta / np.linalg.norm(delta)
    head = knight.pose.point("head")
    if t < 0:
        u = ease(t, -1.47, -0.137)
        # See past the hammer head, then swing back to Brin's eyeline.
        direction = transform(rot=(0, 0, -13 * (1 - u)))[:3, :3] @ direction
        anchor = 0.316 - 0.014 * u
        gate = 1.114 - 0.084 * u
    elif t < 9.5:
        u = ease(t, 2.393, 5.578)
        anchor = 0.421 - 0.016 * u
        gate = 1.049 - 0.203 * u
    elif t < 19:
        snap = ease(t, 11.39, 11.726)
        anchor = 0.321 - 0.016 * ease(t, 10.655, 11.461) + 0.036 * snap
        gate = 1.081 - 0.138 * snap
    else:
        u = ease(t, 19.936, 20.52)
        anchor = 0.422 - 0.074 * ease(t, 20.812, 21.385)
        gate = 0.966 - 0.151 * u + 0.221 * ease(t, 23.241, 23.904)
    target = head + np.array((0, 0, (anchor - 0.50) * gate))
    target -= 0.092 * (head - (0, -0.05, 1.451))
    eye = target + direction * (gate * cam.lens / 36)
    return pull_focus(Camera(eye, target, cam.lens, None, 2.214, cam.roll), knight.eyes)


def equip(knight, t):
    # Fit the gauntlets to the longer arms. Lower the sword point as
    # Brin stares at the screen. Bring the shield up again on the last beat.
    a = knight.actor
    source = a.action
    shock = ease(t, 11.39, 11.72) - ease(t, 12.531, 13.119)
    guard = ease(t, 23.587, 23.976)
    brace = effort(t) if t >= 0 else strain(t + 1.5)
    ready = ease(t, 2.387, 2.756) - ease(t, 2.861, 3.257)
    # Reach past the pauldron when the blade comes upright over the cards.
    clear = ease(t, 10.282, 10.588) - ease(t, 11.337, 11.671)
    blade = np.add(
        source.right[:3], (-0.015 - 0.063 * clear, 0.007 - 0.157 * clear, 0.123 - 0.063 * shock)
    )
    tilt, yaw, roll = source.right[3:]
    blade_axes = transform(rot=(tilt + 0.5 * shock * 36, yaw - 8, roll))[:3, :3]
    a.weapon = grip(a, "R", blade, blade_axes, (-0.749, 0.171, 0.63))
    hand = np.add(
        source.left[:3],
        (0.034 + 0.028 * brace, -0.002, 0.154 + 0.08 * brace + 0.016 * ready - 0.055 * shock),
    )
    tilt, yaw, roll = source.left[3:]
    rim = transform(rot=(tilt + 3, yaw, roll - 14 * brace - 12 * guard))[:3, :3]
    a.shield = grip(a, "L", hand, rim, (0.761, 0.076, 0.586))
    # Let the embroidered cuffs turn with the new grips.
    for sign in "RL":
        twist = a.pose.axial_twist("wrist." + sign)
        a.pose.turn("foreTwist." + sign, (0, 0, 0.615 * twist))
        a.pose.turn("upperTwist." + sign, (0, 0, 0.16 * twist))
    return knight


def take(t):
    play = teaser if t < 0 else opening if t < 9.5 else choice if t < 19 else reaction
    source, cam = play(t)
    knight = player(source, False, expression=expression(t), pupil=PUPIL.at(t))
    equip(knight, t)
    cam = shot(t, knight, cam)
    knight.expression.apply(knight.pose, focus(t, knight, cam))
    return knight, cam


def maul_frame(shield, age):
    # Align the rounded striking stud to the small shield boss. Lift
    # away from the face before passing out of frame to camera right.
    normal = -shield[:3, 1]
    frame = shield @ transform(rot=(0, -57, 0)) @ transform(rot=(0, 0, 180))
    ratio = abs(age) / (0.146 if age < 0 else 0.222)
    frame[:3, 3] = point(shield, np.multiply(SHIELD_FACE, 0.741)) - frame[:3, :3] @ MAUL_FACE
    frame[:3, 3] += normal * (0.419 * ratio) + np.array((1.146, -0.379, 0.796)) * ratio**1.63
    return frame


@lru_cache(maxsize=2)
def strike(t):
    return point(take(t)[0].actor.shield, np.multiply(SHIELD_FACE, 0.741))


def block(knight, cam, lights, t, moment):
    age = t - moment
    if not -0.184 <= age <= 0.548:
        return [], lights
    bits, lights = fx.burst(cam, strike(moment), lights, age, scale=0.278, seed=29)
    if -0.184 <= age <= 0.322:
        bits.append(practice_hammer().moved(maul_frame(knight.actor.shield, age)))
    return bits, lights
