# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""The spell lands on Mallow. A glance, a big grin and two words."""

from dataclasses import replace
from math import sin

import numpy as np

from examples.sparring.acting import eyes
from examples.sparring.grip import grip
from fableframe import GazeTrack, Mouth, VisemeTrack, aim_eyes, fingers, pull_focus
from fableframe.animation import SpringTrack, blink, curve, ease
from fableframe.skeleton import basis

from .reward import reward

# The approach, flash, glow and decay are on the spell's story clock.
# Hold the initial radius through impact at 13.634. The response follows.
PUPIL = SpringTrack(
    (13.25, 0),
    (13.78, 0),
    (13.91, 0.341),
    (14.13, 0.264),
    (14.73, 0.287),
    (15.38, 0.212),
    (16.32, 0.014),
    (16.86, 0),
    (17.46, -0.048),
    (18.28, -0.071),
    (19.76, 0),
    frequency=2.76,
    damping=1,
)
REPLY = VisemeTrack(
    (16.486, Mouth(0.128)),
    (16.717, Mouth(0.025, 0.01, 0.094, 0.72)),
    (16.778, "TH"),
    (16.874, Mouth(0.824, 0.06, 0.47)),
    (17.221, Mouth(0.966, 0.046, 0.591)),
    (17.523, Mouth(0.841, 0.031, 0.627)),
    (17.702, Mouth(0.613, 0.026, 0.577)),
    (17.794, "TDN"),
    (17.846, Mouth(0.198, 0.024, 0.173)),
    (17.935, "SZ"),
    (18.031, "MBP"),
    (18.144, "MBP"),
    (18.225, Mouth(0.871, 0.066, 0.247)),
    (18.355, "TDN"),
    (18.477, "EE"),
    (18.656, Mouth(0.163, 0.035, 0.788)),
    (18.784, Mouth(0.238, 0.015, 0.43)),
)
GLANCE = GazeTrack(
    (13.25, "knight"),
    (13.547, "orb", 0.107),
    (14.392, "chest", 0.091),
    (15.153, "knight", 0.124),
    (16.659, "viewer", 0.092),
    (18.923, "knight", 0.126),
)


def destination(t, actor, cam):
    pos = eyes(actor)
    return GLANCE.at(
        t,
        pos,
        {
            "knight": (-1.309, -3.935, 1.379),
            "orb": (-0.436, -2.729, 1.844),
            "chest": (-0.083, -2.07, 1.143),
            "viewer": cam.eye,
        },
    )


def salute(actor, t, wave):
    p = actor.pose
    phase = (t - 16.68) * 10.367
    follow = sin(phase - 0.61)
    x, y, z = curve(
        t,
        (13.25, (1.06, -0.633, 1.161)),
        (13.806, (1.164, -0.776, 1.458)),
        (14.427, (0.657, -1.079, 1.186)),
        (14.635, (0.458, -1.136, 1.079)),
        (15.137, (0.608, -0.994, 1.139)),
        (15.598, (1.039, -0.703, 1.297)),
        (16.043, (1.12, -0.557, 0.847)),
        (16.414, (1.227, -0.796, 1.056)),
        (16.681, (1.189, -0.763, 1.633)),
        (16.952, (1.044, -0.734, 1.968)),
        (17.68, (1.017, -0.728, 1.86)),
        (18.295, (1.027, -0.714, 1.832)),
        (19.023, (1.124, -0.692, 1.91)),
        (19.508, (1.181, -0.811, 1.529)),
        (19.935, (1.047, -1.082, 1.329)),
    )
    wrist = np.array(
        [
            x + 0.025 * wave + 0.062 * wave * sin(phase),
            y - 0.032 * wave - 0.012 * wave * follow - 0.049 * wave * (1 - sin(phase)),
            z + 0.027 * wave * sin(t * 9),
        ]
    )
    pole = curve(
        t,
        (13.25, (1.67, 0.02, 0.666)),
        (13.858, (1.43, -0.14, 0.611)),
        (14.671, (1.643, -0.317, 0.918)),
        (15.167, (1.581, -0.292, 0.965)),
        (15.621, (1.419, -0.133, 0.613)),
        (16.37, (1.641, 0.065, 0.69)),
        (16.84, (1.514, -0.559, 0.778)),
        (18.9, (1.494, -0.542, 0.78)),
        (19.8, (1.78, -0.127, 0.864)),
    )
    p.reach("shoulder.L", "elbow.L", "wrist.L", wrist, pole)
    roll = curve(
        t,
        (13.25, 44),
        (13.78, 67),
        (14.678, 67),
        (15.224, 49),
        (15.664, 69),
        (16.078, 66),
        (16.503, 31),
        (16.864, -57),
        (17.699, -64),
        (18.364, -51),
        (19.13, -80),
        (19.721, 42),
    )
    p.turn("wrist.L", (17.6 * wave, 12.2 * follow * wave, roll))


def mallet(actor, t):
    hold = curve(
        t,
        (13.25, (-1.28, -0.536, 1.645, -0.19, -0.26, 1)),
        (13.72, (-1.253, -0.913, 1.227, -0.25, -0.36, 1)),
        (14.08, (-1.416, -0.534, 1.416, -0.51, -0.24, 1)),
        (14.747, (-1.139, -0.573, 0.921, -1, 0.081, 0.346)),
        (15.622, (-1.293, -0.611, 1.014, -1, 0.092, 0.402)),
        (16.838, (-1.167, -0.647, 0.968, -1, 0.086, 0.429)),
        (18.847, (-1.227, -0.674, 0.925, -1, 0.136, 0.463)),
        (19.372, (-1.32, -0.462, 1.174, -0.81, 0.056, 0.783)),
        (19.94, (-1.173, -0.476, 2.095, -0.37, 0.063, 1)),
    )
    return grip(actor, "R", np.asarray(hold[:3]), basis(hold[3:]), (-1.781, 0.101, 0.733))


def delivery(a, t):
    # Ease into the spoken line out of the gasp and back to the grin.
    # Both sides of the joins inherit the underlying jaw velocity.
    mix = ease(t, 16.486, 16.667) - ease(t, 18.682, 18.784)
    syllable = REPLY.at(t)
    return replace(
        a,
        speech=a.speech + mix * (syllable.opening - a.speech),
        seal=a.seal + mix * (syllable.seal - a.seal),
        tongue=a.tongue + mix * (syllable.tongue - a.tongue),
        blink=blink(
            t,
            13.859,
            14.367,
            15.256,
            16.482,
            17.796,
            18.653,
            19.429,
            duration=0.184,
            closing=0.325,
            hold=0.017,
        ),
    )


def thanks(t):
    actor, cam, heal = reward(t, performance=delivery)
    wave = ease(t, 16.181, 16.874) - ease(t, 19.05, 19.77)
    p, a = actor.pose, actor.action
    salute(actor, t, wave)
    actor.weapon = mallet(actor, t)
    for sign in "LR":
        twist = p.axial_twist("wrist." + sign)
        p.turn("foreTwist." + sign, (0, 0, 0.59 * twist))
        p.turn("upperTwist." + sign, (0, 0, 0.18 * twist))
    curls = {
        name: np.clip(a.curl + (0.17 + 0.046 * sin(10.27 * t - i * 0.36)) * wave * (i - 1) / 3, 0, 1)
        for i, name in enumerate(("thumb", "index", "middle", "ring", "little"))
    }
    fingers(p, "L", a.curl, a.spread, t, curls=curls)
    # Give the outer fingertip a margin as the arm swings past the face.
    if t >= 16.25:
        cam = replace(
            cam,
            lens=cam.lens - 3.95 * wave,
            target=np.add(
                cam.target, (0.104 * wave + 0.046 * ease(t, 18.901, 19.273), -0.01, -0.043 * wave)
            ),
        )
    cam = pull_focus(replace(cam, fstop=1.332), eyes(actor))
    aim_eyes(p, destination(t, actor, cam))
    return actor, cam, heal
