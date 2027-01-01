# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Brin processes the result and braces for another blow."""

from fableframe.animation import blink, curve, ease, track

from .actors import Action, animate
from .camera import portrait


def reaction(t):
    look = ease(t, 20.384, 20.729)
    alarm = ease(t, 23.267, 23.765)
    guard = ease(t, 23.693, 23.982)
    start = ease(t, 19.946, 20.328)
    body = curve(
        t,
        (19.91, (0.01, -0.031, -0.062, 8, 3, 11)),
        (20.25, (0.013, 0.018, -0.027, -2, -4, 3)),
        (20.812, (-0.021, -0.001, -0.054, 6, -2, -3)),
        (21.54, (0.015, -0.019, -0.088, 14, -1, 2)),
        (22.854, (0.008, -0.024, -0.103, 16, 7, 5)),
        (23.62, (0.014, 0.042, -0.056, -1, 7, -7)),
        (24, (-0.067, 0.066, -0.153, 8, -14, -13)),
    )
    face = curve(
        t,
        (19.92, (-12, -7, 16)),
        (20.26, (-7, -3, 19)),
        (20.463, (-6, -5, 13)),
        (20.711, (0, 1, -4)),
        (21.105, (1, -2, -3)),
        (21.433, (6, 3, -5)),
        (22.479, (3, 6, -2)),
        (23.25, (4, 9, -5)),
        (23.723, (-14, -4, 17)),
        (24, (4, -13, 28)),
    )
    a = Action(
        shift=body[:3],
        chest=body[3:],
        face=face,
        left=(
            0.365 - 0.209 * guard,
            -0.331 - 0.075 * guard,
            0.791 + 0.421 * guard,
            -11 - 22 * guard,
            5,
            9,
        ),
        right=(-0.34, -0.23, 0.617 + 0.216 * alarm, 42 - 16 * alarm, -45 + 21 * alarm, 6),
        blink=blink(t, 20.464, 21.387, 22.69, 23.923, duration=0.189),
        gaze=track(
            t,
            (19.93, (0.043, 0.044)),
            (20.301, (0.055, 0.019)),
            (20.48, (0.002, 0.003)),
            (21.285, (0.006, 0.002)),
            (21.437, (0.019, -0.052)),
            (21.83, (0.006, -0.028)),
            (22.016, (0.003, 0.003)),
            (23.183, (0.0, 0.0)),
            (23.319, (0.069, 0.048)),
            (23.85, (0.042, 0.058)),
        ),
        mood=0.93 - 0.608 * look + 0.642 * alarm,
        squint=(
            0.31 * look + 0.26 * ease(t, 21.92, 22.58) - 0.54 * alarm,
            0.344 * look - 0.208 * ease(t, 21.69, 22.26) - 0.134 * alarm,
        ),
        speech=0.837 - 0.824 * look + 0.66 * alarm,
        wind=0.31 + alarm,
        recoil=guard,
        pull=curve(
            t,
            (20.016, 0.1),
            (20.736, -0.052),
            (21.64, -0.17),
            (22.368, 1.21),
            (23.16, 0.63),
            (24, -0.91),
        ),
    )
    actor = animate(a, t)
    cam = portrait(
        actor,
        -7 + 3 * start,
        1,
        1.154 - 0.211 * start + 0.32 * alarm,
        68,
        0.438 - 0.077 * ease(t, 20.84, 21.41),
        -1.7 + 0.86 * look + 3 * guard,
        0.879,
        1.7,
    )
    return actor, cam
