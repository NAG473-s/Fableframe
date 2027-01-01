# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""The opening glimpse of the Heal button."""

from fableframe.animation import blink, curve, ease, track

from .actors import Action, animate
from .camera import portrait


def teaser(t):
    """A distinct close shot just before the click. No card is turned over."""
    u = t + 1.5
    alarm = ease(u, 0.046, 0.262) - ease(u, 0.4, 0.83)
    breath = ease(u, 0.57, 1.47)
    a = Action(
        shift=(0.023 * alarm, -0.031 * breath, -0.062 * alarm),
        chest=(7 + 10 * alarm, -4 + 8 * alarm, 9 - 17 * alarm),
        face=curve(
            u,
            (0, (8, -4, 4)),
            (0.15, (2, -11, 11)),
            (0.47, (7, -5, 9)),
            (0.79, (12, 2, -6)),
            (1.47, (8, 6, -14)),
        ),
        left=(0.37 - 0.031 * alarm, -0.374, 0.89 + 0.207 * alarm, -35, 7, 10),
        right=(-0.338, -0.318, 0.862 - 0.175 * alarm, 6 + 32 * alarm, -13 - 31 * alarm, 0),
        gaze=track(
            u,
            (0, (-0.045, -0.063)),
            (0.13, (0.047, 0.015)),
            (0.41, (0.047, 0.021)),
            (0.57, (-0.042, -0.067)),
            (1.4, (-0.028, -0.06)),
        ),
        blink=blink(u, 0.15, 0.624, duration=0.135),
        speech=0.15 + 0.46 * alarm + 0.23 * breath,
        mood=0.744 + 0.23 * breath,
        pull=-0.8 * alarm + 0.4 * breath,
        recoil=alarm,
        wind=0.45 + alarm,
    )
    actor = animate(a, t)
    cam = portrait(
        actor,
        8 - 14 * breath,
        7 - 4 * breath,
        1.48 - 0.148 * breath,
        62,
        0.345,
        -4 * alarm + 1.8 * breath,
        0.91,
    )
    return actor, cam
