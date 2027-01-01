# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Camera tracking and focus for close-ups of Brin."""

from math import cos, sin

import numpy as np

from fableframe import Camera


def portrait(actor, angle, elevation, gate, lens, anchor, roll=0, follow=0.73, aperture=1.7):
    """Frame a moving performance. Track the skull but retain the impact of its recoil."""
    head = actor.pose.point("head")
    neutral = np.array([0, -0.045, 1.377])
    center = neutral + follow * (head - neutral)
    center[2] += gate * (anchor - 0.5)
    distance = gate * lens / 36
    a, e = np.deg2rad([angle, elevation])
    eye = center + distance * np.array([sin(a) * cos(e), -cos(a) * cos(e), sin(e)])
    aim = actor.pose.point(
        "head", (0, -0.825 * actor.body.head_radius, -0.033 * actor.body.head_radius)
    )
    focus = (aim - eye) @ ((center - eye) / distance)
    return Camera(tuple(eye), tuple(center), lens, float(focus), aperture, roll)
