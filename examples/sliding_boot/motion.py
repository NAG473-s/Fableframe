# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""The same input and action curves drive two independently solved poses.

All distances in metres. After the front foot lands only the right ankle
target changes. The chalk follows the actual solved heel, never the timer.
"""

from math import exp, sin

from examples.test663.actors import BRIN, Action, animate, rotation
from fableframe.animation import blink, curve, ease, track
from fableframe.geometry import transform

LIFT = 0.705
CONTACT = 1.21
SLIDE = 1.268
STOP = 1.838
RELEASE = 2.36
PLANT = 0.435
TOE = 0.205
HEEL = 0.095
LENGTH = TOE + HEEL
SLIP = LENGTH / 2
CHALK = PLANT - HEEL
LANE = -BRIN.hip_width * 0.5 - 0.035
FACING = transform(rot=(0, 0, 90))


def sole(t, second):
    """Advance, load, then recover. Both take off and land on the same frames."""
    step = ease(t, LIFT, CONTACT)
    recover = ease(t, RELEASE, 2.923)
    drag = SLIP * ease(t, SLIDE, STOP) if second else 0
    x = 0.112 + ((PLANT - 0.112) * step + drag) * (1 - recover)
    # A tucked toe clears the stone on the way out. Heel and toe plant together.
    rise = curve(
        t,
        (LIFT, 0),
        (0.826, 0.102),
        (0.963, 0.149),
        (1.087, 0.118),
        (1.166, 0.055),
        (CONTACT, 0),
        (RELEASE, 0),
        (2.513, 0.123),
        (2.68, 0.139),
        (2.923, 0),
    )
    pitch = curve(
        t,
        (LIFT, 0),
        (0.84, 11),
        (0.963, 5),
        (1.12, -9),
        (CONTACT, 0),
        (RELEASE, 0),
        (2.614, 14),
        (2.923, 0),
    )
    return x, rise, pitch


def strike(t, second):
    """A three-second fencing drill. The root and hands always receive identical inputs."""
    x, lift, pitch = sole(t, second)
    spring = ease(t, 0.50, 1.14) - ease(t, 2.34, 2.86)
    stretch = ease(t, 0.84, 1.26) - ease(t, 2.27, 2.76)
    hit = max(0, t - CONTACT)
    settle = sin(hit * 26) * exp(-hit * 9)
    breath = sin(t * 5.4)
    shift = curve(
        t,
        (0, (0.01, 0.002, -0.024)),
        (0.224, (0.018, 0.019, -0.012)),
        (0.551, (0.031, 0.051, -0.099)),
        (0.77, (0.023, 0.013, -0.081)),
        (0.97, (-0.01, -0.109, -0.054)),
        (1.165, (-0.026, -0.197, -0.126)),
        (1.31, (-0.032, -0.227, -0.178)),
        (1.67, (-0.026, -0.209, -0.162)),
        (2.197, (-0.026, -0.206, -0.158)),
        (2.413, (-0.021, -0.158, -0.169)),
        (2.697, (0.029, 0.002, -0.079)),
        (2.903, (0.006, -0.017, -0.046)),
        (3.15, (0.012, 0.021, -0.018)),
    )
    chest = curve(
        t,
        (0, (5, -2, 1)),
        (0.581, (15, 4, -26)),
        (0.964, (9, -4, 4)),
        (1.244, (19, -6, 28)),
        (1.535, (15, -3, 25)),
        (2.31, (13, -2, 24)),
        (2.753, (3, 3, -12)),
        (3.1, (4, -3, 3)),
    )
    thrust = curve(
        t,
        (0, (-0.31, -0.362, 0.843, 39, 5, 0)),
        (0.30, (-0.321, -0.417, 0.937, 38, 5, 3)),
        (0.63, (-0.37, -0.158, 0.807, 43, -5, -9)),
        (0.881, (-0.34, -0.316, 0.896, 69, -4, -1)),
        (1.067, (-0.25, -0.667, 0.837, 84, 6, 1)),
        (1.241, (-0.19, -0.942, 0.791, 90, 0, 1)),
        (1.61, (-0.205, -0.885, 0.81, 88, -1, 2)),
        (2.233, (-0.22, -0.86, 0.813, 89, -1, 3)),
        (2.515, (-0.328, -0.523, 0.81, 68, 6, 5)),
        (2.84, (-0.332, -0.345, 0.88, 46, 6, 3)),
        (3.08, (-0.31, -0.353, 0.865, 38, 4, 0)),
    )
    # The free arm counterbalances the foil, keeping the near knee visible.
    guard = curve(
        t,
        (0, (0.309, -0.313, 0.902, -10, 0, 27)),
        (0.644, (0.294, -0.411, 0.973, -17, 9, 25)),
        (1.237, (0.455, 0.049, 0.794, 7, 9, 65)),
        (2.33, (0.419, 0.035, 0.828, 10, 7, 58)),
        (2.886, (0.324, -0.379, 0.908, -17, 12, 26)),
        (3.13, (0.31, -0.34, 0.9, -7, 1, 25)),
    )
    a = Action(
        shift=shift,
        chest=chest,
        face=(4 + 8 * (1 - spring) + 6 * settle, -6 * stretch + breath, -20 + 8 * spring),
        right=thrust,
        left=guard,
        feet=((-0.035, -x, lift, 0), (0.024, 0.208, 0, 31)),
        gaze=(0.047, 0.019 + breath * 0.004),
        blink=blink(t, 0.38, 2.447, duration=0.121),
        squint=(0.08 + 0.36 * stretch, 0.13 + 0.27 * stretch),
        mood=0.46 - 0.35 * spring,
        pull=0.22 + 0.26 * spring,
        speech=0.04 + 0.24 * stretch + 0.03 * breath,
        wind=0.18 + spring + 0.18 * breath,
        recoil=0.16 * stretch + 0.92 * settle,
    )
    actor = animate(a, t)
    actor.pose.orient("ankle.R", rotation((pitch, 0, 0)))
    actor.pose.turn("toe.R", (0, 0, 0))
    return actor


def heel(actor):
    return -actor.pose.point("ankle.R", (0, HEEL, -BRIN.ankle))[1]


def introduction(t, second):
    """Two competitors check the other lane before raising their swords."""
    side = 1 if second else -1
    cue = ease(t, 0.28, 0.62)
    snap = ease(t, 1.19, 1.54)
    draw = ease(t, 0.70, 1.43)
    glance = cue - snap
    lower = ease(t, 1.91, 2.42)
    pulse = sin(4 * t + side)
    beat = ease(t, 2.786, 3.126)
    lock = ease(t, 3.484, 3.856)
    a = Action(
        shift=(-side * 0.015 * glance, 0.008 * pulse, -0.017 * lower + 0.012 * draw),
        chest=(4 + 0.9 * pulse, side * (1 + 4 * glance), side * (10 * draw - 6 * glance)),
        face=(
            4 + 8 * lower - 8 * glance - 10 * beat + 7 * lock,
            side * (0.8 + 7 * glance + 4 * beat - 8 * lock) - pulse,
            -side * (6 + 28 * glance - 5 * lower + 13 * beat - 9 * lock),
        ),
        gaze=(
            -side * (0.015 + 0.054 * (ease(t, 0.18, 0.33) - ease(t, 1.128, 1.28))),
            -0.046 * lower + 0.012 * glance + 0.087 * ease(t, 2.519, 2.661) - 0.028 * lock,
        ),
        mood=(0.66 if second else 0.78) - 0.46 * snap + 0.13 * glance,
        pull=side * (0.19 + 0.57 * glance),
        speech=0.047 + 0.14 * glance + 0.037 * pulse,
        blink=blink(
            t,
            0.227 if second else 0.855,
            1.292 if second else 1.61,
            2.413 if second else 2.718,
            duration=0.141,
        ),
        squint=(0.23 * glance + 0.36 * lock, 0.32 * glance + 0.28 * lock),
        right=(-0.281, -0.314, 0.738 + 0.147 * draw, 141 - 27 * draw, -13 + 13 * draw, 15),
        left=(0.281, -0.281, 0.768 + 0.09 * draw, -12, 0, 27),
        wind=0.52 + 0.35 * pulse,
    )
    actor = animate(a, t + second)
    smile(actor, 0.46 + 0.398 * glance - 0.54 * snap + 0.69 * beat - 0.11 * lock, side)
    return actor


def smile(actor, amount, side):
    for i, hand in [(-1, "R"), (1, "L")]:
        actor.pose.turn("lipCorner." + hand, (amount * (23 + 4 * i * side), 0, 0))


def reaction(t, second):
    """The champion looks down. His sparring partner tries to keep a straight face."""
    if second:
        look = ease(t, 0.08, 0.51) - ease(t, 1.15, 1.498)
        glance = ease(t, 1.117, 1.525)
        wince = ease(t, 1.813, 2.142)
        a = Action(
            shift=(0.019 * glance, -0.033 * look, 0.023 * glance - 0.039 * wince),
            chest=(4 + 12 * look, 2 - 8 * wince, -8 * glance),
            face=(
                1 + 28 * look - 9 * glance + 14 * wince,
                -6 + 4 * look + 9 * glance - 13 * wince,
                -4 - 10 * look - 24 * glance,
            ),
            gaze=(
                -0.014 - 0.056 * (ease(t, 1, 1.15)),
                track(
                    t,
                    (0.053, 0.035),
                    (0.179, -0.094),
                    (1.06, -0.082),
                    (1.211, 0.035),
                    (1.874, 0.01),
                    (2.09, -0.039),
                ),
            ),
            mood=curve(
                t,
                (0, 0.85),
                (0.36, 0.64),
                (0.59, 0.84),
                (1.413, 0.73),
                (1.8, 0.21),
                (2.42, 0.84),
                (2.91, 0.73),
            ),
            blink=blink(t, 0.275, 1.314, 1.953, duration=0.125),
            squint=(0.38 * wince, 0.065 * wince),
            pull=-0.57 * glance + 0.45 * look,
            speech=curve(
                t,
                (0, 0.17),
                (0.5, 0.52),
                (1.05, 0.34),
                (1.39, 0.11),
                (1.798, 0.018),
                (2.09, 0.39),
                (2.402, 0.18),
                (2.924, 0.08),
            ),
            wind=0.3 + 0.3 * look,
            recoil=0.4 * glance,
            right=(-0.237, -0.328, 0.735, 135, 0, 21),
            left=(0.326, -0.19, 0.751, -14, 0, 39),
        )
    else:
        lean = ease(t, 0.49, 1.12)
        laugh = ease(t, 1.411, 1.795)
        bounce = laugh * sin(16 * (t - 1.42))
        a = Action(
            shift=(0.019 * lean, -0.029 * lean, 0.012 * bounce),
            chest=(7 - 6 * laugh, 6 * lean, 4),
            face=(9 - 9 * lean + 2 * bounce, -4 - 3 * lean, 16 + 18 * lean),
            gaze=(0.067, -0.079 + 0.088 * ease(t, 0.622, 0.94)),
            mood=0.63 + 0.33 * laugh,
            speech=0.04 + (0.22 + 0.092 * bounce) * laugh,
            squint=(0.33 * laugh, 0.38 * laugh),
            blink=blink(t, 0.63, 1.556, 1.803),
            pull=0.39 * laugh,
            wind=0.339,
            right=(-0.36, -0.224, 0.72, 132, -16, 0),
            left=(0.318, -0.244, 0.727, 0, 0, 35),
        )
    actor = animate(a, t)
    amount = (
        (0.23 - 0.63 * look - 0.16 * glance + 0.93 * wince)
        if second
        else 0.04 + 0.32 * lean + 0.61 * laugh
    )
    smile(actor, amount, 1 if second else -1)
    return actor
