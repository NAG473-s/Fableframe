# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Test 663. Camera, action and lighting cues use seconds after the cold open."""

from functools import lru_cache
from math import cos, pi, sin

import numpy as np

from fableframe import Camera, Lighting, merge
from fableframe.animation import blink, curve, ease, track

from . import fx
from .actors import Action, animate
from .cast import character
from .duel import arena_camera, duel
from .garden import courtyard, decorations
from .grove import foliage

DURATION = 24
FPS = 24
SIZE = (1080, 1920)
CUTS = (0, 2.25, 136 / 24, 196 / 24, 9.5, 13.25, 16.25, 478 / 24)
SEED = 663


def outdoor(heal=0):
    return Lighting(
        key=(-0.53, -0.931, 0.55),
        sun=(0.85, 0.59, 0.395),
        key_color=(1.45 - 0.36 * heal, 1.10 + 0.34 * heal, 0.834 + 0.16 * heal),
        sun_color=(4.8, 2.52 + heal, 0.84),
        sky=(0.12, 0.53, 0.9),
        haze=(0.64, 0.72, 0.95),
        fog=0.017,
        exposure=0.67 + 0.10 * heal,
        bloom=0.58,
        ambient=0.886,
        key_radius=0.384,
        sun_radius=0.053,
        subsurface=0.0059,
        bounce=1.14,
        clouds=0.82,
        mist=0.009,
        vignette=0.127,
    )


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


def opening(t):
    # Recover from the first blow, glance at the last hit point, then look down.
    flinch = ease(t, 2.38, 2.78) - ease(t, 2.82, 3.35)
    u = ease(t, 2.6, 5.72)
    gaze = track(
        t,
        (2.43, (0.053, 0.046)),
        (2.84, (0.011, -0.01)),
        (3.13, (0.029, 0.056)),
        (3.47, (0.026, 0.061)),
        (3.74, (-0.058, -0.053)),
        (4.09, (-0.045, -0.041)),
        (4.27, (0.051, -0.047)),
        (4.73, (0.044, -0.039)),
        (4.88, (-0.04, -0.048)),
        (5.18, (-0.045, -0.051)),
        (5.28, (0.053, 0.057)),
    )
    body = curve(
        t,
        (2.22, (-0.012, -0.03, -0.079, 13, -8, 6)),
        (2.76, (-0.055, 0.046, -0.139, 9, -14, -13)),
        (3.4, (-0.036, 0.02, -0.04, -3, -5, 12)),
        (3.98, (0.013, -0.009, -0.062, 9, 7, 16)),
        (4.67, (0.017, -0.036, -0.035, 12, 4, -4)),
        (5.24, (0.043, -0.043, -0.079, 18, 3, -16)),
        (5.66, (-0.046, -0.057, -0.132, 15, -9, 25)),
    )
    a = Action(
        shift=body[:3],
        chest=body[3:],
        face=curve(
            t,
            (2.25, (-8, -7, 31)),
            (2.8, (1, -10, 22)),
            (3.38, (-10, 6, 17)),
            (3.63, (-6, 8, 17)),
            (3.96, (12, 1, -7)),
            (4.49, (9, -7, 9)),
            (5.12, (13, -4, -7)),
            (5.32, (2, -8, 8)),
            (5.66, (-13, 10, 27)),
        ),
        left=curve(
            t,
            (2.3, (0.265, -0.345, 0.953, -8, 7, 23)),
            (2.72, (0.264, -0.395, 1.066, -44, 7, 18)),
            (3.24, (0.383, -0.236, 0.852, -17, 0, 45)),
            (4, (0.317, -0.285, 0.757, -11, 0, 24)),
            (5.13, (0.367, -0.333, 0.811, -12, 0, 14)),
            (5.67, (0.455, -0.31, 0.951, -32, -6, 39)),
        ),
        right=curve(
            t,
            (2.3, (-0.31, -0.364, 0.871, 28, -27, -6)),
            (2.81, (-0.423, -0.244, 0.712, 59, -42, -6)),
            (3.5, (-0.333, -0.321, 0.866, 21, -24, 8)),
            (4.4, (-0.282, -0.365, 0.77, 7, -17, 3)),
            (5.2, (-0.327, -0.276, 0.717, 38, -12, 6)),
            (5.68, (-0.298, -0.519, 0.722, 84, -23, 3)),
        ),
        gaze=gaze,
        blink=blink(t, 2.727, 3.689, 5.264, duration=0.167),
        mood=0.74 + 0.166 * cos(4.19 * t),
        speech=curve(
            t,
            (2.41, 0.2),
            (2.77, 0.67),
            (3.04, 0.22),
            (3.39, 0.38),
            (3.75, 0.09),
            (4.36, 0.186),
            (4.8, 0.08),
            (5.14, 0.36),
            (5.48, 0.57),
            (5.67, 0.35),
        ),
        wind=0.4 + 0.53 * sin(t * 4.85),
        recoil=flinch,
        pull=cos(t * 3),
    )
    actor = animate(a, t)
    cam = portrait(
        actor,
        8 - 18 * u,
        -3 + 7 * u,
        1.271 - 0.218 * u,
        67,
        0.424 + 0.006 * u,
        3.8 * flinch - 1.6 * u,
        0.79,
    )
    return actor, cam


def choice(t):
    reveal = ease(t, 10.64, 11.44)
    snap = ease(t, 11.39, 11.72)
    flinch = ease(t, 9.81, 10.177) - ease(t, 10.23, 10.57)
    u = ease(t, 9.5, 10.72)
    gaze = track(
        t,
        (9.51, (0.041, -0.044)),
        (9.822, (-0.048, -0.047)),
        (10.006, (0.042, 0.024)),
        (10.235, (0.019, 0.009)),
        (10.432, (-0.059, -0.061)),
        (10.955, (-0.057, -0.063)),
        (11.256, (0.026, -0.058)),
        (11.57, (0.067, 0.023)),
        (11.825, (0.045, 0.055)),
        (12.52, (0.037, 0.031)),
        (12.74, (0.012, -0.034)),
        (13.13, (0.042, 0.053)),
    )
    body = curve(
        t,
        (9.5, (-0.031, -0.018, -0.06, 5, 6, 8)),
        (9.87, (0.021, -0.054, -0.085, 14, 0, -2)),
        (10.206, (-0.06, 0.051, -0.135, 9, -11, -11)),
        (10.57, (-0.022, -0.032, -0.059, 14, -2, 7)),
        (11.404, (0.019, -0.05, -0.067, 19, 3, 14)),
        (11.82, (-0.034, 0.044, -0.016, -8, -7, 4)),
        (12.33, (-0.012, 0.013, -0.04, -2, -2, 6)),
        (12.69, (0.015, -0.019, -0.076, 12, 7, 4)),
        (13.25, (0.028, -0.043, -0.036, 8, 12, 22)),
    )
    a = Action(
        shift=body[:3],
        chest=body[3:],
        face=curve(
            t,
            (9.5, (9, 4, 11)),
            (9.846, (14, 2, -2)),
            (10.057, (-4, -6, 17)),
            (10.233, (3, -10, 13)),
            (10.58, (14, -4, -12)),
            (10.979, (11, -5, -16)),
            (11.27, (12, 6, -2)),
            (11.59, (-4, 7, 18)),
            (11.81, (-11, -1, 22)),
            (12.33, (-7, -6, 14)),
            (12.746, (6, -4, 9)),
            (13.25, (-14, -7, 27)),
        ),
        left=(
            0.353 - 0.162 * flinch,
            -0.291 - 0.119 * flinch,
            0.82 + 0.253 * flinch - 0.119 * snap,
            -17 - 26 * flinch,
            0,
            14,
        ),
        right=(
            -0.343 - 0.047 * flinch,
            -0.261,
            0.87 - 0.177 * snap,
            25 + 14 * flinch,
            -16 - 39 * snap - 22 * flinch,
            0,
        ),
        gaze=gaze,
        blink=blink(t, 10.157, 11.42, 12.614, duration=0.155),
        mood=0.46 + 0.52 * reveal + 0.135 * flinch,
        squint=(0.22 * (1 - reveal), 0.13 * (1 - reveal)),
        speech=0.112
        + 0.3 * flinch
        + 0.85 * snap
        - 0.455 * ease(t, 12.286, 12.65)
        + 0.36 * ease(t, 12.78, 13.139),
        pull=0.71 * reveal - 0.63 * flinch,
        wind=0.37 + flinch + 0.59 * snap,
        recoil=flinch - 0.57 * snap,
    )
    actor = animate(a, t)
    cam = portrait(
        actor,
        9 - 17 * u + 19 * snap,
        5 - 8 * snap,
        1.519 - 0.135 * u - 0.194 * snap,
        61,
        0.336 - 0.054 * reveal + 0.064 * snap,
        1.7 + 4 * flinch - 4.3 * snap,
        0.901,
        1.55,
    )
    return actor, cam


def reward(t):
    heal = ease(t, 13.43, 14.76) * (1 - ease(t, 14.76, 16.29))
    smile = ease(t, 14.68, 15.54)
    gasp = ease(t, 13.58, 13.94) - ease(t, 14.07, 14.65)
    wave = ease(t, 16.181, 16.874) - ease(t, 19.05, 19.77)
    swing = sin((t - 16.68) * 10.367)
    follow = sin((t - 16.68) * 10.367 - 0.55)
    attack = ease(t, 19.14, 19.96)
    mouth = curve(
        t,
        (13.25, 0.126),
        (13.69, 0.035),
        (14.067, 0.919),
        (14.31, 0.45),
        (14.74, 0.19),
        (15.23, 0.37),
        (15.64, 0.728),
        (16.24, 0.148),
        (16.68, 0.016),
        (16.767, 0.171),
        (16.89, 0.865),
        (17.235, 0.942),
        (17.416, 0.825),
        (17.626, 0.449),
        (17.773, 0.134),
        (17.91, 0.056),
        (18.02, 0.0),
        (18.109, 0.0),
        (18.212, 0.876),
        (18.35, 0.113),
        (18.446, 0.415),
        (18.63, 0.226),
        (18.94, 0.492),
        (19.386, 0.179),
        (19.9, 0.23),
    )
    body = curve(
        t,
        (13.25, (-0.041, -0.028, -0.076, 9, -7, -13)),
        (13.71, (-0.097, -0.124, -0.141, 17, -12, -2)),
        (14.02, (0.025, 0.083, -0.081, -12, 6, 9)),
        (14.525, (0.028, -0.063, -0.137, 14, 4, 0)),
        (15.067, (0.016, -0.043, -0.102, 11, 0, 1)),
        (15.48, (0.012, 0.013, 0.013, -5, -3, -5)),
        (16.15, (0.038, -0.012, -0.066, 4, 4, 3)),
        (16.474, (0.095, -0.071, -0.147, 13, 9, 13)),
        (16.973, (-0.081, -0.016, -0.027, -3, -11, -7)),
        (17.62, (-0.032, -0.062, -0.074, 6, -3, -4)),
        (18.027, (-0.074, -0.039, -0.009, 3, -7, -11)),
        (18.35, (-0.049, -0.079, -0.067, 10, -4, -4)),
        (19.104, (-0.02, 0.024, -0.064, -4, 4, 3)),
        (19.946, (0.089, 0.046, -0.131, 13, 14, -23)),
    )
    face = curve(
        t,
        (13.263, (8, -4, -29)),
        (13.64, (17, -8, -21)),
        (14.057, (-11, 9, -14)),
        (14.635, (23, 5, -12)),
        (14.99, (19, 2, -8)),
        (15.456, (-12, -7, 4)),
        (15.819, (-4, 1, -1)),
        (16.318, (8, 6, -16)),
        (16.714, (2, 11, -8)),
        (16.927, (-4, 4, 3)),
        (17.342, (-8, -9, 4)),
        (17.86, (6, -4, -7)),
        (18.09, (-4, -9, 1)),
        (18.306, (7, 2, 6)),
        (18.82, (1, 6, 3)),
        (19.266, (3, 0, -6)),
        (19.933, (8, -7, -21)),
    )
    gaze = track(
        t,
        (13.43, (-0.04, -0.029)),
        (13.846, (0.003, -0.068)),
        (14.712, (-0.014, -0.079)),
        (15.069, (0.031, -0.047)),
        (15.292, (-0.008, 0.033)),
        (15.709, (-0.018, -0.003)),
        (16.361, (-0.031, -0.02)),
        (16.619, (0.007, 0.001)),
        (17.527, (-0.014, -0.014)),
        (18.36, (-0.016, -0.009)),
        (18.94, (-0.005, 0.014)),
        (19.351, (-0.045, -0.036)),
    )
    left = curve(
        t,
        (13.25, (1.084, -0.612, 1.121, 9, 31, 11)),
        (13.859, (1.32, -0.676, 1.442, 21, 65, 21)),
        (14.683, (0.48, -1.014, 1.059, 13, 97, 8)),
        (15.105, (0.572, -0.949, 1.14, 19, 109, 17)),
        (15.578, (1.279, -0.532, 1.28, 7, 67, 13)),
        (16.003, (1.223, -0.476, 0.863, 4, 24, 1)),
        (16.451, (1.183, -0.514, 0.97, 2, 48, -7)),
        (16.684, (1.416, -0.651, 1.529, 8, 105, -9)),
        (16.947, (1.138, -0.68, 1.976, 11, 162, -4)),
        (17.66, (1.086, -0.653, 1.861, 4, 173, -11)),
        (18.38, (1.112, -0.664, 1.816, 1, 166, -14)),
        (19.057, (1.181, -0.602, 1.936, 7, 158, -11)),
        (19.924, (0.972, -0.946, 1.37, 16, 56, 11)),
    )
    x, y, z, pitch, tilt, turn = left
    a = Action(
        shift=body[:3],
        chest=body[3:],
        face=face,
        left=(
            x - 0.101 * wave + 0.05 * swing * wave,
            y - 0.08 * follow * wave,
            z + 0.041 * wave * cos(t * 9),
            pitch,
            tilt + 27 * wave * follow,
            turn,
        ),
        right=curve(
            t,
            (13.262, (-1.28, -0.48, 1.631, 41, -16, -4)),
            (13.722, (-1.184, -0.731, 1.281, 81, -11, -12)),
            (14.026, (-1.391, -0.47, 1.361, 73, -29, 3)),
            (14.759, (-1.098, -0.546, 0.821, 121, 15, -9)),
            (15.634, (-1.236, -0.556, 0.877, 119, 21, -4)),
            (16.83, (-1.138, -0.532, 0.872, 118, 8, -11)),
            (18.87, (-1.219, -0.593, 0.846, 119, 12, -9)),
            (19.297, (-1.302, -0.493, 1.093, 83, 1, -8)),
            (19.947, (-1.146, -0.355, 2.079, 6, -24, 13)),
        ),
        gaze=gaze,
        blink=blink(t, 13.851, 14.368, 15.25, 16.459, 17.796, 18.653, 19.413, duration=0.16),
        speech=mouth,
        # The bilabial stop precedes the vowel in "buddy". The tongue
        # reaches forward for the initial "th" and touches the roof for "d".
        seal=ease(t, 17.933, 18.002) - ease(t, 18.112, 18.174),
        tongue=blink(t, 16.75, 18.353, duration=0.151),
        squint=(0.179 * wave + 0.054 * swing * wave, 0.163 * wave - 0.061 * follow * wave),
        mood=0.028 + 0.952 * smile - 0.76 * attack,
        curl=curve(
            t,
            (13.41, 0.84),
            (13.915, 0.102),
            (14.695, 0.277),
            (15.47, 0.176),
            (16.181, 0.791),
            (16.556, 0.817),
            (16.889, 0.02),
            (19.119, 0.061),
            (19.809, 0.876),
        ),
        spread=0.93 * wave + 0.473 * heal,
        pull=cos(t * 3),
        wind=0.47 * wave + gasp - 0.72 * attack,
        recoil=gasp - 0.36 * wave * swing,
    )
    actor = animate(a, t, True)
    if t < 16.25:
        u = ease(t, 13.52, 16.18)
        cam = Camera(
            (-0.818 + 0.947 * u, -6.61 + 0.56 * u, 1.45 + 0.713 * u),
            (0.019, 0, 1.704 + 0.235 * u),
            44 + 6.32 * u,
            5.723 - 0.607 * u,
            0.726,
            -4 + 4 * u + 1.6 * gasp,
        )
    else:
        u = ease(t, 16.25, 19.86)
        cam = Camera(
            (0.178 - 0.59 * u, -6.51 + 0.214 * u, 2.197 - 0.37 * u),
            (0.204 + 0.124 * wave + 0.32 * actor.pose.point("head")[0], 0, 1.931 + 0.124 * wave),
            48.6 + 0.74 * u,
            5.571 - 0.225 * u,
            0.691,
            1.67 * sin(u * pi) + 1.2 * attack,
        )
    return actor, cam, heal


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


@lru_cache(maxsize=2)
def strike_pose(tease):
    """Anchor a burst at impact, independent of the following recoil."""
    actor, _ = teaser(-1.282) if tease else choice(10.191)
    return actor.shield


def scene(t):
    actor = None
    effects = []
    light = outdoor()
    if t < 0:
        actor, cam = teaser(t)
        effects, light = fx.glance(actor, cam, light, t + 1.282, strike_pose(True))
    elif t < 2.25:
        # A reverse angle on the duel behind the running test grid.
        f = 138.5 + t * 24.65
        cast = duel(f).meshes()
        cam = Camera((2.61 - 1.42 * t, -4.75, 2.21), (0, 0, 1.389), 45, 5.19, 0.682, -2 * t)
        effects, light = fx.clash(f, cam, light)
    elif t < 136 / 24:
        actor, cam = opening(t)
    elif t < 9.5:
        f = t * FPS
        cast = duel(f).meshes()
        cam = arena_camera(f)
        effects, light = fx.clash(f, cam, light)
    elif t < 13.25:
        actor, cam = choice(t)
        effects, light = fx.glance(actor, cam, light, t - 10.191, strike_pose(False))
        if t >= 12.88:
            effects, light = fx.charge(cam, light, t)
    elif t < 478 / 24:
        actor, cam, heal = reward(t)
        effects, light = fx.spell(actor, cam, outdoor(heal), t)
    else:
        actor, cam = reaction(t)
    if actor is not None:
        cast = character(actor)
    world = merge(
        [cast, courtyard(SEED), foliage(SEED, t), decorations(t), fx.pollen(cam, t), *effects]
    )
    return world, cam, light


SOURCES = (
    "scene.py",
    "fx.py",
    "brin.py",
    "faces.py",
    "features.py",
    "hair.py",
    "cast.py",
    "garden.py",
    "grove.py",
    "actors.py",
    "props.py",
    "wardrobe.py",
    "duel.py",
)
