# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""A blunt practice foil with an angled grip and a swept brass knuckle bow."""

from functools import lru_cache

import numpy as np

from examples.sparring.grip import grip
from examples.test663.props import BRONZE, GILT, GOLD, STEEL, barrel, brooch, leather_grip, shield
from fableframe import Material as M
from fableframe.animation import ease
from fableframe.geometry import ball, hoop, merge, transform, tube

from .boots import RIMS, TEAMS
from .players import model
from .silk import silk, tails

# The blade points out of the guard along -Y. The handle through the
# curled fingers remains on the tool's Z axis, just as on a straight sword.
MOUNT = transform((0, -0.116, 0.02), rot=(82, 0, 0))
TIP = MOUNT[:3, 3] + MOUNT[:3, 2] * 0.656
EDGE = MOUNT[:3, 3] + MOUNT[:3, :3] @ (0.0, -0.01, 0.295)


@lru_cache
def foil(second):
    blade = [
        barrel(
            [
                (-0.027, 0.006),
                (-0.009, 0.067),
                (0.016, 0.112),
                (0.039, 0.088),
                (0.062, 0.052),
                (0.065, 0.018),
            ],
            GOLD,
            sides=48,
        ),
        barrel([(0.028, 0.102), (0.049, 0.078), (0.062, 0.059)], TEAMS[second], sides=48),
        hoop((0, 0, 0.016), 0.11, 0.006, GILT, M.METAL, n=48),
        hoop((0, 0, 0.061), 0.057, 0.004, GILT, M.METAL, n=48),
        barrel([(0.051, 0.031), (0.078, 0.029), (0.092, 0.02)], BRONZE),
        barrel(
            [(0.086, 0.022), (0.16, 0.032), (0.565, 0.018), (0.637, 0.006)], "daf7fd", sides=8
        ).place(scale=(1, 0.513, 1)),
        ball((0, 0, 0.641), 0.015, STEEL, M.METAL, n=16),
    ]
    for side in (-1, 1):
        rail = [
            (0, side * 0.014, 0.123),
            (0, side * 0.016, 0.16),
            (0, side * 0.009, 0.564),
            (0, side * 0.004, 0.626),
        ]
        blade.append(tube(rail, [0.002, 0.004, 0.002, 0.001], RIMS[second], M.GLOW, n=6))
    bow = [
        (0, 0, -0.064),
        (0, 0.002, -0.096),
        (0, -0.058, -0.108),
        (0, -0.126, -0.075),
        (0, -0.139, -0.026),
        (0, -0.124, 0.067),
        (0, -0.064, 0.107),
        (0, -0.016, 0.097),
        (0, 0, 0.066),
    ]
    return merge(
        [
            leather_grip(-0.083, 0.082, 0.0215, 7),
            tube(
                bow,
                [0.022, 0.019, 0.012, 0.01, 0.015, 0.014, 0.011, 0.019, 0.023],
                GOLD,
                M.METAL,
                n=12,
                steps=48,
            ),
            hoop((0, 0, -0.068), 0.024, 0.004, GILT, M.METAL),
            hoop((0, 0, 0.069), 0.024, 0.004, GILT, M.METAL),
            brooch((-0.013, -0.021, 0.094), 0.022, RIMS[second]).place(rot=(0, 0, -52)),
            merge(blade).moved(MOUNT),
        ]
    )


@lru_cache(maxsize=1)
def buckler():
    return shield(clearance=0.073).place(scale=0.741)


def fencer(knight, t, action=None, duration=None):
    """Supply the continuous take and its length for a simulated scarf."""
    if (action is None) != (duration is None):
        raise ValueError("Provide both a performance and its duration")
    cloth = None
    if action is not None:
        tracks = tails(action, bool(knight.second), duration)
        cloth = silk(knight, t, tracks)
    return model(knight, t, blade=foil(knight.second), guard=buckler(), tails=cloth)


def equip(knight, t, *, drill=False):
    """Aim from the elbow. Both grips must remain inside the cupped palms."""
    a = knight.actor
    # The source performance was blocked with the hilt measured from
    # a shoulder mark 1.11 m above the training floor.
    shoulder = np.array((0.0, 0.0, a.body.shoulder - 1.11))
    extension = ease(t, 0.668, 1.235) - ease(t, 2.273, 2.85) if drill else 0
    if drill:
        delta = (-0.043 - 0.016 * extension, -0.061 - 0.031 * extension, -0.051 - 0.056 * extension)
        guard = (0.099, -0.168 - 0.032 * extension, -0.089 - 0.051 * extension)
        tilt, away = -13 * extension, 22 + 18 * extension
    else:
        delta = (0.072, -0.161, -0.118) if knight.second else (-0.037, -0.121, -0.061)
        guard = (0.041, -0.106, -0.097) if knight.second else (0.004, -0.085, -0.091)
        tilt, away = 10, 28
    center = np.add(a.action.right[:3], delta) + shoulder
    left = np.add(a.action.left[:3], guard) + shoulder
    axes = transform(rot=(tilt, -9, 0))[:3, :3]
    a.weapon = grip(
        a,
        "R",
        center,
        axes,
        (-0.88, 0.097, 0.68) if not drill and knight.second else (-0.69, 0.097, 0.44),
    )
    # Fix the foil's azimuth to the actual knuckles, so it cannot spin
    # inside the hand as the point comes level with the target.
    hand = a.pose.matrix("wrist.R")[:3, :3]
    a.weapon[:3, :3] = np.column_stack([-hand[:, 1], hand[:, 2], -hand[:, 0]])
    axes = transform(rot=(-12, -4, away))[:3, :3]
    a.shield = grip(a, "L", left, axes, (0.611, 0.24, 0.408))
    for sign in "RL":
        twist = a.pose.axial_twist("wrist." + sign)
        a.pose.turn_many(
            {"foreTwist." + sign: (0, 0, 0.615 * twist), "upperTwist." + sign: (0, 0, 0.16 * twist)}
        )
    return knight
