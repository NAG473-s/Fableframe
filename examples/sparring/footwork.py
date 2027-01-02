# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Foot marks in the actors' own training lanes, in story frames."""

from functools import lru_cache

from examples.sliding_boot.boots import base
from examples.test663.wardrobe import boot
from fableframe import Sole, Walk
from fableframe.animation import curve, ease
from fableframe.biped import SIDES


@lru_cache
def tread(king):
    return Sole(boot(True)[0] if king else base(False))


@lru_cache
def legs(skeleton):
    return Walk(skeleton)


def mark(f, initial, *steps):
    """Travel and turn only when the boot is clear of the stone."""
    x, y, yaw = initial
    for start, peak, end, height, next_mark in steps:
        if f <= start:
            break
        if f < end:
            a = ease(f, start, end)
            position = tuple(
                src + a * (dst - src) for src, dst in zip((x, y, yaw), next_mark, strict=True)
            )
            clearance = height * (ease(f, start, peak) - ease(f, peak, end))
            return *position, clearance
        x, y, yaw = next_mark
    return x, y, yaw, 0


def brin(f):
    # The rear foot gives way on the block. The lead heel catches the
    # lunge before the rear toe leaves the stone.
    right = mark(
        f,
        (-0.056, 0.123, -21),
        (154, 158, 163, 0.037, (-0.142, 0.305, -55)),
        (177.75, 180.8, 184, 0.062, (-0.075, 0.064, -15)),
        (196.6, 201, 205, 0.072, (-0.227, 0.249, -34)),
    )
    left = mark(
        f,
        (0.057, -0.102, 10),
        (165, 171, 177.4, 0.091, (0.082, -0.315, 4)),
        (209, 215, 220, 0.065, (0.098, -0.04, 19)),
    )
    rear = curve(
        f,
        (150, 0),
        (154, -6),
        (158, 4),
        (163, 9),
        (165, 0),
        (171, 0),
        (177.75, 20),
        (180, 6),
        (184, -6),
        (186, 0),
        (194, 0),
        (197, -5),
        (201, 8),
        (204, 5),
        (206, 0),
    )
    lead = curve(
        f,
        (162, 0),
        (165, 6),
        (170, 14),
        (175, -9),
        (177.4, -7),
        (180, 0),
        (207, 0),
        (209, -5),
        (215, 4),
        (220, 9),
        (223, 0),
    )
    return (right, rear), (left, lead)


def mallow(f):
    # The second step checks the weight of the deflected hammer.
    right = mark(
        f,
        (-0.099, 0.129, -22),
        (144, 148, 153, 0.08, (-0.128, -0.27, -24)),
        (187.3, 191, 195.5, 0.055, (-0.053, 0.091, -29)),
        (198, 202, 205, 0.096, (-0.182, -0.341, -34)),
    )
    left = mark(f, (0.097, -0.061, 18), (176, 182, 186.9, 0.063, (0.126, 0.154, 27)))
    drive = curve(
        f,
        (140, 0),
        (144, 6.6),
        (147, 6),
        (151, -5),
        (153, -3),
        (155, 0),
        (185, 0),
        (187.3, -4),
        (191, 4),
        (195.5, 5),
        (197, 0),
        (198, 4),
        (202, 3),
        (205, -4),
        (207, 0),
    )
    brace = curve(f, (173, 0), (176, -3), (182, 3), (186.9, 5), (189, 0))
    return (right, drive), (left, brace)


def targets(f, actor):
    marks = mallow(f) if actor.king else brin(f)
    feet = {}
    for (side, sign), ((x, y, yaw, lift), tilt) in zip(SIDES, marks, strict=True):
        location = (x + side * actor.body.hip_width / 2, y, 0)
        feet[sign] = tread(actor.king).at(location, pitch=tilt, yaw=yaw, lift=lift)
    return feet


def plant(f, actor):
    pose = actor.pose
    legs(pose.skeleton).place(pose, targets(f, actor))
