# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Sparring. A silent six-shot rehearsal for Brin and King Mallow."""

from dataclasses import replace
from functools import lru_cache

import numpy as np

from examples.sliding_boot.players import model
from examples.sliding_boot.silk import silk, tails
from examples.test663 import story as arena
from examples.test663.duel import BLOCK, COUNTER, A, B
from examples.test663.fx import burst, pollen
from examples.test663.garden import courtyard, flag, torch
from examples.test663.grove import foliage
from examples.test663.props import point
from fableframe import Camera, Exposure, Lamp, Shot, Timeline, merge
from fableframe.animation import SpringTrack, curve, ease
from fableframe.finish import film_finish, thread_safe

from .acting import FIRST, LAST, eyes
from .king import royal
from .performance import partners

FPS = 24
SIZE = (1080, 1920)
EDIT = Timeline(
    Shot("The challenge", 20 / FPS, 0),
    Shot("Read the swing", 13 / FPS, 20 / FPS),
    Shot("Block and counter", 43 / FPS, 33 / FPS),
    Shot("A close call", 26 / FPS, 76 / FPS),
    Shot("Did I miss", 32 / FPS, 102 / FPS),
    Shot("The answer", (LAST - FIRST - 134) / FPS, 134 / FPS),
)
CUTS, DURATION = EDIT.cuts, EDIT.duration
SOURCES = (
    "performance.py",
    "grip.py",
    "footwork.py",
    "acting.py",
    "king.py",
    "../sliding_boot/players.py",
    "../sliding_boot/silk.py",
    "../sliding_boot/boots.py",
    "../sliding_boot/motion.py",
    "../sliding_boot/cast.py",
    "../firefly/portrait.py",
    "../test663/duel.py",
    *("../test663/" + part for part in arena.SOURCES),
)

KICK = SpringTrack(
    (0, 0.0),
    ((BLOCK - FIRST) / FPS, 0.0),
    ((BLOCK + 0.9 - FIRST) / FPS, 0.066),
    ((BLOCK + 1.85 - FIRST) / FPS, 0.0),
    ((COUNTER - FIRST) / FPS, 0.0),
    ((COUNTER + 0.71 - FIRST) / FPS, -0.05),
    ((COUNTER + 1.39 - FIRST) / FPS, 0.0),
    frequency=5.1,
    damping=0.46,
)


def marks(pair):
    return point(A, pair.brin.eyes), point(B, eyes(pair.mallow))


def closeup(subject, offset, lens, lead, roll=0):
    distance = np.linalg.norm(offset)
    aim = subject + np.array((lead, 0, -0.057 * distance))
    return Camera(subject + offset, aim, lens, distance * 0.982, 1.966, roll)


def camera(f, pair):
    h, m = marks(pair)
    if f < 134:
        amount = ease(f, 111, 138)
        return closeup(m, (-3.186 + 0.618 * amount, -2.665, -0.936), 49.2, -0.149, 0.55)
    if f < 147:
        amount = ease(f, 131, 150)
        return closeup(h, (1.198 - 0.231 * amount, 0.246 + 0.067 * amount, 0.447), 54.76, 0.035, -1.23)
    if f < 190:
        x, y, z, cx, cz, lens, roll = curve(
            f,
            (147, (-0.88, -5.992, 1.941, -0.011, 1.654, 34.3, -1.58)),
            (154, (-0.30, -5.514, 1.608, -0.119, 1.345, 35.18, 1.55)),
            (160, (0.098, -5.354, 1.371, -0.174, 1.126, 34.83, 1.86)),
            (171, (0.692, -5.651, 1.754, -0.031, 1.39, 35.6, 0.939)),
            (180, (1.07, -5.513, 1.501, 0.059, 1.389, 36.73, -1.47)),
            (190, (1.618, -5.794, 1.839, 0.051, 1.622, 35.32, -2.13)),
        )
        jolt = KICK.at((f - FIRST) / FPS)
        return Camera(
            (x, y, z), (cx + jolt * 0.56, -0.157, cz + jolt), lens, -y - 0.08, 1.44, roll + jolt * 13.4
        )
    if f < 216:
        x, y, z, cx, cy, cz, lens, roll = curve(
            f,
            (190, (1.817, -3.124, 1.27, -0.739, -0.323, 1.354, 51.9, -3.74)),
            (200, (0.818, -3.043, 0.915, -0.667, -0.412, 1.243, 46.1, -0.67)),
            (206, (0.081, -2.842, 0.613, -0.672, -0.518, 1.137, 39.6, 2.351)),
            (215, (-0.74, -3.03, 0.588, -0.624, -0.439, 1.103, 43.72, 1.224)),
        )
        return Camera((x, y, z), (cx, cy, cz), lens, np.linalg.norm(h - (x, y, z)), 1.68, roll)
    if f < 248:
        amount = ease(f, 214, 254)
        return closeup(
            m,
            (-2.506 + 0.387 * amount, -3.067 + 0.414 * amount, -0.539 + 0.155 * amount),
            49.12,
            -0.117,
            1.16 - 1.6 * amount,
        )
    amount = ease(f, 245, 273)
    return closeup(h, (1.086 + 0.168 * amount, -0.585, 0.31), 54.1, 0.024, -0.42)


def light(pair, *, portrait):
    h, m = marks(pair)
    return replace(
        arena.outdoor(),
        key=(-0.467, -0.959, 0.38),
        key_color=(1.34, 1.096, 0.995),
        key_radius=0.19,
        sun=(-0.313, 0.854, 0.625) if portrait else (0.22, 0.854, 0.737),
        sun_color=(3.425, 1.976, 1.127) if portrait else (4.113, 2.214, 0.986),
        ambient=0.637,
        fog=0.0146,
        bloom=0.189 if portrait else 0.366,
        exposure=0.68 if portrait else 0.747,
        subsurface=0.0033,
        lamps=(
            Lamp(
                h + np.array((0.83, -0.178, 0.404)),
                (0.653, 0.509, 0.414) if portrait else (0.426, 0.349, 0.311),
                0.212,
                target=h,
                beam=51,
                reach=1.93,
            ),
            Lamp(
                h + np.array((-0.183, -0.907, 0.283)),
                (0.177, 0.296, 0.491),
                0.273,
                target=h,
                beam=58,
                reach=1.63,
            ),
            Lamp(
                h + np.array((-0.407, 0.391, 0.472)),
                (0.979, 0.547, 0.304) if portrait else (0.217, 0.122, 0.068),
                0.144,
                target=h + np.array((0, 0, 0.136)),
                beam=36,
                reach=1.05,
            ),
            Lamp(
                m + np.array((-1.819, -0.645, 0.682)),
                (1.706, 1.456, 1.289),
                0.511,
                target=m,
                beam=52,
                reach=3.19,
            ),
            Lamp(
                m + np.array((0.36, -1.645, 0.404)),
                (0.559, 0.893, 1.424),
                0.452,
                target=m,
                beam=61,
                reach=2.86,
            ),
        ),
    )


@lru_cache(maxsize=2)
def contact(moment):
    return partners(moment).hammer


def festival(t):
    # Keep the middle of the arcade clear behind the duck and recovery.
    parts = []
    for side, color in ((-1, "323b92"), (1, "9b183d")):
        for i, depth in enumerate((-0.002, 3.813, 6.271)):
            x = side * (3.262 + i * 0.94)
            parts.append(flag((x, depth, 5.8), 4.97, color, t, x))
        parts.append(flag((side * 2.388, 4.481, 4.11), 3.38, "a1203c", t, side * 3.7))
        for i in range(3):
            if side < 0:
                parts.append(torch(-5.257 - 0.308 * i, -0.852 + 1.226 * i, 1.344 + 0.307 * i, t))
            else:
                parts.append(torch(2.147 + 0.769 * i, 2.833 + i * 1.437, 1.095 + i * 0.482, t))
    return merge(parts)


def frame(f, *, story=True):
    take = partners(f)
    cam = camera(f, take)
    lights = light(take, portrait=134 <= f < 147 or f >= 248)
    return stage(f, take, cam, lights, story=story)


def sword_take(t, second):
    return partners(FIRST + FPS * t).brin


def scarf(knight, f):
    tracks = tails(sword_take, False, DURATION, duel=True)
    return silk(knight, (f - FIRST) / FPS, tracks)


def stage(f, take, cam, lights, *, story=True):
    """Film the exchange from a chosen angle, including camera-facing effects."""
    t = f / FPS
    parts = [model(take.brin, t, tails=scarf(take.brin, f)).moved(A), royal(take.mallow).moved(B)]
    if story:
        parts.extend([courtyard(663), foliage(663, t), festival(t), pollen(cam, t)])
    for moment, scale in ((BLOCK, 0.704), (COUNTER, 0.578)):
        age = (f - moment) / FPS
        if 0 <= age < 0.543:
            bits, lights = burst(
                cam, contact(moment), lights, age, parry=moment == COUNTER, scale=scale, seed=moment
            )
            parts.extend(bits)
    return merge(parts), cam, lights


def scene(t):
    return frame(FIRST + FPS * t)


def exposure(t):
    f = FIRST + FPS * t
    if 147 <= f < 190 or 200 <= f < 214:
        return Exposure(16, 87, 12)
    return Exposure(10, 114, 12)


@thread_safe
def composite(frame, t):
    return film_finish(frame)
