# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Camera negative. First frame, name, cast, gate, azimuth and elevation.

Angles and gate interpolate through each take. The focus targets move with
the actual eyes, glove, coin and hoof. All cuts fall on whole 24 Hz frames.
"""

from bisect import bisect_right
from dataclasses import dataclass
from math import sin

import numpy as np

from fableframe import Lamp, orbit, pull_focus
from fableframe.animation import ease
from fableframe.geometry import rgb

from . import ford, guinea, nora, rider, weather
from .beats import DAWN, DURATION, FPS, KNEEL


@dataclass(frozen=True)
class View:
    start: int
    name: str
    mark: str
    gate: tuple
    angle: tuple
    height: tuple
    lens: float
    stop: float = 3.12
    screen: tuple = (0.5, 0.432)
    roll: tuple = (0, 0)


# Marks are named for the photographic subject, not a particular camera.
REEL = (
    View(0, "Death", "his", (0.69, 0.521), (23, 19), (4, 1), 61, 3.8, (0.5, 0.391), (-5, 0)),
    View(10, "The ward", "coin", (0.226, 0.176), (172, 186), (6, 2), 67, 8.2, (0.5, 0.38), (3, 0)),
    View(22, "Twice", "hand", (0.986, 0.891), (167, 172), (1, 3), 52, 5.3, (0.5, 0.361)),
    View(
        36,
        "West of the Shannon",
        "riding",
        (7.33, 5.35),
        (-0.74, -2.61),
        (-6.14, -4.76),
        37,
        3.2,
        (0.494, 0.541),
    ),
    View(97, "The Dullahan", "riding", (4.93, 4.36), (11, 34), (3.1, 7.7), 39, 2.7, (0.498, 0.454)),
    View(141, "Hoofbeats", "track", (2.22, 1.73), (24, 49), (1, -1.7), 34, 2.9, (0.5, 0.482), (-6, -2)),
    View(
        186,
        "No face above the collar",
        "collar",
        (2.366, 1.75),
        (52, 36),
        (9.3, 10.7),
        52,
        4.38,
        (0.511, 0.432),
    ),
    View(242, "The last footfall", "foot", (1.61, 0.91), (42, 23), (12, 6.2), 35, 3.82, (0.502, 0.442)),
    View(
        311, "The rider calls", "collar", (1.926, 1.67), (34, 29), (7, 4.12), 60, 4.26, (0.509, 0.421)
    ),
    View(355, "Your full name", "his", (0.864, 0.73), (29, 18), (3, 1), 61, 3.31, (0.51, 0.403)),
    View(388, "The rule", "his", (0.476, 0.337), (13, 6), (0.2, 2), 68, 3.43, (0.5, 0.394)),
    View(
        419,
        "First encounter",
        "hers",
        (1.197, 0.842),
        (202, 182),
        (-2.2, 5.75),
        57,
        3.71,
        (0.484, 0.407),
    ),
    View(
        455, "A coin from home", "hand", (0.987, 0.766), (139, 147), (8, 11), 58, 4.931, (0.517, 0.41)
    ),
    View(483, "The triskelion", "coin", (0.279, 0.211), (182, 169), (11, 1.4), 70, 7.67, (0.47, 0.424)),
    View(515, "First call", "his", (0.864, 0.624), (14, 9), (0.6, -2.16), 61, 4.182, (0.467, 0.407)),
    View(
        543,
        "First refusal",
        "hand",
        (1.049, 0.866),
        (186, 198),
        (6, 3),
        52,
        6.7,
        (0.528, 0.409),
        (0, -4),
    ),
    View(
        560, "He flinches", "recoil", (1.185, 1.43), (16, 21), (1, 4), 53, 3.77, (0.513, 0.431), (5, 0)
    ),
    View(604, "Mother was right", "hand", (1.093, 0.912), (214, 192), (7, 3), 57, 4.43, (0.517, 0.389)),
    View(
        654,
        "The price of fear",
        "hers",
        (0.764, 0.875),
        (205, 172),
        (1.2, -4),
        65,
        3.12,
        (0.489, 0.391),
    ),
    View(
        713,
        "Second crossing",
        "crossing",
        (13.71, 8.84),
        (-8, -4.41),
        (31, 25),
        37,
        5.34,
        (0.482, 0.442),
    ),
    View(776, "Cornered", "pair", (5.642, 4.21), (2, -3.47), (13.17, 6.56), 44, 4.11, (0.497, 0.465)),
    View(
        831,
        "A syllable further",
        "his",
        (0.929, 0.636),
        (27, 21),
        (0.37, 2.91),
        61,
        3.41,
        (0.495, 0.418),
    ),
    View(
        860,
        "Second refusal",
        "coin",
        (0.377, 0.278),
        (199, 207),
        (4, 9),
        60,
        6.93,
        (0.487, 0.414),
        (-7, 1),
    ),
    View(877, "Looking for this", "hand", (0.877, 0.734), (182, 195), (3, 5.2), 51, 4.98, (0.5, 0.406)),
    View(
        922, "Twice is enough", "recoil", (1.72, 1.27), (24, 17), (5.4, 1.19), 52, 3.43, (0.536, 0.409)
    ),
    View(957, "A false victory", "hers", (0.991, 0.694), (212, 192), (4, -2), 59, 3.76, (0.516, 0.41)),
    View(993, "The slip", "coin", (0.335, 0.286), (175, 183), (12, 4), 65, 7.73, (0.503, 0.481)),
    View(
        1029, "Free fall", "fall", (0.307, 0.496), (90, 114), (9, 2), 47, 9.52, (0.51, 0.454), (-4, 7)
    ),
    View(1052, "Under the water", "ripples", (1.42, 1.838), (76, 94), (46, 36), 37, 5.2, (0.5, 0.49)),
    View(
        1074, "I should have run", "hers", (0.814, 1.16), (194, 173), (13, 2.3), 60, 3.3, (0.443, 0.386)
    ),
    View(1121, "His eyes", "his", (0.953, 0.814), (26, 16), (2.5, 4.8), 68, 3.35, (0.531, 0.392)),
    View(1176, "She stays", "hers", (0.854, 0.72), (189, 175), (1.72, -2.1), 64, 3.22, (0.483, 0.418)),
    View(
        1214, "The question", "hers", (0.645, 0.592), (214, 203), (3.61, 1.86), 75, 3.31, (0.491, 0.407)
    ),
    View(
        1265,
        "A hundred years of silence",
        "his",
        (0.734, 0.63),
        (34, 27),
        (2.4, -3.21),
        61,
        3.66,
        (0.477, 0.418),
    ),
    View(
        1312,
        "Third crossing",
        "storm",
        (9.31, 7.44),
        (-36, -21),
        (19.11, 9.77),
        40,
        4.83,
        (0.493, 0.442),
        (-2.91, -0.76),
    ),
    View(
        1361,
        "The current",
        "timbers",
        (3.22, 2.571),
        (79, 56),
        (1.5, -1),
        33,
        4.71,
        (0.502, 0.411),
        (1, 6),
    ),
    View(
        1392,
        "The river takes it",
        "collapse",
        (5.801, 4.29),
        (39, 57),
        (21.64, 17),
        37,
        4.69,
        (0.524, 0.46),
        (5, -4),
    ),
    View(
        1424, "No gold", "empty", (1.741, 1.621), (214, 192), (24, 39), 43, 4.33, (0.521, 0.47), (-6, 2)
    ),
    View(
        1440,
        "Under",
        "splash",
        (2.299, 1.76),
        (194, 229),
        (33, 29),
        34,
        3.87,
        (0.473, 0.492),
        (-2, 3.4),
    ),
    View(
        1478, "Help", "flood", (1.263, 0.981), (192, 176), (26, 18), 43, 4.48, (0.531, 0.394), (-4, 3)
    ),
    View(
        1529,
        "Please",
        "flood",
        (0.974, 0.814),
        (149, 163),
        (29, 25.74),
        52,
        3.46,
        (0.5, 0.443),
        (3, -1.8),
    ),
    View(1560, "His choice", "reach", (1.149, 0.93), (3, 7), (3.18, -1), 51, 4.08, (0.473, 0.416)),
    View(1581, "Take my hand", "grasp", (1.325, 0.612), (58, 48), (17, 19), 45, 4.56, (0.476, 0.44)),
    View(
        1598, "The clasp", "grip", (0.499, 0.671), (58, 52), (21, 18), 47, 5.76, (0.5, 0.499), (-4, 1)
    ),
    View(
        1614,
        "Out of the river",
        "rescue",
        (2.417, 2.462),
        (47, 43),
        (26, 16.3),
        45,
        4.41,
        (0.462, 0.469),
    ),
    View(
        1631,
        "On the north bank",
        "hers",
        (1.21, 0.911),
        (221, 199),
        (6.67, 3.37),
        58,
        3.53,
        (0.494, 0.377),
    ),
    View(1688, "Why save me", "hers", (0.721, 0.619), (177, 184), (3, 0.16), 67, 3.44, (0.484, 0.401)),
    View(
        1736,
        "You asked my name",
        "his",
        (0.816, 0.706),
        (15, 5),
        (2.73, -1.1),
        63,
        3.04,
        (0.484, 0.392),
    ),
    View(1784, "A century", "two", (3.72, 3.42), (70, 64), (3.91, 2.87), 45, 3.76, (0.539, 0.429)),
    View(1841, "Listening", "hers", (0.664, 0.593), (202, 198), (2, -1), 69, 3.29, (0.47, 0.413)),
    View(1877, "Éamon", "his", (0.823, 0.743), (-2, 8), (-1.3, 1.2), 64, 3.53, (0.497, 0.415)),
    View(1930, "Once", "his", (0.662, 0.571), (26, 17), (3.71, 2.41), 69, 3.08, (0.512, 0.403)),
    View(
        2015,
        "She says it back",
        "hers",
        (0.734, 0.627),
        (185, 195),
        (1.83, -1.67),
        68,
        3.65,
        (0.478, 0.41),
    ),
    View(2068, "Dawn", "departure", (4.323, 8.197), (-15, -4), (6.41, 12.41), 42, 3.18, (0.481, 0.523)),
)
STARTS = tuple(v.start / FPS for v in REEL)
CUTS = STARTS[1:]


def shot_at(t):
    i = max(0, bisect_right(STARTS, t) - 1)
    end = STARTS[i + 1] if i + 1 < len(REEL) else DURATION
    return REEL[i], np.clip((t - STARTS[i]) / (end - STARTS[i]), 0, 1)


def mix(a, b, x):
    return (1 - x) * a + x * b


def camera(t, v, f, k, a):
    # A little forward momentum even at either end of a camera move.
    u = 0.61 * float(f) + 0.39 * ease(f, 0, 1)

    def sample(pair):
        return mix(*pair, u)

    target = k.eyes
    gate, az, el = sample(v.gate), sample(v.angle), sample(v.height)
    roll = sample(v.roll) + 0.084 * sin(t * 3.13)
    mark = v.mark
    focus = None
    if mark in ("riding", "track", "foot"):
        if mark == "riding":
            target = k.root[:3, 3] + np.array([0.063, -0.541, -0.235])
            target[2] = 1.297 + 0.41 * (target[2] - 1.297)
        elif mark == "track":
            target = k.horse.root[:3, 3] + np.array([0, -0.489, 0.618])
        else:
            hoof = k.horse.foot(1)
            target = mix(
                k.horse.root[:3, 3] + np.array([0.158, -0.43, 0.329]),
                hoof + np.array([0.017, 0.017, 0.217]),
                0.34 + 0.65 * u,
            )
            focus = (hoof + np.array([0, -0.076, 0.143]), None, 0)
    elif mark == "collar":
        target = mix(k.eyes, k.collar, 0.488) - np.array([0.023, 0, 0.066])
        focus = (k.eyes, k.collar, 0.164 * (1 - u))
    elif mark == "recoil":
        target = k.eyes - np.array([0.016, 0, 0.048])
        focus = (k.eyes, None, 0)
    elif mark == "reach":
        target = k.eyes - np.array([0.071, 0, 0.018])
        focus = (k.eyes, None, 0)
    elif mark in ("hers", "flood", "hand", "coin", "empty"):
        target = a.eyes
        if mark == "hand":
            target = mix(a.eyes, a.coin, 0.468)
            focus = (a.eyes, a.coin, 0.15 if t > 24 else 0.512)
            if 36 < t < 41:
                focus = (a.eyes, a.coin, 0.23 + 0.61 * ease(t, 37.83, 38.438))
        elif mark == "coin":
            target = a.coin
        elif mark == "empty":
            target = mix(a.right, a.eyes, 0.61)
            focus = (a.eyes, a.right, 0.51)
        elif mark == "flood":
            target = a.eyes + 0.01 * np.array([sin(t * 4.3), 0, sin(t * 4.17)])
            roll += 1.13 * sin(6.11 * t)
    elif mark == "fall":
        target = a.coin
    elif mark == "ripples":
        target = np.array((*ford.COIN_FALL, ford.LOW + 0.476 * (1 - ease(t, 43.812, 44.128))))
    elif mark == "crossing":
        target = mix(k.root[:3, 3], a.root[:3, 3], 0.65)
        target[2] = 1.056
        focus = (a.eyes, k.eyes, 0.331)
    elif mark == "pair":
        target = mix(a.eyes, k.eyes, 0.5)
        target[2] = 1.154
    elif mark == "storm":
        target = np.array([0.14, -0.477, 0.614])
        focus = (a.eyes, None, 0)
    elif mark == "timbers":
        target = np.array([0.412, -0.648, -0.068])
    elif mark == "collapse":
        target = np.array([0.095, -0.37, 0.412 - 0.39 * u])
    elif mark == "splash":
        target = np.array([0.347, -0.34, -0.161])
    elif mark == "grasp":
        target = mix(k.rein, a.right, 0.38)
        target[2] += 0.041
    elif mark == "grip":
        target = k.rein
    elif mark == "rescue":
        target = mix(k.eyes, a.eyes, 0.52)
        target[2] += 0.006
    elif mark == "two":
        target = mix(a.eyes, k.eyes, 0.513)
        target[2] = 1.269
        focus = (a.eyes, k.eyes, ease(t, 74.59, 75.61))
    elif mark == "departure":
        target = mix(k.root[:3, 3], a.root[:3, 3], 0.38)
        target[2] = 1.282
    drift = gate * (0.003 + weather.storm(t) * 0.005)
    target = target + drift * np.array([sin(t * 3.57), 0, sin(t * 4.192 + 1.91)])
    c = orbit(target, gate, az, el, lens=v.lens, fstop=v.stop, roll=roll, screen=v.screen)
    if focus is not None:
        c = pull_focus(c, *focus)
    return c


def staging(t):
    v, f = shot_at(t)
    k = rider.acting(t)
    mark = v.mark
    pair = mark in ("crossing", "pair", "grasp", "grip", "rescue", "two", "departure")
    need_nora = pair or mark in (
        "hers",
        "coin",
        "hand",
        "empty",
        "fall",
        "splash",
        "collapse",
        "storm",
        "timbers",
        "flood",
    )
    a = nora.acting(t, k.eyes) if need_nora else None
    return v, k, a, camera(t, v, f, k, a)


def scene(t):
    v, k, a, cam = staging(t)
    mark = v.mark
    pieces, lights = [], []
    if a is not None:
        if mark == "fall":
            prop, glow = nora.token_at(a, cam)
            pieces.append(prop)
            lights.extend(glow)
        else:
            body, practicals = nora.traveller_mesh(a, cam)
            lights.extend(practicals)
            pieces.append(body)
    if mark in (
        "riding",
        "his",
        "collar",
        "track",
        "foot",
        "recoil",
        "pair",
        "crossing",
        "reach",
        "grasp",
        "grip",
        "rescue",
        "two",
        "departure",
    ):
        with_horse = t < KNEEL or t >= DAWN
        show_head = mark not in ("track", "foot")
        shape, ls = rider.king(k, cam, with_horse=with_horse, with_head=show_head)
        pieces.append(shape)
        lights.extend(ls)
        power = guinea.pulse(t)
        if power > 0.032 and a is None:
            lights.append(
                Lamp(
                    k.eyes + np.array([0.27, -0.67, -0.29]),
                    rgb("ff9324") * power * 3.33,
                    0.16,
                    reach=2.2,
                )
            )
    if mark == "ripples":
        coin = guinea.release(nora.takeoff(), t)
        pieces.append(guinea.die().moved(coin))
        sparks, ls = guinea.magic(coin[:3, 3], t, cam)
        pieces.append(sparks)
        lights.extend(ls)
    if mark in ("track", "foot"):
        hoof = k.horse.foot(1)
        lights.extend(
            [
                Lamp(
                    hoof + np.array((0.46, -0.673, 0.471)),
                    (0.343, 0.234, 0.148),
                    0.26,
                    reach=1.77,
                    target=hoof,
                    beam=69,
                ),
                Lamp(
                    hoof + np.array((-0.395, 0.371, 0.36)),
                    (0.166, 0.411, 0.68),
                    0.113,
                    reach=1.59,
                    target=hoof,
                    beam=81,
                ),
            ]
        )
    if mark in ("flood", "grip", "grasp", "rescue"):
        lights.append(
            Lamp(cam.target + np.array([0.51, -0.24, 0.39]), (0.37, 0.249, 0.163), 0.163, reach=1.91)
        )
    return weather.stage(t, cam, pieces, lights)
