# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Original characters Brin and King Mallow, assembled from joint-local meshes."""

from functools import lru_cache
from math import cos, pi, sin

import numpy as np

from fableframe.geometry import Material as M
from fableframe.geometry import (
    ball,
    hoop,
    merge,
    rgb,
    rings,
    surface,
    transform,
    tube,
    xyz,
)

from .actors import KING, Action, animate
from .brin import expression
from .faces import face
from .props import GOLD, brooch, button, maul, shield, sword
from .wardrobe import gradient, outfit

STEEL = "617bb5"
BLUE = "183475"
PURPLE = "8641be"


@lru_cache
def helmet():
    profile = [
        (0.40, 1.10, 1.045),
        (0.47, 1.125, 1.06),
        (0.62, 1.04, 0.98),
        (0.82, 0.88, 0.86),
        (1.01, 0.60, 0.59),
        (1.105, 0.27, 0.25),
        (1.13, 0.01, 0.01),
    ]
    parts = [
        rings(profile, STEEL, M.METAL, 80),
        hoop((0, 0, 0.409), (1.095, 1.04), 0.064, GOLD, M.METAL, n=88),
        hoop((0, 0, 0.527), (1.099, 1.041), 0.018, "d6ebff", M.METAL, n=88),
        brooch((0, -1.05, 0.5), 0.157, "28e3f6"),
        ball((0, 0, 1.13), (0.214, 0.216, 0.147), GOLD, M.METAL),
        rings([(1.1, 0.13, 0.13), (1.27, 0.155, 0.155), (1.33, 0.115, 0.115)], BLUE, M.METAL),
        hoop((0, 0, 1.28), 0.152, 0.032, GOLD, M.METAL),
    ]
    # Reinforced center ridge and rivets.
    p = [(0, -y - 0.01, z) for z, _, y in profile]
    parts.append(tube(p, 0.056, GOLD, M.METAL, steps=25))
    for k in (-1, 1):
        for a in [0.35, 0.68, 1.01, 1.34]:
            parts.append(button((1.10 * k * sin(a), -1.05 * cos(a), 0.41), 0.042))
        parts.extend(
            [
                ball((k * 0.947, 0, -0.024), (0.23, 0.506, 0.589), STEEL, M.METAL, rot=(0, k * -12, 0)),
                ball((k * 0.985, -0.32, -0.016), (0.168, 0.263, 0.334), GOLD, M.METAL),
                ball((k * 1.011, -0.367, -0.013), (0.144, 0.241, 0.272), BLUE, M.METAL),
                button((k * 1.063, -0.584, 0), 0.078),
                tube(
                    [
                        (k * 0.895, -0.57, 0.428),
                        (k * 0.86, -0.58, 0.22),
                        (k * 0.851, -0.56, -0.21),
                        (k * 0.73, -0.60, -0.615),
                    ],
                    [0.093, 0.116, 0.135, 0.043],
                    GOLD,
                    M.METAL,
                    steps=28,
                ),
            ]
        )
        for j in range(3):
            x = k * (0.61 + j * 0.085)
            parts.append(
                tube(
                    [
                        (x * 0.8, -0.693, 0.377),
                        (x, -0.678, 0.239),
                        (x * 1.06, -0.678, 0.12 - j * 0.065),
                    ],
                    [0.09, 0.098, 0.002],
                    "782c23",
                    M.HAIR,
                    steps=12,
                )
            )
    return merge(parts)


@lru_cache
def plume():
    parts = []
    for i in range(12):
        a = i / 12
        y = 0.095 * cos(a * 2 * pi)
        offset = 0.099 * sin(a * 2 * pi)
        path = [
            (0, 0, 0),
            (-0.172 + offset, 0.01 + y, 0.264),
            (-0.529, 0.103 + y, 0.366 + offset),
            (-0.81, 0.18 + y, 0.26 + offset),
            (-1.01, 0.31 + y, 0.023 + offset),
            (-1.29 + 0.34 * a, 0.43 + y, -0.04 - 0.51 * a),
        ]
        parts.append(
            tube(
                path,
                [0.044, 0.103, 0.15, 0.142, 0.094, 0.001],
                ("eb1933", "fc363a", "b20e38", "d5092c")[i % 4],
                M.HAIR,
                steps=23,
            )
        )
    return merge(parts)


@lru_cache
def regalia():
    parts = []
    ears = {}
    for side in (-1, 1):
        # Curving ridged horns, with a warm gradient towards the tip.
        horn = np.array(
            [
                (0.713, 0.036, 0.47),
                (1.074, 0.12, 0.661),
                (1.215, 0.13, 0.932),
                (1.188, 0.07, 1.219),
                (1.011, 0.03, 1.485),
            ]
        ) * [side, 1, 1]
        radius = [0.269, 0.235, 0.161, 0.081, 0.002]
        shade = np.linspace(0, 1, 49)[:, None, None]
        colors = rgb("b45431") * (1 - shade) + rgb("ffe6a5") * shade
        colors *= 0.82 + 0.18 * np.cos(shade * 95)
        parts.append(tube(horn, radius, colors, steps=49, n=32))
        for j in range(2):
            k = 0.925 + 0.071 * j
            parts.append(
                hoop(
                    (side * k, 0.09, 0.566 + j * 0.047),
                    0.257 - j * 0.011,
                    0.043 - j * 0.012,
                    GOLD,
                    M.METAL,
                    rot=(0, side * 54, 0),
                )
            )
        n = len(parts)
        ear = np.array(
            [(0.801, 0.04, 0.043), (1.092, 0.014, 0.096), (1.331, 0.009, 0.222), (1.495, 0.07, 0.309)]
        ) * [side, 1, 1]
        parts.append(
            tube(ear, [0.143, 0.215, 0.105, 0.004], PURPLE, M.SKIN, steps=18, up=(0, 1, 0), flat=0.59)
        )
        parts.append(
            tube(
                np.add(ear, [0, -0.077, 0]),
                [0.041, 0.121, 0.043, 0.001],
                "be437d",
                M.SKIN,
                steps=18,
                up=(0, 1, 0),
                flat=0.58,
            )
        )
        parts.append(
            hoop((side * 1.114, -0.106, -0.168), (0.096, 0.143), 0.035, GOLD, M.METAL, rot=(85, 0, 0))
        )
        ear_mesh = merge(parts[n:]).place(KING.bind[KING.index["head"]], scale=0.711)
        del parts[n:]
        weight = gradient(abs(ear_mesh.vertices[:, 0]), 0.73, 1.015)
        sign = "R" if side < 0 else "L"
        ears[sign] = KING.skin(ear_mesh, {"ear." + sign: 1 - weight, "earTip." + sign: weight})
    horns = merge(parts)
    parts = []
    # Crown with eight raised points and a garnet in the center.
    a = np.linspace(-np.pi, np.pi, 113)
    spike = (0.5 + 0.5 * np.cos(8 * a)) ** 2.5
    h = np.array([0, 0.17, 0.55, 0.92, 1, 1, 0.92, 0.17, 0])[:, None]
    r = 0.46 + 0.14 * h - np.array([0, 0, 0, 0, 0.009, 0.073, 0.083, 0.073, 0.069])[:, None]
    z = 0.861 + h * (0.286 + 0.306 * spike)
    parts.extend(
        [
            surface(xyz(r * np.sin(a), -r * np.cos(a), z), GOLD, M.METAL, closed=True),
            hoop((0, 0, 0.935), 0.486, 0.061, GOLD, M.METAL),
            hoop((0, 0, 1.015), 0.525, 0.024, "ffc846", M.METAL),
            brooch((0, -0.543, 1.084), 0.168, "ed144a"),
        ]
    )
    for j in range(8):
        a = j * pi / 4
        parts.append(button((0.601 * sin(a), -0.601 * cos(a), 1.445), 0.064))
        if j:
            parts.append(ball((0.541 * sin(a), -0.541 * cos(a), 1.105), 0.072, "e52c43", M.GEM))
    return horns, ears, merge(parts)


@lru_cache
def mane():
    """Swept sideburns and a pointed beard framing the animated mouth."""
    parts = []
    rng = np.random.default_rng(16)
    for k in (-1, 1):
        for j in range(6):
            t = j / 5
            path = np.array(
                [
                    (0.755, -0.455, 0.24 - 0.54 * t),
                    (0.87, -0.47, 0.09 - 0.52 * t),
                    (0.964, -0.41, -0.075 - 0.53 * t),
                    (1.033 - 0.041 * t, -0.34, -0.13 - 0.595 * t),
                    (1.163 - 0.097 * t, -0.30, -0.064 - 0.66 * t),
                ]
            ) * [k, 1, 1]
            parts.append(
                tube(
                    path,
                    [0.044, 0.122, 0.115, 0.074, 0.001],
                    "402156" if j % 2 else "542563",
                    M.HAIR,
                    steps=17,
                    n=12,
                )
            )
        for j in range(9):
            x = 0.056 + j * 0.079
            z = -0.765 + 0.388 * (x / 0.76) ** 2
            y = -((1 - x * x - z * z) ** 0.5) * 0.902
            length = rng.uniform(0.306, 0.43)
            path = np.array(
                [
                    (x, y, z + 0.03),
                    (x * 1.04, y - 0.105, z - 0.034),
                    (x * 1.09, y - 0.129, z - 0.149),
                    (x * 1.14, y - 0.066, z - 0.249),
                    (x * 1.09 - 0.048, y + 0.035, z - length),
                ]
            ) * [k, 1, 1]
            parts.append(
                tube(
                    path,
                    [0.033, 0.099, 0.106, 0.066, 0.002],
                    rng.choice(["35194c", "462057", "5a2868"]),
                    M.HAIR,
                    steps=18,
                    n=13,
                )
            )
    return merge(parts)


def facial_skin(actor, mesh):
    """The lower face rotates about the jaw hinge with a soft transition at the cheeks."""
    pose = actor.pose
    x, y, z = mesh.vertices[:, :3].T
    jaw = gradient(z, -0.40, -0.86) * gradient(y, 0.12, -0.645)
    skin = mesh.vertices[:, 11] == M.SKIN
    bind = transform(pose.skeleton.bind[pose.skeleton.index["head"]], scale=actor.body.head_radius)
    chin = jaw * gradient(z, -0.72, -0.974) * gradient(abs(x), 0.46, 0.11) * 0.72
    weights = {"jaw": jaw - chin, "chin": chin}
    # Localized muscle rolls sit on top of the jaw and skull. Every shared
    # edge receives identical weights, even when two patches have different UVs.
    remaining = 1 - jaw

    def add(name, strength):
        influence = strength * remaining
        weights[name] = influence
        remaining[:] -= influence

    if not actor.king:
        fringe = gradient(z, 0.237, 0.61) * gradient(y, -0.52, -0.96) * (mesh.vertices[:, 11] == M.HAIR)
        add("fringe", fringe)
    front = skin * gradient(y, -0.24, -0.67)
    nose_z = -0.253 if actor.king else -0.337
    add("nose", 0.47 * front * np.exp(-((x / 0.132) ** 2) - ((z - nose_z) / 0.116) ** 2))
    for side, sign in [(-1, ".R"), (1, ".L")]:
        side_x = side * x
        flush = np.exp(-(((side_x - 0.486) / 0.21) ** 2) - ((z + 0.314) / 0.118) ** 2)
        add("cheek" + sign, front * 0.51 * flush)
        wing = np.exp(-(((side_x - 0.105) / 0.058) ** 2) - ((z - nose_z + 0.043) / 0.052) ** 2)
        add("nostril" + sign, front * 0.67 * wing)
    weights["head"] = remaining
    return pose.skeleton.skin(mesh.moved(bind), weights).deform(pose)


def character(actor, armored=False, bones=False):
    """Build the posed character and attach weapons to their solved wrists."""
    p = actor.pose
    parts = [(maul() if actor.king else sword()).moved(actor.weapon)]
    if not actor.king:
        parts.append(shield().moved(actor.shield))
    if bones:
        parts.append(actor.pose.debug_mesh(0.012 if not actor.king else 0.02))
        return merge(parts)
    parts.append(outfit(actor))
    if actor.king:
        horns, ears, crown = regalia()
        bind = transform(KING.bind[KING.index["head"]], scale=actor.body.head_radius)
        parts.extend(
            [
                horns.moved(actor.head),
                ears["R"].deform(p),
                ears["L"].deform(p),
                crown.moved(p.deform_matrix("crown") @ bind),
                mane().moved(p.deform_matrix("beard") @ bind),
            ]
        )
    if armored:
        parts.extend([helmet().moved(actor.head), plume().moved(actor.head @ transform((0, 0, 1.275)))])
    portrait = face(actor) if actor.king else expression(actor, armored)
    parts.append(facial_skin(actor, portrait))
    return merge(parts)


def knight(
    time, *, turn=0, tilt=0, pitch=0, blink=0, mood=0.4, gaze=(0, 0), speech=0.24, drop=0, armored=False
):
    a = Action(
        face=(pitch, tilt, turn),
        blink=blink,
        mood=mood,
        gaze=gaze,
        speech=speech,
        right=(-0.32, -0.35, 0.882 - 0.19 * drop, 15, -18 - 32 * drop, 0),
        left=(0.27, -0.32, 0.90 - 0.12 * drop, -9, 0, 17),
        wind=drop,
    )
    return character(animate(a, time), armored)


def king(time, *, turn=0, tilt=0, pitch=0, blink=0, mood=0, speech=0, wave=0, gaze=(0, 0)):
    a = Action(
        face=(pitch, tilt, turn),
        blink=blink,
        mood=mood,
        gaze=gaze,
        speech=speech,
        left=(
            1.34 + 0.09 * wave,
            -0.53 - 0.26 * wave,
            0.864 + 1.02 * wave,
            12,
            24 + (154 + sin(time * 10) * 22) * wave,
            8,
        ),
        curl=0.75 - 0.72 * wave,
        spread=wave,
    )
    return character(animate(a, time, True))
