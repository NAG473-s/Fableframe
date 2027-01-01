"""Original characters Brin and King Mallow, assembled from joint-local meshes."""

from functools import lru_cache
from math import cos, pi, sin

import numpy as np

from fableframe.geometry import Material as M
from fableframe.geometry import (
    ball,
    gem,
    hoop,
    merge,
    rgb,
    rings,
    surface,
    transform,
    tube,
    xyz,
)

from .brin import expression
from .faces import face

GOLD = "f6ad3b"
STEEL = "617bb5"
INK = "24152f"
BLUE = "183475"
SCARLET = "cc1938"
PURPLE = "8641be"
DARK = "2b174c"


def button(at, size, color=GOLD):
    return ball(at, size, color, M.METAL, n=16)


def brooch(center, r, color):
    return merge(
        [
            ball((0, 0, 0), (1, 0.40, 1.15), GOLD, M.METAL, n=24),
            ball((0, -0.19, 0), (0.84, 0.34, 0.96), "602144", M.METAL, n=16),
            gem((0, -0.43, 0), (0.71, 0.34, 0.85), color),
            ball((-0.18, -0.69, 0.29), 0.076, "fff8bb", M.GLOW, n=10),
        ]
    ).place(center, scale=r)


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
def sword():
    parts = [
        tube([(0, 0, -0.235), (0, 0, 0.109)], 0.038, "633347", M.FABRIC),
        button((0, 0, -0.236), 0.063),
        tube(
            [
                (-0.217, 0, 0.161),
                (-0.126, 0, 0.116),
                (0, 0, 0.137),
                (0.126, 0, 0.116),
                (0.217, 0, 0.161),
            ],
            [0.012, 0.045, 0.054, 0.045, 0.012],
            GOLD,
            M.METAL,
            steps=23,
        ),
        brooch((0, -0.03, 0.132), 0.072, "26eafa"),
        rings(
            [(0.149, 0.055, 0.025), (0.248, 0.090, 0.034), (0.69, 0.078, 0.025), (0.882, 0.001, 0.001)],
            "bedcff",
            M.METAL,
            n=4,
        ),
    ]
    for k in (-1, 1):
        parts.append(
            tube(
                [(k * 0.05, 0, 0.158), (k * 0.09, 0, 0.248), (k * 0.078, 0, 0.69), (0, 0, 0.88)],
                [0.006, 0.009, 0.006, 0.001],
                "fff7dc",
                M.METAL,
            )
        )
    return merge(parts)


def boot(side, monster):
    parts = [
        ball((0, 0, 0.285), (0.105, 0.114, 0.21), BLUE, M.FABRIC),
        ball((0, -0.046, 0.107), (0.13, 0.185, 0.098), "542438", M.FABRIC, power=0.72),
        ball((0, -0.121, 0.117), (0.143, 0.143, 0.112), STEEL, M.METAL, power=0.84),
        ball((0, -0.062, 0.043), (0.144, 0.196, 0.046), DARK, M.FABRIC, power=0.58),
        hoop((0, 0, 0.192), 0.119, 0.022, GOLD, M.METAL),
        ball((0, -0.115, 0.23), (0.085, 0.04, 0.092), STEEL, M.METAL),
    ]
    return merge(parts).place(
        (side * (0.35 if monster else 0.158), 0, 0), rot=(0, 0, side * 16), scale=1.9 if monster else 1
    )


@lru_cache
def knight_body():
    parts = [
        rings(
            [
                (0.285, 0.258, 0.174),
                (0.44, 0.239, 0.186),
                (0.605, 0.281, 0.226),
                (0.70, 0.286, 0.203),
                (0.795, 0.126, 0.135),
            ],
            BLUE,
            M.FABRIC,
        ),
        hoop((0, 0, 0.447), (0.246, 0.181), 0.046, "642536", M.FABRIC),
        ball((0, -0.224, 0.443), (0.077, 0.024, 0.059), GOLD, M.METAL, power=0.48),
        ball((0, -0.25, 0.443), (0.048, 0.011, 0.036), INK, power=0.55),
        ball((0, -0.058, 0.649), (0.273, 0.204, 0.161), STEEL, M.METAL, n=38),
        hoop((0, 0, 0.794), (0.289, 0.244), 0.078, SCARLET, M.FABRIC, rot=(7, 5, 0)),
        hoop((0, 0, 0.85), (0.267, 0.23), 0.073, "f52840", M.FABRIC, rot=(-3, -7, 0)),
        brooch((-0.06, -0.299, 0.73), 0.077, "21e6e2"),
    ]
    for k in (-1, 1):
        parts.extend(
            [
                boot(k, False),
                ball(
                    (k * 0.319, -0.022, 0.605),
                    (0.094, 0.108, 0.16),
                    BLUE,
                    M.FABRIC,
                    rot=(0, -k * 23, 0),
                ),
                ball((k * 0.294, 0, 0.714), (0.154, 0.187, 0.134), STEEL, M.METAL),
                hoop((k * 0.304, 0, 0.682), (0.151, 0.181), 0.022, GOLD, M.METAL, rot=(0, k * 19, 0)),
                button((k * 0.322, -0.189, 0.726), 0.022),
            ]
        )
    return merge(parts)


@lru_cache
def glove():
    parts = [
        ball((0, 0, 0), (0.098, 0.096, 0.105), "683143", M.FABRIC),
        hoop((0, 0.091, 0.012), 0.094, 0.019, GOLD, M.METAL, rot=(90, 0, 0)),
    ]
    for j in range(3):
        parts.append(ball((0, -0.060, 0.052 - j * 0.052), (0.085, 0.054, 0.034), "874436", M.FABRIC))
    parts.append(ball((0.075, -0.033, 0.038), (0.04, 0.067, 0.046), "98543a", M.FABRIC))
    return merge(parts)


@lru_cache
def shield():
    return merge(
        [
            ball((0, 0, 0), (0.25, 0.047, 0.269), GOLD, M.METAL, n=44),
            ball((0, -0.03, 0), (0.219, 0.048, 0.235), BLUE, M.METAL, n=44),
            hoop((0, -0.066, 0), (0.185, 0.2), 0.009, "fcc564", M.METAL, rot=(90, 0, 0)),
            brooch((0, -0.068, 0), 0.107, "00cef1"),
            *[button((0.2 * sin(i * pi / 4), -0.052, 0.21 * cos(i * pi / 4)), 0.014) for i in range(8)],
        ]
    )


def knight(
    time, *, turn=0, tilt=0, pitch=0, blink=0, mood=0.4, gaze=(0, 0), speech=0.24, drop=0, armored=False
):
    breath = 0.008 * sin(time * 4)
    head = transform((0, -0.057, 1.287 + breath - 0.027 * drop), (pitch, tilt, turn), 0.311)
    hand = (-0.365, -0.241, 0.532 + 0.022 * sin(3 * time) - 0.087 * drop)
    scarf = tube(
        [
            (-0.08, 0.14, 0.798),
            (-0.34, 0.234, 0.782),
            (-0.58, 0.26, 0.694 + 0.035 * sin(4 * time)),
            (-0.81, 0.321, 0.74 + 0.058 * sin(3 * time)),
            (-0.94, 0.37, 0.693 + 0.063 * sin(5 * time)),
        ],
        [0.065, 0.079, 0.081, 0.065, 0.016],
        SCARLET,
        M.FABRIC,
        flat=0.28,
        up=(0, 1, 0),
        steps=22,
    )
    portrait = (
        merge([helmet(), face(False, mood=mood, gaze=gaze, speech=speech, blink=blink)])
        if armored
        else expression(blink, mood, gaze, speech)
    )
    forearm = tube(
        [(-0.33, 0.012, 0.543), (-0.37, -0.115, 0.482 - 0.074 * drop), hand],
        [0.087, 0.093, 0.076],
        BLUE,
        M.FABRIC,
        steps=12,
    )
    return merge(
        [
            knight_body(),
            scarf,
            forearm,
            portrait.moved(head),
            ball((0, -0.01, 0.956), (0.131, 0.128, 0.239), "dc8458", M.SKIN, n=32),
            *(
                [plume().moved(head @ transform((0, 0, 1.275), (0, 5 * sin(time * 4), 0)))]
                if armored
                else []
            ),
            glove().place(hand),
            sword().place(hand, (0, -19 - 28 * drop + 3 * sin(time * 2), 0)),
            glove().place((0.334, -0.172, 0.525)),
            shield().place((0.331, -0.253, 0.547 - 0.044 * drop), (1, 8, 22)),
        ]
    )


@lru_cache
def regalia():
    parts = []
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
        for j in range(3):
            px = side * (0.093 + j * 0.101)
            pz = 0.54 + 0.102 * (j % 2)
            y = -0.894 * (1 - px * px - pz * pz) ** 0.5
            parts.append(
                ball((px, y, pz), (0.047, 0.021, 0.058), "9c52c7", M.SKIN, rot=(0, side * 17, 0))
            )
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
    return merge(parts)


@lru_cache
def king_body():
    parts = [
        ball((0, 0.026, 1.034), (0.795, 0.568, 0.845), DARK, M.FABRIC, n=48),
        ball((0, 0.424, 1.004), (1.026, 0.398, 1.04), SCARLET, M.FABRIC, n=48),
        ball((0, -0.401, 1.053), (0.63, 0.251, 0.687), "543381", M.METAL, n=48),
        hoop((0, 0, 0.724), (0.767, 0.557), 0.079, "281333", M.FABRIC, n=48),
        brooch((0, -0.617, 0.707), 0.164, "ee193d"),
        hoop((0, 0, 1.499), (0.742, 0.579), 0.142, SCARLET, M.FABRIC, rot=(9, 0, 0)),
        brooch((0, -0.732, 1.158), 0.246, "f51a4b"),
    ]
    for j in range(19):
        u = (j - 9) / 9
        parts.append(
            hoop(
                (0.705 * u, -0.666 + 0.17 * u * u, 1.169 + 0.348 * u * u),
                (0.068, 0.056),
                0.024,
                GOLD,
                M.METAL,
                rot=(90, j * 4, 50 * (j % 2)),
            )
        )
    for side in (-1, 1):
        parts.extend(
            [
                boot(side, True),
                ball((side * 0.803, 0, 1.371), (0.408, 0.472, 0.315), "48346d", M.METAL, n=32),
                hoop(
                    (side * 0.827, 0, 1.302), (0.4, 0.458), 0.055, GOLD, M.METAL, rot=(0, side * 18, 0)
                ),
                ball(
                    (side * 0.884, -0.068, 1.094),
                    (0.247, 0.246, 0.396),
                    PURPLE,
                    M.SKIN,
                    rot=(0, -side * 24, 0),
                ),
            ]
        )
        for j in range(3):
            x = side * (0.77 + 0.175 * j)
            parts.append(
                tube(
                    [
                        (x, -0.026, 1.58 - 0.091 * j),
                        (x + 0.065 * side, -0.06, 1.743 - 0.092 * j),
                        (x + 0.167 * side, -0.06, 1.915 - 0.09 * j),
                    ],
                    [0.129, 0.079, 0.002],
                    GOLD,
                    M.METAL,
                    n=18,
                    steps=13,
                )
            )
    return merge(parts)


@lru_cache
def palm(open_hand):
    # Local +Z points from the wrist to the fingertips.
    parts = [
        ball((0, 0, 0.136), (0.228, 0.143, 0.236), PURPLE, M.SKIN, n=32),
        rings(
            [
                (-0.18, 0.168, 0.172),
                (-0.162, 0.19, 0.19),
                (-0.039, 0.176, 0.176),
                (0.005, 0.165, 0.165),
            ],
            DARK,
            M.METAL,
        ),
        hoop((0, 0, -0.166), 0.191, 0.031, GOLD, M.METAL),
        hoop((0, 0, -0.017), 0.175, 0.032, GOLD, M.METAL),
        button((0, -0.184, -0.093), 0.048),
    ]
    if open_hand:
        for i in range(4):
            u = (i - 1.5) / 1.5
            tip = (0.254 * u, -0.019, 0.65 - 0.10 * u * u)
            parts.append(
                tube(
                    [(0.15 * u, 0, 0.245), (0.205 * u, -0.007, 0.39), tip],
                    [0.074, 0.069, 0.061],
                    PURPLE,
                    M.SKIN,
                    steps=12,
                )
            )
            parts.append(ball(tip, 0.061, PURPLE, M.SKIN, n=16))
            parts.append(ball((tip[0], 0.022, tip[2] - 0.006), (0.05, 0.034, 0.063), "683094", n=14))
        tip = (-0.346, -0.074, 0.253)
        parts.append(
            tube(
                [(-0.066, 0, 0.053), (-0.202, -0.056, 0.109), tip],
                [0.116, 0.096, 0.071],
                PURPLE,
                M.SKIN,
                steps=14,
            )
        )
        parts.append(ball(tip, 0.071, PURPLE, M.SKIN, n=16))
    else:
        for j in range(4):
            parts.append(ball(((j - 1.5) * 0.11, -0.079, 0.238), (0.086, 0.126, 0.118), PURPLE, M.SKIN))
        parts.append(ball((-0.146, -0.141, 0.089), (0.127, 0.099, 0.098), PURPLE, M.SKIN))
    return merge(parts)


def king(time, *, turn=0, tilt=0, pitch=0, blink=0, mood=0, speech=0, wave=0, gaze=(0, 0)):
    breath = 0.032 * sin(3 * time)
    head = transform((0, -0.138, 2.139 + breath), (pitch, tilt, turn), 0.792)
    parts = [
        king_body(),
        regalia().moved(head),
        mane().moved(head),
        face(True, mood=mood, blink=blink, speech=speech, gaze=gaze).moved(head),
    ]
    for side in (-1, 1):
        lift = wave if side == 1 else 0
        elbow = (side * 1.014, -0.147 - 0.056 * lift, 0.94 + 0.324 * lift)
        angle = 151 - 139 * lift + sin(time * 10) * lift * 11
        arm = transform(elbow, (24 * lift, side * angle, 0))
        parts.append(ball(elbow, 0.213, PURPLE, M.SKIN))
        parts.append(ball((0, 0, 0.254), (0.193, 0.191, 0.355), PURPLE, M.SKIN).moved(arm))
        hand = arm @ transform(
            (0, 0, 0.534), (0, side * (-16 + lift * (5 + sin(time * 10 - 0.8) * 22)), side * 8)
        )
        parts.append(palm(lift > 0.27).moved(hand))
    return merge(parts)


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
