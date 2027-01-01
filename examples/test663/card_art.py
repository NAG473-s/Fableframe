# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Gilt card faces. All reliefs, stones and inlays are modeled in card units."""

from math import cos, pi, sin, tau

import numpy as np
from PIL import Image, ImageDraw

from fableframe import Camera, Lighting, render
from fableframe.geometry import Material as M
from fableframe.geometry import ball, hoop, merge, rgb, rings, spline, surface, tube, xyz

from .actors import Action, animate
from .cast import facial_skin, regalia
from .faces import face
from .hair import beard
from .props import BRONZE, GILT, GOLD, brooch, emboss, sunburst

W, H = 540, 602
DARK = "341b23"
AMBER = "dc8b37"
MOSS = "006c53"
BLUE = "1b3386"


def at(x, y, h):
    return x - W / 2, -h, H / 2 - y


def outline(x0, y0, x1, y1, r):
    return [
        (x0 + r, y0),
        (x1 - r, y0),
        (x1, y0 + r),
        (x1, y1 - r),
        (x1 - r, y1),
        (x0 + r, y1),
        (x0, y1 - r),
        (x0, y0 + r),
    ]


def bezel(bounds, radius, profile, mat=M.METAL):
    """Sweep a stepped goldsmith's section around an octagonal opening."""
    x0, y0, x1, y1 = bounds
    rows = []
    for inset, height, _ in profile:
        shape = outline(x0 + inset, y0 + inset, x1 - inset, y1 - inset, max(2, radius - inset * 0.526))
        pts = np.array([at(x, y, height) for x, y in shape])
        # Keep a flat section between the highlights on the clipped corners.
        first = np.repeat(pts, 3, axis=0)
        first[::3] = 0.92 * pts + 0.08 * np.roll(pts, 1, axis=0)
        first[2::3] = 0.92 * pts + 0.08 * np.roll(pts, -1, axis=0)
        rows.append(np.vstack([first, first[0]]))
    colors = np.array([rgb(color) for _, _, color in profile])
    return surface(np.stack(rows), colors[:, None, :], mat, closed=True)


def enamel(heal, button=False):
    """Baked vitreous enamel over a sunburst plate."""
    x0, y0, x1, y1 = (25, 389, 515, 524) if button else (21, 21, 519, 581)
    u, v = np.meshgrid(np.linspace(0, 1, 127), np.linspace(0, 1, 151))
    x, y = x0 + u * (x1 - x0), y0 + v * (y1 - y0)
    if button:
        light = rgb("05af71" if heal else "3b61c7")
        dark = rgb("005747" if heal else "111c62")
        mix = 0.1 + 0.75 * (1 - v) + 0.116 * np.sin(2.81 * u) + 0.061 * np.cos(5.1 * u + 3.2 * v)
        height = 23 + 0.93 * np.sin(v * pi)
    else:
        px, py = (x - (155 if heal else 270)) / 222, (y - 212) / 198
        angle = np.arctan2(py, px)
        rays = (0.5 + 0.5 * np.cos(29 * angle + 0.3 * np.sin(5 * angle))) ** 3
        mix = (0.84 + 0.16 * rays) * np.exp(-1.21 * (px**2 + py**2))
        if heal:
            mix += 0.34 * np.exp(-((x - 393) ** 2 + (y - 202) ** 2) / 13224)
        light = rgb("008a69" if heal else "2362ac")
        dark = rgb("072d2c" if heal else "14193e")
        height = np.zeros_like(x) + 5
    p = xyz(x - W / 2, -height, H / 2 - y)
    shade = dark + (light - dark) * mix[..., None]
    return surface(p, shade, M.MATTE)


def flask():
    """Rounded potion bottle with a cork stopper and a raised white cross."""
    profile = spline(
        [
            (-0.695, 0.071, 0.061),
            (-0.661, 0.282, 0.235),
            (-0.539, 0.467, 0.388),
            (-0.33, 0.566, 0.494),
            (-0.13, 0.572, 0.512),
            (0.082, 0.499, 0.456),
            (0.217, 0.369, 0.343),
            (0.303, 0.241, 0.247),
            (0.367, 0.215, 0.198),
            (0.551, 0.211, 0.207),
        ],
        83,
    )
    tint = np.array([rgb(c) for c in ("046754", "07d592", "00995e", "07b988", "77e2c5", "10b596")])
    colors = np.stack(
        [np.interp(profile[:, 0], [-0.695, -0.57, -0.241, 0.146, 0.204, 0.54], col) for col in tint.T],
        axis=-1,
    )
    parts = [
        rings(profile, colors[:, None, :], M.GEM, n=96),
        rings(
            [
                (0.492, 0.149, 0.149),
                (0.761, 0.194, 0.194),
                (0.795, 0.176, 0.176),
                (0.806, 0.103, 0.103),
                (0.806, 0.001, 0.001),
            ],
            "a64d25",
            M.LEATHER,
            n=42,
        ),
        hoop((0, 0, 0.546), 0.236, 0.058, GOLD, M.METAL),
        hoop((0, 0, 0.414), 0.228, 0.043, BRONZE, M.METAL),
        hoop((0, 0, 0.374), 0.226, 0.027, GILT, M.METAL),
        hoop((0, 0, -0.619), (0.389, 0.325), 0.036, GOLD, M.METAL),
        hoop((0, 0, -0.668), (0.281, 0.237), 0.034, GILT, M.METAL),
        ball((0, -0.498, -0.199), (0.139, 0.05, 0.347), "076047", M.METAL, power=0.223),
        ball((0, -0.498, -0.199), (0.345, 0.05, 0.137), "076047", M.METAL, power=0.223),
        ball((0, -0.516, -0.199), (0.11, 0.055, 0.313), "fcfff1", M.GLOW, power=0.225),
        ball((0, -0.516, -0.199), (0.31, 0.055, 0.11), "fcfff1", M.GLOW, power=0.225),
        ball((-0.287, -0.345, 0.12), (0.117, 0.05, 0.058), "d9ffec", M.GLOW, rot=(0, -44, 0)),
        ball((-0.39, -0.339, -0.01), 0.038, "c4ffe3", M.GLOW),
    ]
    for j in range(3):
        curve = [
            (-0.218, 0.04, 0.43),
            (-0.436, 0.032, 0.47 + 0.036 * j),
            (-0.519 - 0.061 * j, 0.03, 0.29 + 0.154 * j),
        ]
        parts.append(tube(curve, [0.012, 0.077, 0.001], "71e564", M.LEAF, n=12, steps=17, flat=0.38))
    for j in range(5):
        parts.append(
            ball(
                (0.435 + 0.111 * sin(3 * j), -0.079, 0.277 + 0.131 * j),
                0.063 - 0.0068 * j,
                "4ff7bb",
                M.GEM,
                n=16,
            )
        )
    return merge(parts).place(rot=(-6, 13, 0))


def crest():
    profile = [
        (-0.803, 0.001),
        (-0.715, 0.167),
        (-0.493, 0.442),
        (-0.18, 0.623),
        (0.12, 0.693),
        (0.517, 0.712),
        (0.548, 0.676),
        (0.614, 0.266),
        (0.794, 0.001),
    ]
    profile = spline(profile, 51)
    parts = [
        rings([(z, r, 0.09 + r * 0.13) for z, r in profile], GOLD, M.METAL, power=0.36),
        rings(
            [(z * 0.84, r * 0.845, 0.07 + r * 0.106, -0.119) for z, r in profile],
            "21428f",
            M.METAL,
            power=0.42,
        ),
        brooch((0, -0.267, 0.034), 0.336, "099edb"),
    ]
    for k in (-1, 1):
        for j in range(3):
            parts.append(
                tube(
                    [
                        (k * 0.21, -0.309, 0.176 - j * 0.135),
                        (k * 0.38, -0.29, 0.262 - j * 0.136),
                        (k * (0.531 - 0.021 * j), -0.267, 0.416 - j * 0.149),
                    ],
                    [0.064, 0.066, 0.002],
                    "ffe58f",
                    M.METAL,
                    steps=12,
                )
            )
    return merge(parts).place(rot=(-9, -6, -12))


def cameo():
    """The king's actual face and beard sit inside the concealed right medallion."""
    actor = animate(
        Action(face=(2, -4, -11), mood=0.833, speech=0.527, gaze=(-0.063, 0.014)), 0.705, True
    )
    horns, ears, crown = regalia()
    parts = [facial_skin(actor, face(actor)), horns.moved(actor.head), crown.moved(actor.head)]
    parts.extend(ear.deform(actor.pose) for ear in ears.values())
    parts.extend(chunk.deform(actor.pose) for chunk in beard())
    head = merge(parts).place(-actor.pose.point("head"))
    return head.place(at(391, 215, 48), scale=(78, 39, 78))


def medallion(x, y, r, heal):
    """The center of each disk is darker than its raised gold lip."""
    tint = "0d4c43" if heal else "1b457c"
    center = at(x, y, 10)
    parts = [ball(center, (r, 4, r), tint, M.METAL, n=56)]
    for scale, d, width, hue in [(1.025, 10, 2.1, BRONZE), (1, 12, 2.9, GOLD), (0.918, 13, 1.3, AMBER)]:
        parts.append(hoop(at(x, y, d), r * scale, width, hue, M.METAL, rot=(90, 0, 0), n=112))
    for j in range(24):
        a = tau * j / 24
        parts.append(ball(at(x + r * cos(a), y + r * sin(a), 14), 1.85, GILT, M.METAL, n=9))
    return merge(parts)


def trim(heal):
    stone = "3bffb1" if heal else "30bff9"
    deep = MOSS if heal else BLUE
    parts = [
        bezel(
            (0, 0, W, H),
            38,
            [
                (0, 0, DARK),
                (3, 10, DARK),
                (7, 17, BRONZE),
                (9, 20, GOLD),
                (14, 21, GILT),
                (17, 19, GOLD),
                (20, 13, BRONZE),
                (22, 12, DARK),
                (24, 11, deep),
                (29, 10, deep),
                (30, 14, GOLD),
                (33, 14, GILT),
                (35, 9, BRONZE),
                (37, 4, DARK),
            ],
        ),
        enamel(heal),
        enamel(heal, True),
        bezel(
            (12, 372, 528, 543),
            28,
            [
                (0, 13, DARK),
                (3, 22, BRONZE),
                (7, 25, GOLD),
                (11, 27, GILT),
                (14, 26, GOLD),
                (17, 22, DARK),
                (20, 23, deep),
                (22, 27, stone),
                (26, 26, deep),
                (28, 22, deep),
            ],
        ),
    ]
    for side in (-1, 1):
        for row in (-1, 1):
            x = 270 + side * 229
            y = 301 + row * 260
            p = np.array(
                [(-85, 18), (-27, 18), (14, -21), (14, -83), (3, -38), (-8, -11), (-43, 6)]
            ) * [side, -row]
            parts.append(emboss(p, at(x, y, 18), 13, (BRONZE, GILT, GOLD)))
            parts.append(brooch(at(x, y, 29), 13, stone))
        a = np.linspace(0, 1, 29)
        tips = xyz(side * (18 + 141 * a), -18 - 2 * np.sin(pi * a), -261 + 3 * np.sin(pi * a))
        parts.append(tube(tips, 3.9 * (1 - 0.98 * a), GOLD, M.METAL, n=7))
        for j in range(3):
            parts.append(
                ball(at(270 + side * (135 + j * 19), 561, 19), 3.7 - j * 0.9, GILT, M.METAL, n=11)
            )
    parts.extend([sunburst(at(270, 560, 26), 23, 0.921), brooch(at(270, 560, 33), 10.5, stone)])
    return parts


def relief(heal):
    parts = trim(heal)
    if heal:
        parts.append(medallion(391, 204, 86, True))
        parts.append(cameo())
        parts.append(flask().place(at(145, 216, 65), scale=143))
        for k in range(2):
            arrow = np.array(
                [[-0.9, 0.63], [-0.47, 0.72], [0.23, 0], [-0.47, -0.72], [-0.9, -0.63], [-0.39, 0]]
            )
            parts.append(emboss(arrow, at(277 + k * 21, 214, 21), 0.26, (BRONZE, GOLD, GILT), size=30))
        marks = [
            (74, 135, 12),
            (224, 91, 5),
            (75, 277, 19),
            (211, 307, 10),
            (426, 83, 9),
            (342, 306, 11),
            (456, 301, 7),
        ]
    else:
        parts.append(medallion(270, 211, 130, False))
        parts.append(crest().place(at(270, 213, 50), scale=159))
        marks = [
            (95, 124, 11),
            (135, 314, 16),
            (420, 309, 12),
            (455, 177, 7),
            (415, 106, 17),
            (80, 243, 21),
        ]
    for x, y, r in marks:
        parts.append(sunburst(at(x, y, 22), r, 1.35, GILT))
    rng = np.random.default_rng(550)
    for x, y, r in rng.uniform([54, 51, 0.7], [486, 358, 2.4], size=(88, 3)):
        parts.append(ball(at(x, y, 7), r, "ffe99f", M.GLOW, n=8))
    return merge(parts).place(scale=1 / 300)


def image(heal, scale=2, *, detailed=True):
    """Render the static relief once, before the screen-space card animation."""
    back = (0.002, 0.001, 0.005)
    camera = Camera((0, -110, 0), (0, 0, 0), 110 * 36 * 300 / H, 110, 100)
    light = Lighting(
        key=(-0.64, -0.83, 0.76),
        key_radius=0.37,
        key_color=(1.74, 1.49, 1.18),
        sun=(0.89, -0.11, 0.71),
        sun_color=(3.91, 2.21, 0.863),
        sun_radius=0.18,
        sky=back,
        haze=back,
        exposure=0.921,
        ambient=0.984,
        bloom=0.21,
        fog=0,
        vignette=0.065,
    )
    art = render(
        relief(heal),
        camera,
        light,
        (scale * W, scale * H),
        ss=2 if detailed else 1,
        quality=detailed,
        indirect=10 if detailed else 0,
    )
    mask = Image.new("L", art.size)
    ImageDraw.Draw(mask).polygon([(scale * x, scale * y) for x, y in outline(0, 0, W, H, 38)], 255)
    art.putalpha(mask)
    return art
