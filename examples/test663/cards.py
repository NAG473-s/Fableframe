# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Fantasy card art, button layout and cursor choreography in 810 x 1440 design units."""

from functools import lru_cache
from math import sin
from random import Random

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from fableframe import Camera, Lighting, render
from fableframe.animation import ease, track
from fableframe.geometry import Material as M
from fableframe.geometry import ball, hoop, merge, rings, tube

from .props import GOLD, brooch

INK = "#180f26"
IVORY = "#fff8d8"
MINT = "#5affc2"
YELLOW = "#ffdd58"
RED = "#ff415f"
GILT = "#ffe493"
CLICK = 10.655
W, H = 810, 1440


@lru_cache(maxsize=256)
def font(size, mono=False):
    for name in (
        ("DejaVuSansMono-Bold.ttf", "LiberationMono-Bold.ttf")
        if mono
        else ("OpenSans-ExtraBold.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf")
    ):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    raise FileNotFoundError("Install the Open Sans and DejaVu Sans Mono fonts")


def text(layer, xy, message, size, color=IVORY, stroke=0, mono=False, shadow=True):
    draw = ImageDraw.Draw(layer)
    face = font(size, mono)
    x, y = map(round, xy)
    args = {"font": face, "anchor": "mm", "stroke_fill": INK, "stroke_width": stroke}
    if shadow:
        draw.text((x, y + max(2, round(size * 0.057))), message, fill=INK, **args)
    draw.text((x, y), message, fill=color, **args)


def star(draw, x, y, r, fill):
    shape = [
        (0, -1),
        (0.17, -0.23),
        (0.78, 0),
        (0.17, 0.22),
        (0, 1),
        (-0.17, 0.23),
        (-0.78, 0),
        (-0.17, -0.23),
    ]
    draw.polygon([(x + r * dx, y + r * dy) for dx, dy in shape], fill)


def bottle():
    # A heart-shaped green elixir in a guild flask, polished brass lip and stopper.
    parts = [
        rings(
            [
                (-0.665, 0.112, 0.128),
                (-0.59, 0.363, 0.263),
                (-0.436, 0.535, 0.417),
                (-0.17, 0.598, 0.503),
                (0.086, 0.516, 0.452),
                (0.268, 0.268, 0.258),
                (0.363, 0.189, 0.189),
                (0.533, 0.194, 0.194),
            ],
            "06d98c",
            M.GEM,
            n=68,
        ),
        rings(
            [
                (0.492, 0.149, 0.149),
                (0.749, 0.192, 0.192),
                (0.792, 0.161, 0.161),
                (0.802, 0.001, 0.001),
            ],
            "b76432",
            M.FABRIC,
            n=32,
        ),
        hoop((0, 0, 0.535), 0.23, 0.055, GOLD, M.METAL),
        hoop((0, 0, 0.345), 0.198, 0.032, "6b2617", M.FABRIC),
        hoop((0, 0, 0.299), 0.21, 0.021, GOLD, M.METAL),
        hoop((0, 0, -0.565), (0.426, 0.31), 0.031, GOLD, M.METAL),
        ball((0, -0.494, -0.131), (0.10, 0.045, 0.331), "e5ffbd", M.GLOW, power=0.26),
        ball((0, -0.507, -0.131), (0.308, 0.045, 0.102), "e5ffbd", M.GLOW, power=0.26),
        ball((-0.31, -0.381, 0.104), (0.101, 0.044, 0.058), "c4ffe3", M.GLOW, rot=(0, -44, 0)),
        ball((-0.429, -0.344, -0.039), 0.038, "c4ffe3", M.GLOW),
    ]
    for i in range(6):
        parts.append(
            ball(
                (0.435 + 0.186 * sin(i * 3), -0.1, 0.28 + 0.117 * i),
                0.063 - 0.006 * i,
                "41f7ae",
                M.GEM,
                n=18,
            )
        )
    return merge(parts).place(rot=(-7, 13, 0))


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
    parts = [
        rings([(z, r, 0.09 + r * 0.13) for z, r in profile], GOLD, M.METAL, power=0.36),
        rings(
            [(z * 0.84, r * 0.845, 0.07 + r * 0.106, -0.119) for z, r in profile],
            "21428f",
            M.METAL,
            power=0.42,
        ),
        brooch((0, -0.267, 0.034), 0.336, "29bafe"),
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


def corners(x0, y0, x1, y1, r):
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


@lru_cache
def card(heal):
    """The right-hand card physically covers the suffix. No label gets swapped."""
    w, h = 540, 602
    layer = Image.new("RGBA", (w, h))
    draw = ImageDraw.Draw(layer)
    deep, mid, bright = ("#03333a", "#008960", "#22e99d") if heal else ("#101e4f", "#324ca7", "#729cfa")
    for inset, color in [
        (0, INK),
        (5, "#723b2a"),
        (11, "#efab52"),
        (16, "#ffecaa"),
        (20, "#784221"),
        (26, deep),
        (33, "#ffc976"),
        (36, mid),
    ]:
        draw.polygon(corners(inset, inset, w - inset, h - inset, 39 - inset * 0.5), color)
    bg = (0.009, 0.095, 0.073) if heal else (0.015, 0.034, 0.145)
    art = render(
        bottle() if heal else crest(),
        Camera((0.32 if heal else 0, -4, 0.64), (0.32 if heal else 0, 0, 0.0), 44, 3.8, 11),
        Lighting(sky=bg, haze=bg, exposure=0.95, bloom=0.28, fog=0),
        (460, 355),
        ss=2,
    )
    layer.paste(art, (40, 40))
    rng = Random(72)
    for i in range(50):
        x, y = rng.uniform(49, 491), rng.uniform(52, 379)
        if abs(x - 270) < 129 and abs(y - 206) < 131:
            continue
        r = rng.uniform(0.8, 2.7)
        draw.ellipse((x - r, y - r, x + r, y + r), rng.choice([bright, IVORY, GILT]))
    for x, y, r in [(121, 245, 21), (397, 109, 17), (414, 291, 24), (114, 115, 13)]:
        star(draw, x, y, r, IVORY)
    for i in (-1, 1):
        for j in (-1, 1):
            x = 270 + i * 233
            y = 301 + j * 263
            draw.polygon(
                [
                    (x - 68 * i, y - 10 * j),
                    (x, y + 18 * j),
                    (x + 18 * i, y),
                    (x - 10 * i, y - 68 * j),
                    (x - 17 * i, y - 16 * j),
                ],
                "#ffd26d",
            )
            star(draw, x - 7 * i, y - 7 * j, 17, IVORY)
    for inset, color in [(0, "#713b23"), (5, GILT), (12, "#482234"), (17, bright), (21, mid)]:
        draw.polygon(corners(14 + inset, 376 + inset, 526 - inset, 540 - inset, 25), color)
    draw.line((55, 401, 485, 401), fill=bright, width=3)
    if heal:
        text(layer, (133, 454), "Heal", 64, "#f5fff3", 3)
        text(layer, (364, 454), "Enemy", 62, "#ffdf9a", 3)
    else:
        text(layer, (270, 454), "Block", 67, IVORY, 3)
    draw.line((147, 555, 393, 555), fill=GILT, width=3)
    star(draw, 270, 553, 22, GILT)
    return layer


def place(layer, source, x, y, width, angle=0, glow=None):
    """Rotate a flat HUD element around its center. X and Y are film coordinates."""
    size = max(1, int(width))
    item = source.resize((size, round(source.height * size / source.width)), Image.Resampling.LANCZOS)
    if abs(angle) > 0.01:
        item = item.rotate(angle, Image.Resampling.BICUBIC, expand=True)
    pos = (int(x - item.width / 2), int(y - item.height / 2))
    alpha = item.getchannel("A")
    outer = Image.new("RGBA", (item.width + 100, item.height + 100))
    outer.paste(glow or "#0a041d", (50, 50, 50 + item.width, 50 + item.height), alpha)
    outer = outer.filter(ImageFilter.GaussianBlur(19 if glow else 10))
    layer.alpha_composite(outer, (pos[0] - 50, pos[1] - (50 if glow else 38)))
    layer.alpha_composite(item, pos)


def pointer(layer, x, y, hit, scale=1):
    d = ImageDraw.Draw(layer)
    if 0 < hit < 1:
        r = 20 + hit * 85
        d.ellipse((x - r, y - r, x + r, y + r), outline="#fffacc", width=max(1, round((1 - hit) * 10)))
    v = [(0, 0), (9, 85), (29, 65), (49, 102), (66, 93), (46, 57), (76, 51)]
    for shift, color, w in [(6, "#291528", 12), (0, INK, 9), (0, "white", 1)]:
        polygon = [(x + a * scale, y + b * scale + shift) for a, b in v]
        d.polygon(polygon, color)
        d.line([*polygon, polygon[0]], color, width=w, joint="curve")


def deal(layer, t, teaser=False):
    reveal = ease(t, CLICK + 0.055, 11.38)
    fly = ease(t, 12.76, 13.29)
    arrive = ease(t, 5.62, 6.11)
    if not arrive:
        return
    hover = ease(t, 8.35, 9.79)
    tap = ease(t, CLICK - 0.11, CLICK) - ease(t, CLICK, CLICK + 0.092)
    lift = (24 * hover - 18 * tap) * (1 - reveal)
    zoom = 1 if teaser else 0
    compact = 0 if teaser else 1 - ease(t, 9.16, 9.78)
    width = 490 + 35 * zoom - 139 * compact
    y = 1035 + 570 * (1 - arrive) + sin(t * 3) * 4 - 10 * zoom
    y += 84 * compact
    center = 288 + width * 0.054 + 17 * compact
    left = (
        center - 57 * reveal + 21 * fly,
        y - lift - 54 * reveal + 83 * fly,
        (width - 20 * reveal) * (1 - 0.88 * fly),
        2 + 7 * reveal + 12 * fly,
    )
    right = (
        center + width * 0.425 + 101 * reveal,
        y + 8 + 111 * reveal + 518 * fly,
        width - 150 * reveal,
        -2 - 11 * reveal,
    )
    if reveal < 0.43:
        place(layer, card(True), *left, glow="#21ec97" if hover > 0.72 else None)
        place(layer, card(False), *right)
    else:
        place(layer, card(False), *right)
        place(layer, card(True), *left, glow="#38ffac")
    if t < CLICK + 0.29:
        px, py = track(
            t,
            (5.62, (790, 1550)),
            (6.43, (627, 1217)),
            (7.21, (595, 1199)),
            (7.72, (563, 1213)),
            (8.43, (372, 1263)),
            (9.26, (216, 1186)),
            (9.76, (157, 1173)),
            (10.49, (192, 1173)),
            (CLICK, (193, 1173)),
            (CLICK + 0.30, (344, 1581)),
        )
        if teaser:
            px, py = track(t, (9.45, (233, 1222)), (10.18, (149, 1171)), (10.49, (195, 1175)))
        px = 405 + (px - 405) * (1 - 0.29 * compact)
        py += 39 * compact
        pointer(layer, px, py, (t - CLICK) * 3, 1.12 - 0.33 * tap - 0.26 * compact)
