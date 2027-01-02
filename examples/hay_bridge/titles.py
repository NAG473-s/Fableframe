# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""The game prompt, the guessing window and all of the spoken dialogue."""

from functools import lru_cache
from math import cos, exp, pi, sin

import numpy as np
from PIL import Image, ImageDraw

from examples.test663.cards import font, pointer, text
from fableframe.animation import ease
from fableframe.finish import film_finish, thread_safe

from .scene import CHASE, INTRO, PASS, PEEP, VOTE

W, H = 1080, 1920
INK = "#160f29"
CREAM = "#fff8e4"
SUN = "#ffdb4a"
FROST = "#8ff5ff"
MINT = "#70ffd1"
RED = "#ff5464"
BLUE = "#106ace"
CLICK = 8.32

CUES = (
    (1.542, 2.583, "I asked AI"),
    (2.583, 3.625, "to make this bridge"),
    (3.625, 4.417, "prettier."),
    (4.417, 5.292, "Which wagon"),
    (5.292, 6.792, "won\N{RIGHT SINGLE QUOTATION MARK}t make it across?"),
    (6.875, 8.25, "They both fit before."),
    (11.667, 14.125, "A or B?"),
    (19.667, 20.625, "B!"),
)


def bounce(t, start):
    a = max(0, t - start)
    return 1 + 0.106 * sin(24 * a) * exp(-9 * a)


def label(layer, xy, words, size, fill=CREAM, stroke=9, limit=926):
    while font(round(size), italic=True).getlength(words) > limit:
        size -= 1
    text(layer, xy, words, round(size), fill, stroke, design=W, ink=INK, italic=True)


def spark(draw, x, y, r, color):
    points = []
    for i in range(8):
        a = i * pi / 4
        size = r * (0.32 if i % 2 else 1)
        points.append((x + size * cos(a), y + size * sin(a)))
    draw.polygon(points, color)


def upgrade(layer, t):
    reveal = ease(t, 7.46, 7.784)
    press = ease(t, CLICK - 0.073, CLICK + 0.013) - ease(t, CLICK + 0.017, CLICK + 0.132)
    drop = ease(t, CLICK + 0.23, CLICK + 0.62)
    anim = 1 - 0.054 * press
    x, y = 508, 318 - 481 * (1 - reveal + drop)
    draw = ImageDraw.Draw(layer)
    for r, off, c in [
        (4, 14, INK),
        (0, 9, "#d28b24"),
        (0, 0, "#ffdf78"),
        (-7, 1, INK),
        (-18, 1, "#291848"),
    ]:
        w, h = anim * (346 + r), anim * (89 + r)
        draw.rounded_rectangle((x - w, y - h + off, x + w, y + h + off), round(h * 0.734), fill=c)
    for i, (dx, dy, r) in enumerate(((-264, 5, 38), (-221, -26, 19), (-229, 29, 12))):
        spark(
            draw, x + dx * anim, y + dy * anim, r * (1 + 0.109 * cos(t * 10 + i)), FROST if i else SUN
        )
    label(layer, (x + 47 * anim, y), "AI BEAUTIFY", 81 * anim, SUN if press < 0.45 else CREAM, 4)
    if t < CLICK + 0.397:
        u = ease(t, 7.64, CLICK - 0.061)
        pointer(
            layer,
            (1144 - 424 * u) * 0.75,
            (881 - 548 * u + 86 * press) * 0.75,
            ease(t, CLICK, CLICK + 0.342),
            1.122 - 0.128 * press,
        )


def vote(layer, t):
    d = ImageDraw.Draw(layer)
    d.rectangle((0, 950, W, 970), INK)
    d.rectangle((0, 957, W, 962), SUN)
    d.rounded_rectangle((239, 870, 822, 1054), radius=88, fill=INK, outline="#8b591e", width=14)
    d.rounded_rectangle((242, 873, 819, 1051), radius=86, outline="#ffe88d", width=6)
    # The countdown surrounds the question, outside the ponies' silhouettes.
    left = 1 - ease(t, VOTE, PASS)
    d.rounded_rectangle((346, 1011, 715, 1026), 7, fill="#593952")
    if left > 0.019:
        d.rounded_rectangle((346, 1011, 346 + 369 * left, 1026), 7, fill=SUN)
    label(layer, (531, 952), "A OR B?", 101 * bounce(t, 11.67), CREAM, 3)


def status(layer, t, k, good):
    d = ImageDraw.Draw(layer)
    fill = MINT if good else RED
    x, y = 505, 354
    s = bounce(t, 15.997 if good else 19.647)
    w = 146 * s
    h = 91 * s
    d.rounded_rectangle((x - w, y - h, x + w, y + h), h * 0.81, fill=INK, outline=fill, width=8)
    label(layer, (x - 53, y), k, 111 * s, CREAM, 2)
    if good:
        d.line([(x + 14, y + 3), (x + 45, y + 34), (x + 101, y - 34)], fill, width=20, joint="curve")
    else:
        for i in (-1, 1):
            d.line([(x + 53 - 32, y - i * 32), (x + 53 + 32, y + i * 32)], fill, width=19)


def ending(layer, t):
    for i, words in enumerate(("PRETTIER", "PLAYABLE")):
        start = (21.715, 22.58)[i]
        if t < start:
            continue
        x = 517
        y = (1302, 1436)[i] + round(35 * (1 - ease(t, start, start + 0.18)))
        d = ImageDraw.Draw(layer)
        col = MINT if not i else RED
        d.rounded_rectangle((x - 281, y - 58, x + 281, y + 58), 51, fill=INK, outline=col, width=5)
        label(layer, (x + 43, y), words, 72, CREAM, 2)
        q = x - 191
        if not i:
            d.line([(q - 32, y), (q - 11, y + 21), (q + 34, y - 23)], col, width=12, joint="curve")
        else:
            for j in (-1, 1):
                d.line([(q - 23, y - 23 * j), (q + 23, y + 23 * j)], col, width=13)


@lru_cache(maxsize=2)
def shade(split):
    y = np.linspace(0, 1, 400)
    level = 101 * np.clip((y - 0.67) * 3, 0, 1) ** 1.11 + 42 * np.clip((0.17 - y) * 5, 0, 1)
    if split:
        level = level * 0.37 + 57 * np.clip(1 - abs(y - 0.5) * 8, 0, 1)
    layer = Image.new("RGBA", (1, len(y)), INK)
    layer.putalpha(Image.fromarray(level[:, None].astype("uint8")))
    return layer.resize((W, H))


def overlay(t):
    split = VOTE <= t < PASS
    layer = Image.new("RGBA", (W, H))
    if t < INTRO:
        rise = round(13 * ease(t, 0.394, 0.69) - 7 * ease(t, 0.91, 1.411))
        label(layer, (509, 1344 + rise), "WILL IT", 102 * bounce(t, 0.054), CREAM, 11)
        label(layer, (510, 1493 + rise), "FIT?", 165 * bounce(t, 0.76), SUN, 13)
    elif 7.46 <= t < CLICK + 0.621:
        upgrade(layer, t)
    elif split:
        vote(layer, t)
    elif 16 <= t < CHASE:
        status(layer, t, "A", True)
    elif t >= PEEP:
        ending(layer, t)
    for i, (start, end, words) in enumerate(CUES):
        if not start <= t < end or i == 6:
            continue
        size = bounce(t, start) * [98, 73, 112, 92, 81, 76, 101, 110][i]
        col = CREAM if i in (0, 1, 3) else SUN
        if i == 4:
            label(layer, (518, 1354), "WON\N{RIGHT SINGLE QUOTATION MARK}T MAKE", size, col)
            label(layer, (518, 1458), "IT ACROSS?", size, col)
        elif i == 5:
            label(layer, (518, 1364), "THEY BOTH", size, CREAM)
            label(layer, (518, 1461), "FIT BEFORE.", size, SUN)
        elif i == 7:
            status(layer, t, "B!", False)
        else:
            label(layer, (518, 1415), words.upper(), size, col)
    return Image.alpha_composite(shade(split), layer)


@thread_safe
def composite(frame, t):
    frame = film_finish(frame)
    art = overlay(t)
    if art.size != frame.size:
        art = art.resize(frame.size, Image.Resampling.LANCZOS)
    frame.paste(art, (0, 0), art.getchannel("A"))
    return frame
