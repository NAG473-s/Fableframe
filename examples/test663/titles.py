# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Readable, time-addressable overlays for the 9:16 short."""

from functools import lru_cache
from math import cos, pi, sin
from random import Random

from PIL import Image, ImageDraw, ImageFilter

from fableframe.animation import ease
from fableframe.finish import film_finish

from .cards import IVORY, MINT, RED, YELLOW, H, W, deal, star, text

INTRO = 1.5


@lru_cache
def shade(top):
    gradient = Image.new("RGBA", (1, H))
    if top:
        gradient.putdata([(11, 6, 25, int(164 * (1 - ease(y, 0, 295)))) for y in range(H)])
    else:
        gradient.putdata([(8, 6, 26, int(201 * ease(y, 655, 1390))) for y in range(H)])
    return gradient.resize((W, H))


def opacity(layer, fraction):
    lut = [round(i * fraction) for i in range(256)]
    layer.putalpha(layer.getchannel("A").point(lut))


def heart(draw, x, y, size):
    points = []
    for j in range(68):
        a = j * pi / 34
        u = 16 * sin(a) ** 3
        v = 13 * cos(a) - 5 * cos(2 * a) - 2 * cos(3 * a) - cos(4 * a)
        points.append((x + size * u / 16, y - size * (v + 2) / 16))
    draw.polygon(points, "#f82649")
    draw.line([*points, points[0]], "#ff8591", width=4, joint="curve")
    draw.ellipse((x - 0.65 * size, y - 0.56 * size, x - 0.42 * size, y - 0.35 * size), "#ffebc5")


def health(layer, t, teaser=False):
    pulse = max(0, sin(t * pi * 2.35)) ** 12
    draw = ImageDraw.Draw(layer)
    y = 154 if teaser else 140
    draw.rounded_rectangle(
        (267, y - 59, 543, y + 59), radius=59, fill="#251429", outline="#ff6360", width=5
    )
    heart(draw, 335, y - 3, 36 + 10 * pulse)
    text(layer, (451, y - 3), "1 HP", 55, "#fff9e6", 2)


def captions(layer, t):
    if 2.92 <= t < 3.75:
        text(layer, (405, 1025), "QUICK,", round(93 + 20 * (1 - ease(t, 2.92, 3.11))), YELLOW, 7)
    if 3.75 <= t < 5.64:
        text(layer, (405, 995), "WHICH CARD", 81, IVORY, 7)
        if t >= 4.69:
            text(layer, (405, 1107), "HEALS ME?", round(98 + 16 * (1 - ease(t, 4.69, 4.88))), YELLOW, 7)
    if 16.77 <= t < 19.29:
        text(layer, (405, 1060), "THANKS,", round(99 + 13 * (1 - ease(t, 16.77, 16.91))), IVORY, 7)
        if t >= 18.115:
            text(
                layer, (405, 1178), "BUDDY!", round(111 + 16 * (1 - ease(t, 18.115, 18.27))), YELLOW, 8
            )


def suite(layer, t):
    # These are 662 individual checks, drawn in order, not a repeating texture.
    bg = Image.new("RGBA", (W, H), (6, 11, 27, 174))
    draw = ImageDraw.Draw(bg)
    text(bg, (405, 191), "AI GAME DEV", 40, IVORY, 0, mono=True)
    draw.line((75, 193, 213, 193), MINT, width=3)
    draw.line((597, 193, 735, 193), MINT, width=3)
    n = round(662 * (1 - (1 - min(1, t / 1.76)) ** 1.95))
    passed = n == 662
    text(bg, (405, 414), str(n), round(253 + 23 * sin(pi * ease(t, 1.66, 1.97))), MINT, 6)
    text(bg, (405, 617), "TESTS PASSED" if passed else "TESTS RUN", 78, IVORY, 5)
    for i in range(662):
        row, col = divmod(i, 35)
        x, y = 59 + 20 * col, 759 + 23 * row
        if row == 18:
            x += 30
        if i < n:
            color = "#ceffbf" if n - i < 59 else "#39ed9b"
            draw.line([(x, y + 5), (x + 5, y + 10), (x + 13, y)], color, width=4, joint="curve")
        else:
            draw.ellipse((x + 4, y + 4, x + 8, y + 8), "#747688")
    if t < 0.16:
        bg.alpha_composite(
            Image.new("RGBA", bg.size, (181, 255, 234, int(144 * (1 - ease(t, 0, 0.16)))))
        )
    opacity(bg, 1 - ease(t, 2.36, 2.69))
    layer.alpha_composite(bg)


@lru_cache
def motes():
    rng = Random(76)
    return [(rng.random(), rng.random(), rng.uniform(0.4, 2.8), rng.uniform(10, 36)) for _ in range(55)]


def dust(layer, t):
    draw = ImageDraw.Draw(layer)
    for i, (u, v, r, speed) in enumerate(motes()):
        x = (W * u + 18 * sin(t * 1.3 + i)) % W
        y = (v * H - speed * t) % H
        if 0.24 * W < x < 0.76 * W and 0.25 * H < y < 0.56 * H:
            continue
        r *= 1 + 0.43 * sin(i + t * 2.3)
        draw.ellipse((x - r, y - r, x + r, y + r), (255, 234, 159, 151))


def spell(layer, t):
    draw = ImageDraw.Draw(layer)
    amount = ease(t, 13.62, 15.10)
    hp = 20 + round(80 * amount)
    # The green energy reaches the chest, then the life bar fills.
    if 12.95 <= t < 14.26:
        u = ease(t, 12.95, 13.82)
        points = []
        fx = Image.new("RGBA", layer.size)
        brush = ImageDraw.Draw(fx)
        for j in range(25):
            a = max(0, u - (24 - j) * 0.015)
            x = 277 + 136 * a + 141 * sin(2 * pi * a)
            y = 1066 - 181 * a
            points.append((x, y))
            r = j * 2 * (1 - ease(t, 13.82, 14.26))
            brush.ellipse((x - r, y - r, x + r, y + r), fill="#53ff95")
        layer.alpha_composite(fx.filter(ImageFilter.GaussianBlur(27)))
        layer.alpha_composite(fx)
        if t < 13.96:
            draw.line(points, "#eaffb8", width=11, joint="curve")
            star(draw, x, y, 76, "#f1ffdd")
    if 13.25 <= t < 16.25:
        draw.rounded_rectangle((114, 94, 696, 199), 50, fill="#1e102b", outline="#ffdd8f", width=5)
        draw.rounded_rectangle((149, 165, 661, 178), 7, fill="#472441")
        draw.rounded_rectangle(
            (149, 165, 149 + 512 * hp / 100, 178), 7, fill=MINT if amount > 0.01 else RED
        )
        text(layer, (242, 128), "BOSS", 39, IVORY)
        text(layer, (504, 129), f"{hp} / 100", 39, MINT if amount > 0.01 else IVORY, mono=True)
        for k, (u, v, r, s) in enumerate(motes()[:38]):
            age = (t - 13.55) - v * 1.42
            if age < 0 or age > 1.17:
                continue
            x = 405 + (u - 0.5) * (365 + 449 * age)
            y = 893 - age * (238 + s * 13)
            if 238 < x < 577 and 421 < y < 786:
                continue
            a = r * 11 * sin(pi * age / 1.17)
            if k % 3:
                for width, color in ((0.8, "#00ac75"), (0.55, "#93ffaf")):
                    draw.line([(x - a, y), (x + a, y)], color, width=max(1, int(a * width)))
                    draw.line([(x, y - a), (x, y + a)], color, width=max(1, int(a * width)))
            else:
                star(draw, x, y, 1.4 * a, "#d4ff80")
        if t >= 14:
            y = 951 - 94 * ease(t, 14, 16.25)
            text(layer, (405, y), "+80 HP", round(106 + 22 * sin(pi * ease(t, 14, 14.29))), MINT, 8)


def verdict(layer, t):
    stamp = Image.new("RGBA", (W, H))
    pos = 1010 + 85 * (1 - ease(t, 21.24, 21.39))
    draw = ImageDraw.Draw(stamp)
    draw.rounded_rectangle((68, pos - 178, 742, pos + 197), 38, "#180e24", outline="#ff4863", width=6)
    text(stamp, (405, pos - 111), "TEST 663", 58, IVORY, mono=True)
    draw.ellipse((132, pos - 33, 197, pos + 32), fill="#ff3154")
    text(stamp, (455, pos - 12), "FAILED", 116, RED)
    draw.line([(116, pos + 82), (694, pos + 82)], "#64445e", width=3)
    text(stamp, (405, pos + 135), "HEALED THE BOSS", 41, IVORY, mono=True)
    opacity(stamp, ease(t, 21.21, 21.31))
    layer.alpha_composite(stamp)


def composite(frame, seconds):
    """Composite the interface in screen space, independent of the render size."""
    frame = film_finish(frame)
    t = seconds - INTRO
    layer = Image.new("RGBA", (W, H))
    layer.alpha_composite(shade(False))
    layer.alpha_composite(shade(True))
    dust(layer, seconds)
    if t < 0:
        lead = seconds / INTRO
        deal(layer, 9.5 + lead * 1.09, True)
        health(layer, seconds, True)
    elif t < 2.69:
        suite(layer, t)
    elif t < 5.67:
        health(layer, t)
    elif t < 13.25:
        deal(layer, t)
    if 12.95 < t < 16.25:
        spell(layer, t)
    captions(layer, t)
    if t > 21.21:
        verdict(layer, t)
    if frame.size != layer.size:
        layer = layer.resize(frame.size, Image.Resampling.LANCZOS)
    return Image.alpha_composite(frame.convert("RGBA"), layer).convert("RGB")
