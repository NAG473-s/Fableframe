# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Screen graphics timed against story seconds after the cold open."""

from functools import lru_cache
from math import cos, pi, sin

from PIL import Image, ImageDraw

from fableframe.animation import ease
from fableframe.finish import film_finish, thread_safe

from .cards import GILT, INK, IVORY, MINT, RED, YELLOW, H, W, deal, text

INTRO = 1.5
CHECKS = 662


@lru_cache(maxsize=3)
def shade(size):
    """Preserve daylight at the top and the green light of the spell below."""
    gradient = Image.new("RGBA", (1, H))
    gradient.putdata(
        [(12, 6, 27, round(75 * (1 - ease(y, 0, 262)) + 121 * ease(y, 875, 1450))) for y in range(H)]
    )
    return gradient.resize(size, Image.Resampling.BILINEAR)


def opacity(layer, fraction):
    lut = [round(i * fraction) for i in range(256)]
    layer.putalpha(layer.getchannel("A").point(lut))


def rect(k, *bounds):
    return tuple(round(value * k) for value in bounds)


def panel(layer, box, radius, stroke, inner, width=4):
    """Rounded inlay with a narrow metal lining and a recessed lower edge."""
    k = layer.width // W
    x0, y0, x1, y1 = box
    draw = ImageDraw.Draw(layer)
    draw.rounded_rectangle(
        rect(k, x0 - 2, y0 + 1, x1 + 2, y1 + 7),
        k * (radius + 2),
        "#160d21",
        outline="#100b1f",
        width=2 * k,
    )
    draw.rounded_rectangle(rect(k, *box), k * radius, "#21102a", outline=stroke, width=k * width)
    draw.rounded_rectangle(
        rect(k, x0 + 8, y0 + 8, x1 - 8, y1 - 8), k * (radius - 8), "#1b1027", outline=inner, width=k
    )
    return draw


def heart(draw, k, x, y, size):
    points = []
    for j in range(96):
        a = j * pi / 48
        u = 16 * sin(a) ** 3
        v = 13 * cos(a) - 5 * cos(2 * a) - 2 * cos(3 * a) - cos(4 * a)
        points.append(rect(k, x + size * u / 16, y - size * (v + 2) / 16))
    draw.polygon(points, "#fb2146")
    draw.line([*points, points[0]], "#ff9291", width=3 * k, joint="curve")
    draw.ellipse(rect(k, x - 0.71 * size, y - 0.57 * size, x - 0.42 * size, y - 0.32 * size), "#fff5c8")


def health(layer, t):
    k = layer.width // W
    pulse = max(0, sin(t * pi * 2.35)) ** 12
    y = 110
    draw = panel(layer, (273, y - 56, 537, y + 56), 56, "#ff5b63", "#a9524f")
    heart(draw, k, 338, y - 1, 32 + 8 * pulse)
    text(layer, (450, y - 1), "1 HP", 55, "#fff9e6", 2)


def captions(layer, t):
    def phrase(y, words, size, color, start):
        scale = 1 + 0.12 * (1 - ease(t, start, start + 0.16))
        text(layer, (405, y), words, round(size * scale), color, 6.5, italic=True)

    if 2.92 <= t < 3.75:
        phrase(1040, "QUICK,", 100, YELLOW, 2.92)
    if 3.75 <= t < 5.64:
        phrase(1001, "WHICH CARD", 81, IVORY, 3.75)
        if t >= 4.69:
            phrase(1110, "HEALS ME?", 99, YELLOW, 4.69)
    if 16.77 <= t < 19.29:
        phrase(1060, "THANKS,", 99, IVORY, 16.77)
        if t >= 18.115:
            phrase(1178, "BUDDY!", 113, YELLOW, 18.115)


def checks_passed(t):
    return round(CHECKS * (1 - (1 - min(1, max(0, t / 1.76))) ** 1.95))


def suite(layer, t):
    # All checks are drawn individually in the order they finish.
    k = layer.width // W
    bg = Image.new("RGBA", layer.size, (6, 11, 27, 139))
    draw = ImageDraw.Draw(bg)
    text(bg, (405, 191), "AI GAME DEV", 40, IVORY, 1, mono=True)
    draw.line(rect(k, 75, 193, 223, 193), MINT, width=3 * k)
    draw.line(rect(k, 587, 193, 735, 193), MINT, width=3 * k)
    n = checks_passed(t)
    passed = n == CHECKS
    text(bg, (405, 414), str(n), round(253 + 23 * sin(pi * ease(t, 1.66, 1.97))), MINT, 6)
    text(bg, (405, 617), "TESTS PASSED" if passed else "TESTS RUN", 78, IVORY, 5)
    for i in range(CHECKS):
        row, col = divmod(i, 35)
        x, y = 59 + 20 * col, 759 + 23 * row
        if row == 18:
            x += 30
        if i < n:
            color = "#c8ffb7" if n - i < 59 else "#39ed9b"
            draw.line(rect(k, x, y + 5, x + 5, y + 10, x + 13, y), color, width=4 * k, joint="curve")
        else:
            draw.ellipse(rect(k, x + 4, y + 4, x + 8, y + 8), "#9897a8")
    if t < 0.16:
        bg.alpha_composite(
            Image.new("RGBA", bg.size, (181, 255, 234, int(127 * (1 - ease(t, 0, 0.16)))))
        )
    opacity(bg, 1 - ease(t, 2.36, 2.69))
    layer.alpha_composite(bg)


def spell(layer, t):
    k = layer.width // W
    amount = ease(t, 13.62, 15.10)
    hp = 20 + round(80 * amount)
    draw = panel(layer, (122, 67, 688, 182), 53, GILT, "#845646")
    draw.rounded_rectangle(rect(k, 161, 139, 649, 157), 9 * k, fill="#452443")
    draw.rounded_rectangle(
        rect(k, 161, 139, 161 + 488 * hp / 100, 157), 9 * k, fill=MINT if amount > 0.01 else RED
    )
    for x in (283, 405, 527):
        draw.line(rect(k, x, 139, x, 157), INK, width=3 * k)
    text(layer, (240, 106), "BOSS", 39, IVORY)
    text(layer, (508, 107), f"{hp} / 100", 40, MINT if amount > 0.01 else IVORY, mono=True)
    if t >= 14:
        y = 982 - 98 * ease(t, 14, 16.25)
        text(layer, (405, y), "+80 HP", round(106 + 22 * sin(pi * ease(t, 14, 14.29))), MINT, 7)


def verdict(layer, t):
    k = layer.width // W
    pos = 1037 + 85 * (1 - ease(t, 21.24, 21.39))
    draw = panel(layer, (68, pos - 178, 742, pos + 197), 38, "#ff4863", "#823243", 5)
    text(layer, (405, pos - 111), "TEST 663", 60, IVORY, mono=True)
    draw.ellipse(rect(k, 132, pos - 41, 197, pos + 24), fill="#ff3154")
    text(layer, (455, pos - 12), "FAILED", 116, RED)
    draw.line(rect(k, 116, pos + 74, 694, pos + 74), "#76455d", width=3 * k)
    text(layer, (405, pos + 132), "HEALED THE BOSS", 42, IVORY, mono=True)
    opacity(layer, ease(t, 21.21, 21.31))


@thread_safe
def composite(frame, seconds):
    """Keep vector edges and type crisp at delivery resolution."""
    frame = Image.alpha_composite(film_finish(frame).convert("RGBA"), shade(frame.size))
    t = seconds - INTRO
    k = min(3, max(1, (frame.width + W - 1) // W))
    layer = Image.new("RGBA", (k * W, k * H))
    if t < 0:
        lead = seconds / INTRO
        deal(layer, 9.5 + lead * 1.09, True)
        health(layer, seconds)
    elif t < 2.69:
        suite(layer, t)
    elif t < 5.67:
        health(layer, t)
    elif t < 13.25:
        deal(layer, t)
    elif t < 16.25:
        spell(layer, t)
    captions(layer, t)
    if t > 21.21:
        verdict(layer, t)
    if frame.size != layer.size:
        layer = layer.resize(frame.size, Image.Resampling.LANCZOS)
    return Image.alpha_composite(frame, layer).convert("RGB")
