# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""The replay HUD, a measured hold and complete dialogue in portrait framing."""

from functools import lru_cache
from math import exp, sin

import numpy as np
from PIL import Image, ImageDraw

from examples.test663.cards import text
from fableframe.animation import ease
from fableframe.finish import film_finish, thread_safe

from .scene import BOTH, EYES, FIRST, FREEZE, HINT, INTRO, OUT, SECOND, SLOW

W, H = 1080, 1920
INK = "#180f27"
WARM = "#fff8e6"
YELLOW = "#ffdc57"
GOLD = "#ffca62"
AQUA = "#62edff"
CORAL = "#ff6d57"

CUES = (
    (1.583, 2.50, "Same inputs,"),
    (2.50, 3.50, "two replays."),
    (3.50, 4.50, "Can you spot"),
    (4.50, 5.50, "the sliding boot?"),
    (11.667, 14.208, "A or B?"),
    (14.292, 15.50, "Watch the chalk."),
    (20.417, 21.0, "B!"),
    (21.00, 23.125, "He slid half a boot length."),
)


def label(im, xy, s, size=86, color=WARM, stroke=8):
    text(im, xy, s, size, color, stroke, design=W, italic=True, ink=INK)


def punch(t, start):
    a = max(0, t - start)
    return 1 + 0.106 * sin(24 * a) * exp(-9 * a)


@lru_cache
def crest(second):
    """Double-bevelled escutcheons read at thumbnail scale."""
    im = Image.new("RGBA", (176, 188))
    d = ImageDraw.Draw(im)
    points = np.array(
        [[0, -72], [73, -53], [69, 18], [51, 51], [0, 85], [-51, 51], [-69, 18], [-73, -53]]
    )
    for scale, col, dy in [
        (1.072, INK, 4),
        (1, "#a76632", 0),
        (0.991, "#ffebae", -3),
        (0.931, "#c07c34", 0),
        (0.881, INK, 0),
        (0.85, ("#1749a3", "#a11730")[second], 0),
    ]:
        d.polygon([tuple(p) for p in (points * scale + [88, 86 + dy]).astype(int)], col)
    d.polygon([(29, 44), (88, 27), (88, 151), (48, 126), (32, 97)], ("#246acd", "#c5263d")[second])
    d.line([(30, 83), (31, 48), (88, 29), (145, 48)], fill=("#99e7ff", "#ff8b56")[second], width=3)
    for x in (37, 139):
        d.ellipse((x - 3, 62, x + 3, 68), GOLD)
    text(im, (88, 87), "B" if second else "A", 89, WARM, 5, design=176, ink=INK)
    return im


def badge(layer, second, y, scale=1):
    stamp = crest(second)
    size = round(132 * scale)
    mark = stamp.resize((size, round(size * 188 / 176)), Image.Resampling.LANCZOS)
    layer.alpha_composite(mark, (129 - size // 2, y - mark.height // 2))


def line(d, points, color, width):
    d.line(points, fill=INK, width=width + 7, joint="curve")
    d.line(points, fill=color, width=width, joint="curve")


def controls(layer, t, second):
    """The press and the thrust come from the same clock in both runs."""
    draw = ImageDraw.Draw(layer)
    x, y = 532, 221
    badge(layer, second, 213, 1.26 * punch(t, 0))
    draw.rounded_rectangle(
        (x - 136, y - 54, x + 136, y + 54), radius=52, fill="#180f27e6", outline=GOLD, width=4
    )
    for i, at in enumerate([0.476, 0.781]):
        hold = ease(t, at, at + 0.076) - ease(t, at + 0.514, at + 0.712)
        px = x - 69 + 138 * i
        color = YELLOW if hold > 0.37 else WARM
        if hold > 0.05:
            draw.ellipse((px - 42, y - 42, px + 42, y + 42), ("#1e66bb", "#d53734")[second])
        if i == 0:
            draw.line([(px - 23, y), (px + 19, y)], color, width=11)
            draw.line(
                [(px + 1, y - 20), (px + 22, y), (px + 1, y + 21)], color, width=11, joint="curve"
            )
        else:
            draw.polygon(
                [
                    (px - 16, y + 5),
                    (px + 15, y - 26),
                    (px + 28, y - 28),
                    (px + 26, y - 15),
                    (px - 5, y + 16),
                ],
                color,
            )
            draw.line([(px - 27, y + 26), (px - 10, y + 10)], color, width=8)
            draw.line([(px - 24, y - 1), (px + 1, y + 24)], color, width=9)
    draw.line([(x - 9, y), (x + 9, y)], GOLD, width=4)
    draw.line([(x, y - 9), (x, y + 9)], GOLD, width=4)


def ruler(layer, t):
    """Compare the endpoints of the exposed trace, just below the sole."""
    draw = ImageDraw.Draw(layer)
    s = ease(t, FREEZE, FREEZE + 0.381)
    if s <= 0:
        return
    x0 = 215
    x1 = x0 + round(228 * s)
    y = 1603
    for px in (x0, x1):
        for y1 in range(y - 63, y - 9, 15):
            line(draw, [(px, y1), (px, y1 + 5)], YELLOW, 4)
        line(draw, [(px, y - 14), (px, y + 14)], YELLOW, 6)
    if x1 > x0 + 10:
        line(draw, [(x0, y), (x1, y)], YELLOW, 7)
    if s > 0.98:
        label(layer, (x1 + 139, y), "15 CM", 57, YELLOW, 6)


@lru_cache
def depth(top):
    grad = Image.new("RGBA", (1, H))
    grad.putdata(
        [
            (12, 5, 31, round(75 * (1 - ease(y, 0, 245)) + (72 if top else 35) * ease(y, 1535, 1920)))
            for y in range(H)
        ]
    )
    return grad.resize((W, H))


def overlay(t, *, split_reaction=False):
    layer = Image.new("RGBA", (W, H))
    draw = ImageDraw.Draw(layer)
    if t < INTRO:
        rise = round(7 * ease(t, 0.25, 0.48) - 9 * ease(t, 0.57, 0.98))
        label(layer, (519, 1421 + rise), "SPOT THE", 79, WARM, 8)
        label(layer, (519, 1544 + rise), "BUG!", round(133 * punch(t, 0.491)), YELLOW, 11)
    elif t < FIRST or (split_reaction and t >= OUT):
        if t >= EYES:
            for i, y in enumerate((182, 1105)):
                badge(layer, bool(i), y, 0.872)
    elif t < BOTH:
        controls(layer, (t - FIRST) % 3, t >= SECOND)
    elif t < HINT or SLOW <= t < OUT:
        for i, y in enumerate((175, 1101)):
            scale = 1.148 * punch(t, FREEZE) if i and t >= FREEZE else 1
            badge(layer, bool(i), y, scale)
    if EYES <= t < FIRST or BOTH <= t < HINT or SLOW <= t < OUT or (split_reaction and t >= OUT):
        draw.rectangle((0, 950, W, 970), INK)
        draw.rectangle((0, 957, W, 962), GOLD)
    if SLOW <= t < 20.417:
        draw.rounded_rectangle((346, 904, 734, 1016), radius=49, fill=INK, outline=GOLD, width=5)
        label(layer, (540, 957), "0.2\N{MULTIPLICATION SIGN} SPEED", 58, GOLD, 2)
    if t >= FREEZE and t < OUT:
        ruler(layer, t)
    for index, (start, end, caption) in enumerate(CUES):
        if not start <= t < end:
            continue
        if index == 7:
            label(layer, (520, 912), "HE SLID HALF", 76, WARM, 9)
            label(layer, (520, 1005), "A BOOT LENGTH.", 77, YELLOW, 9)
        else:
            y = [1378, 1378, 956, 956, 956, 1445, 956][index]
            height = [92, 95, 84, 78, 101, 77, 123][index]
            color = [WARM, YELLOW, WARM, YELLOW, YELLOW, YELLOW, YELLOW][index]
            label(layer, (520, y), caption.upper(), round(height * punch(t, start)), color, 9)
    return layer


@thread_safe
def composite(frame, t, *, split_reaction=False):
    frame = film_finish(frame)
    art = Image.alpha_composite(
        depth(t < FIRST or HINT <= t < SLOW), overlay(t, split_reaction=split_reaction)
    )
    if frame.size != (W, H):
        art = art.resize(frame.size, Image.Resampling.LANCZOS)
    frame.paste(art, (0, 0), art.getchannel("A"))
    return frame
