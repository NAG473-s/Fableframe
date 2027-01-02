# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Local title pass. A warm voice, a gold voice and one short silent teaser."""

from functools import lru_cache
from threading import local

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

from fableframe.animation import ease
from fableframe.finish import film_finish, thread_safe

from .subtitles import CUES

IVORY = "#fff7e2"
GOLD = "#ffda87"
INK = "#0b101e"


def open_face(pt, serif):
    for name in (
        ("DejaVuSerifCondensed-Bold.ttf", "DejaVuSerif-Bold.ttf", "LiberationSerif-Bold.ttf")
        if serif
        else ("OpenSans-Bold.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf")
    ):
        try:
            return ImageFont.truetype(name, pt)
        except OSError:
            pass
    raise FileNotFoundError("Install DejaVu Serif and Open Sans")


class Faces(local):
    def __init__(self):
        self.face = lru_cache(maxsize=81)(open_face)


FONTS = Faces()
WRAP = {
    "we call him the Dullahan.": ("we call him", "the Dullahan."),
    "carrying his own head.": ("carrying", "his own head."),
    "If that black horse stops,": ("If that black horse", "stops,"),
    "My mother always said": ("My mother", "always said"),
    "he was afraid of gold.": ("he was afraid", "of gold."),
    "he caught me on the bridge.": ("he caught me", "on the bridge."),
    "Then my fingers slipped.": ("Then my fingers", "slipped."),
    "But he looked so lonely,": ("But he looked", "so lonely,"),
    "On the third night,": ("On the third night,",),
    "the river took the bridge.": ("the river took", "the bridge."),
    "You could've let me drown.": ("You could've", "let me drown."),
    "You asked my name.": ("You asked", "my name."),
    "in a hundred years.": ("in a hundred years.",),
    "He never did finish mine.": ("He never did", "finish mine."),
}


def cue(t):
    return next((row for row in CUES if row[0] <= t < row[1]), None)


def letter(draw, x, y, text, face, spacing, fill, edge):
    # Centre by advances with the same letter spacing as the measured line.
    widths = [face.getlength(c) for c in text]
    origin = x - 0.5 * (sum(widths) + (len(text) - 1) * spacing)
    for c, w in zip(text, widths, strict=True):
        draw.text(
            (round(origin), round(y)),
            c,
            font=face,
            fill=fill,
            anchor="lm",
            stroke_width=edge,
            stroke_fill=INK,
        )
        origin += w + spacing


@lru_cache(maxsize=12)
def grade(size):
    _, h = size

    def toe(x, channel):
        u = x / 255
        return min(
            255,
            max(0, round(255 * (u + 0.062 * u * (1 - u) * (u - 0.42) * 3.1) + channel * (1 - u) ** 3)),
        )

    table = [toe(x, c) for c in (0, 1.3, 4) for x in range(256)]
    # The falloff is gentle behind the caption and stronger at the very bottom.
    ramp = Image.new("L", (1, h))
    ramp.putdata(
        [round(255 - 53 * ease(i / h, 0.548, 0.921) - 27 * ease(i / h, 0.88, 1)) for i in range(h)]
    )
    tint = ramp.resize(size).convert("RGB")
    return table, tint


def caption(frame, lines, *, color=IVORY, center=0.748, point=0.059, opacity=1, serif=False, spacing=0):
    w, h = frame.size
    k = w / 1080
    size = max(10, round(w * point))
    face = FONTS.face(size, serif)
    while (
        size > 9 and max(face.getlength(line) + len(line) * spacing * w for line in lines) > 0.822 * w
    ):
        size -= 1
        face = FONTS.face(size, serif)
    lead = round(size * 1.175)
    height = min(h, lead * len(lines) + round(w * 0.123))
    y = max(0, min(h - height, round(h * center - height / 2)))
    overlay = Image.new("RGBA", (w, height))
    draw = ImageDraw.Draw(overlay)
    for i, line in enumerate(lines):
        x0 = round(w * 0.486)
        y0 = round((height - lead * (len(lines) - 1)) * 0.5 + lead * i)
        if spacing:
            letter(draw, x0, y0, line, face, spacing * w, color, max(1, round(2.89 * k)))
        else:
            draw.text(
                (x0, y0),
                line,
                font=face,
                anchor="mm",
                fill=color,
                stroke_fill=INK,
                stroke_width=max(1, round(4.41 * k)),
            )
    box = (0, y, w, y + height)
    field = frame.crop(box)
    alpha = overlay.getchannel("A")
    soft = ImageChops.offset(
        alpha.filter(ImageFilter.GaussianBlur(max(1, round(k * 9)))), 0, round(k * 5)
    )
    field.paste((3, 7, 17), (0, 0, w, height), soft)
    field.paste(overlay, (0, 0), alpha)
    if opacity < 1:
        field = Image.blend(frame.crop(box), field, opacity)
    frame.paste(field, box)


def ornament(frame, y, power):
    w, h = frame.size
    overlay = Image.new("RGBA", frame.size)
    d = ImageDraw.Draw(overlay)
    for s in (-1, 1):
        a, b = w * (0.486 + s * 0.034), w * (0.486 + s * 0.248)
        d.line(
            (a, y * h, b, y * h),
            fill=(255, 209, 111, round(213 * power)),
            width=max(1, round(0.0016 * w)),
        )
    for size, delta in ((0.009, 0), (0.004, 0.023), (0.004, -0.023)):
        x = (0.486 + delta) * w
        z = y * h
        r = size * w
        d.polygon(
            [(x - r, z), (x, z - r), (x + r, z), (x, z + r)], fill=(255, 221, 159, round(255 * power))
        )
    frame.paste(overlay, (0, 0), overlay.getchannel("A"))


@thread_safe
def composite(frame, t):
    table, tint = grade(frame.size)
    result = ImageChops.multiply(film_finish(frame).point(table), tint)
    if t < 1.5:
        dim = 1 - ease(t, 1.391, 1.5)
        caption(
            result,
            ["DEATH MISSED."],
            serif=True,
            center=0.639,
            spacing=0.003,
            point=0.0775,
            opacity=dim,
        )
        intensity = dim * ease(t, 0.35, 0.456)
        if intensity > 0.001:
            caption(
                result,
                ["TWICE."],
                serif=True,
                center=0.725,
                spacing=0.0071,
                color=GOLD,
                point=0.134 + 0.017 * (1 - ease(t, 0.417, 0.641)),
                opacity=intensity,
            )
            ornament(result, 0.797, intensity)
    if 2.71 <= t < 5.646:
        show = ease(t, 2.71, 3.126) * (1 - ease(t, 5.193, 5.646))
        caption(
            result,
            ["THE DULLAHAN"],
            point=0.0725,
            spacing=0.0057,
            serif=True,
            color=IVORY,
            center=0.152,
            opacity=show,
        )
        ornament(result, 0.195, show)
    row = cue(t)
    if row:
        start, stop, line, other = row
        opacity = min(ease(t, start - 0.024, start + 0.065), 1 - ease(t, stop - 0.061, stop + 0.028))
        words = WRAP.get(line, (line,))
        size = 0.069 if len(line) <= 10 else 0.0595
        caption(
            result,
            words,
            color=GOLD if other else IVORY,
            point=size,
            opacity=opacity,
            center=0.739 + 0.009 * (1 - ease(t, start, start + 0.11)),
        )
    if t > 89.49:
        result = Image.blend(result, Image.new("RGB", result.size, (4, 9, 17)), ease(t, 89.49, 89.956))
    return result
