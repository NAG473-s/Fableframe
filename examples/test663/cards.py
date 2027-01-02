# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Fantasy card art, button layout and cursor choreography in 810 x 1440 design units."""

from functools import lru_cache
from math import cos, radians, sin
from threading import Lock, local

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from fableframe.animation import ease, track

from . import card_art

INK = "#180f26"
IVORY = "#fff8d8"
MINT = "#5affc2"
YELLOW = "#ffdd58"
RED = "#ff415f"
GILT = "#ffe493"
CLICK = 10.655
W, H = 810, 1440


def _open_font(size, mono, italic):
    if mono:
        names = ("DejaVuSansMono-Bold.ttf", "LiberationMono-Bold.ttf")
    elif italic:
        names = (
            "OpenSans-ExtraBoldItalic.ttf",
            "DejaVuSans-BoldOblique.ttf",
            "LiberationSans-BoldItalic.ttf",
        )
    else:
        names = ("OpenSans-ExtraBold.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf")
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    raise FileNotFoundError("Install the Open Sans and DejaVu Sans Mono fonts")


class _Fonts(local):
    def __init__(self):
        # FreeType faces own mutable glyph slots. Retain one cache per worker.
        self.get = lru_cache(maxsize=256)(_open_font)


_fonts = _Fonts()


def font(size, mono=False, italic=False):
    return _fonts.get(size, mono, italic)


def text(
    layer,
    xy,
    message,
    size,
    color=IVORY,
    stroke=0,
    mono=False,
    shadow=True,
    *,
    design=W,
    ink=INK,
    italic=False,
):
    """Align the optical center of a line, including lowercase descenders."""
    draw = ImageDraw.Draw(layer)
    k = layer.width / design
    face = font(round(size * k), mono, italic)
    x, y = (round(value * k) for value in xy)
    bounds = face.getbbox(message, anchor="mm")
    y -= round((bounds[1] + bounds[3]) / 2)
    args = {"font": face, "anchor": "mm", "stroke_fill": ink, "stroke_width": round(k * stroke)}
    if shadow:
        draw.text((x, y + max(2, round(k * size * 0.059))), message, fill=ink, **args)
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


_art_lock = Lock()


def card(heal):
    # lru_cache allows concurrent misses. Render a given enamel relief once
    # even when several frames need the same card on the first beat.
    with _art_lock:
        return _card(heal)


@lru_cache(maxsize=2)
def _card(heal):
    """The second card physically covers the suffix and the target medallion."""
    art = card_art.image(heal)
    if heal:
        text(art, (133, 454), "Heal", 66, "#fbfff2", 3.3, design=540, ink="#063031")
        text(art, (361, 455), "Enemy", 63, "#ffe690", 3.3, design=540, ink="#172336")
    else:
        text(art, (270, 454), "Block", 72, IVORY, 3.8, design=540, ink="#101336")
    return art


@lru_cache(maxsize=2)
def oriented(heal, w, angle, k):
    """Reuse the two visible cards while only their positions change."""
    source = card(heal)
    item = source.resize((w, round(source.height * w / source.width)), Image.Resampling.LANCZOS)
    item = item.rotate(angle, Image.Resampling.BICUBIC, expand=True)
    alpha = item.getchannel("A")
    # Filter only the single-channel mask, with room for the falloff.
    extent = round(54 * k)
    mask = Image.new("L", (item.width + 2 * extent, item.height + 2 * extent))
    mask.paste(alpha, (extent, extent))

    soft = mask.filter(ImageFilter.GaussianBlur(11 * k))
    shadow = Image.new("RGBA", mask.size, "#09051c")
    shadow.putalpha(soft.point([round(i * 0.87) for i in range(256)]))
    return item, mask, extent, shadow


def place(layer, heal, x, y, width, angle, glow=0):
    """Keep shadows below the foil while the cards move and rotate."""
    if width < 1:
        return
    k = layer.width / W
    item, mask, extent, shadow = oriented(heal, round(width * k), angle, k)
    pos = (round(x * k - item.width / 2), round(y * k - item.height / 2))
    corner = (pos[0] - extent, pos[1] - extent)
    layer.alpha_composite(shadow, (corner[0], corner[1] + round(k * 12)))
    if glow:
        for color, sigma, amount in (
            ("#27ffae", 21, min(glow, 1)),
            ("#b5ffbd", 5, min(glow * 0.81, 1)),
        ):
            soft = mask.filter(ImageFilter.GaussianBlur(sigma * k))
            halo = Image.new("RGBA", mask.size, color)
            halo.putalpha(soft.point([round(i * amount) for i in range(256)]))
            layer.alpha_composite(halo, corner)
    layer.alpha_composite(item, pos)


def pointer(layer, x, y, hit, scale=1):
    d = ImageDraw.Draw(layer)
    k = layer.width / W
    x *= k
    y *= k
    if 0 < hit < 1:
        r = (16 + hit * 85) * k
        d.ellipse(
            (x - r, y - r, x + r, y + r), outline="#fffacc", width=max(1, round(k * (1 - hit) * 9))
        )
    v = [(0, 0), (9, 85), (29, 65), (49, 102), (66, 93), (46, 57), (76, 51)]
    for shift, color, w in [(6, "#291528", 12), (0, INK, 9), (0, "white", 1)]:
        polygon = [(x + a * k * scale, y + b * k * scale + shift * k) for a, b in v]
        d.polygon(polygon, color)
        d.line([*polygon, polygon[0]], color, width=max(1, round(k * w * scale)), joint="curve")


def layout(t, teaser=False):
    """Two cards separate completely before changing their draw order."""
    spread = ease(t, CLICK + 0.044, 11.353)
    settle = ease(t, 11.364, 11.84)
    fly = ease(t, 12.76, 13.191)
    arrive = ease(t, 5.62, 6.11)
    hover = ease(t, 8.35, 9.79)
    tap = ease(t, CLICK - 0.11, CLICK) - ease(t, CLICK, CLICK + 0.092)
    lift = (24 * hover - 18 * tap) * (1 - spread)
    compact = 0 if teaser else 1 - ease(t, 9.16, 9.78)
    width = 490 + 35 * int(teaser) - 139 * compact
    y = 1035 + 570 * (1 - arrive) + sin(t * 3) * 4 - 10 * int(teaser) + 84 * compact
    center = 288 + width * 0.054 + 17 * compact
    left = (
        center - 72 * spread + 41 * settle + 30 * fly,
        y - lift - 69 * spread + 13 * settle + 107 * fly + 32 * settle * (1 - fly),
        (width - 72 * spread + 88 * settle) * (1 - fly),
        2 + 7 * spread - 4 * settle + 26 * fly,
    )
    right = (
        center + width * 0.425 + 178 * spread - 54 * settle + 25 * fly,
        y + 8 + 87 * spread + 42 * settle + 531 * fly,
        width - 174 * spread,
        -2 - 11 * spread - 15 * fly,
    )
    return left, right, hover, tap, compact


def shimmer(layer, pose, t, strength):
    """A moving specular glint tracks the visible gold along the Heal button."""
    x, y, width, angle = pose
    k = layer.width / W
    rad = radians(angle)
    dx = (-222 + 137 * (0.5 + 0.5 * sin(5.1 * t))) * width / 540
    dy = 83 * width / 540
    a = x + dx * cos(rad) + dy * sin(rad)
    b = y - dx * sin(rad) + dy * cos(rad)
    r = (14 + 7 * sin(t * 9.38)) * strength * width / 540 * k
    if r > 1:
        d = ImageDraw.Draw(layer)
        star(d, k * a, k * b, 1.3 * r, "#b8ffe5")
        star(d, k * a, k * b, 0.918 * r, "#ffffff")


def deal(layer, t, teaser=False):
    if t <= 5.62:
        return
    left, right, hover, tap, compact = layout(t, teaser)
    highlight = hover * (0.87 + 0.13 * sin(10.47 * t))
    if t < 11.353:
        place(layer, True, *left, glow=highlight)
        shimmer(layer, left, t, hover)
        place(layer, False, *right)
    else:
        place(layer, False, *right)
        place(layer, True, *left, glow=1)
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
            px, py = track(t, (9.45, (214, 1177)), (10.18, (147, 1171)), (10.49, (193, 1175)))
        px = 405 + (px - 405) * (1 - 0.29 * compact)
        # Keep the tip on the enamel below the type while the plate depresses.
        py += 64 * compact + (21 + tap * 18) * (1 - compact)
        pointer(layer, px, py, (t - CLICK) * 3, 1.09 - 0.31 * tap - 0.23 * compact)
