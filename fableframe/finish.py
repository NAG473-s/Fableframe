# SPDX-License-Identifier: Apache-2.0
"""Final lens response for rendered animation, before titles and HUD."""

from PIL import Image, ImageChops, ImageFilter


def thread_safe(composite):
    """Allow a reentrant compositor to share an interpreter on fully cached takes.

    The callback receives a private image. It must not depend on frame order or
    mutate shared state without synchronizing it.
    """
    composite.__fableframe_thread_safe__ = True
    return composite


def film_finish(frame):
    """Suppress high-contrast subpixel shimmer while keeping broad gradients crisp."""
    luma = frame.convert("L")
    average = luma.filter(ImageFilter.GaussianBlur(1.0))
    detail = ImageChops.difference(luma, average)
    mask = detail.point([min(240, max(0, i - 2) * 11) for i in range(256)])
    mask = mask.filter(ImageFilter.GaussianBlur(0.52))
    soft = frame.filter(ImageFilter.GaussianBlur(0.81))
    frame = Image.composite(soft, frame, mask)

    # Spread only the brightest highlights. A small working image keeps the
    # halation radius proportional to the gate, including at draft resolutions.
    w, h = frame.size
    small = frame.resize((max(1, w // 8), max(1, h // 8)), Image.Resampling.BOX)
    halo = small.point([max(0, i - 168) for i in range(256)] * 3)
    halo = halo.filter(ImageFilter.GaussianBlur(max(w, h) / 520))
    glow = halo.resize(frame.size, Image.Resampling.BILINEAR)
    return Image.blend(frame, ImageChops.screen(frame, glow), 0.36)
