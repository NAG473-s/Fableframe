# SPDX-License-Identifier: Apache-2.0
"""Small, deterministic animation helpers. All time arguments are in seconds."""

import itertools
from bisect import bisect_right
from math import cos, isfinite, pi

import numpy as np


def ease(t, a, b):
    if b <= a:
        raise ValueError("An animation interval must have positive duration")
    x = max(0.0, min(1.0, (t - a) / (b - a)))
    return x * x * (3 - 2 * x)


def track(t, *keys, linear=False):
    """Sample an ordered scalar or vector track. Hold the end poses."""
    if not keys or any(b[0] <= a[0] for a, b in itertools.pairwise(keys)):
        raise ValueError("Provide at least one key with strictly increasing times")
    i = bisect_right(keys, t, key=lambda pair: pair[0])
    if i == 0 or i == len(keys):
        return keys[0 if i == 0 else -1][1]
    a, x = keys[i - 1]
    b, y = keys[i]
    u = (t - a) / (b - a) if linear else ease(t, a, b)
    if np.isscalar(x):
        return x + (y - x) * u
    return tuple(left * (1 - u) + right * u for left, right in zip(x, y, strict=True))


def blink(t, *centers, duration=0.17, closing=0.5, hold=0):
    """Eyelid closure in [0, 1], timed around each first full closure.

    The default cosine is symmetric. Set closing below 0.5 for a quicker
    downstroke and a slower recovery. A hold in seconds is included in the
    total duration. Overlapping blinks take the larger closure.
    """
    if not (isfinite(duration) and 0 <= hold < duration and 0 < closing < 1):
        raise ValueError(
            "Use a positive blink duration, a shorter hold and a closing fraction in (0, 1)"
        )
    if closing != 0.5 or hold:
        down = (duration - hold) * closing
        up = (duration - hold) * (1 - closing)

        def at(c):
            if t < c:
                return ease(t, c - down, c)
            if t <= c + hold:
                return 1.0
            return 1 - ease(t, c + hold, c + hold + up)

        return max((at(c) for c in centers), default=0.0)
    return max(
        (
            0.5 + 0.5 * cos(2 * pi * (t - c) / duration) if abs(t - c) < duration * 0.5 else 0
            for c in centers
        ),
        default=0,
    )


def curve(t, *keys):
    """Shape-preserving cubic motion through scalar or vector keys.

    Adjacent segments share velocity. At a reversal the tangent vanishes,
    preventing overshoot past contact poses and foot plants.
    """
    if not keys or any(b[0] <= a[0] for a, b in itertools.pairwise(keys)):
        raise ValueError("Provide at least one key with strictly increasing times")
    i = bisect_right(keys, t, key=lambda pair: pair[0])
    if i == 0 or i == len(keys):
        return keys[0 if i == 0 else -1][1]
    ta, a = keys[i - 1]
    tb, b = keys[i]
    duration = tb - ta
    u = (t - ta) / duration
    h = u * u * (3 - 2 * u)

    def component(x, y, w=None, z=None):
        def tangent(before, after, d0, d1):
            if before * after <= 0:
                return 0
            return 3 * (d0 + d1) / ((d0 + 2 * d1) / before + (d1 + 2 * d0) / after)

        speed = (y - x) / duration
        m0 = m1 = 0
        if w is not None:
            dt = ta - keys[i - 2][0]
            m0 = tangent((x - w) / dt, speed, dt, duration)
        if z is not None:
            dt = keys[i + 1][0] - tb
            m1 = tangent(speed, (z - y) / dt, duration, dt)
        return x + (y - x) * h + duration * u * (1 - u) * ((1 - u) * m0 - u * m1)

    prev = keys[i - 2][1] if i > 1 else None
    nxt = keys[i + 1][1] if i + 1 < len(keys) else None
    if np.isscalar(a):
        return component(a, b, prev, nxt)
    return tuple(
        component(x, y, None if prev is None else prev[k], None if nxt is None else nxt[k])
        for k, (x, y) in enumerate(zip(a, b, strict=True))
    )
