"""Small, deterministic animation helpers. All time arguments are in seconds."""

import itertools
from bisect import bisect_right
from math import cos, pi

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


def blink(t, *centers, duration=0.17):
    return max(
        (
            0.5 + 0.5 * cos(2 * pi * (t - c) / duration) if abs(t - c) < duration * 0.5 else 0
            for c in centers
        ),
        default=0,
    )
