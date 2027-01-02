# SPDX-License-Identifier: Apache-2.0
"""Small, deterministic animation helpers. All time arguments are in seconds."""

import itertools
from bisect import bisect_right
from math import cos, exp, isfinite, pi, sin, sqrt, tau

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


class SpringTrack:
    """Second-order response to a piecewise linear scalar or vector target.

    At rest on the first key. Evaluate any time, including the settling
    motion after the last key. Frequency is undamped cycles per second.
    Damping ranges from zero (free oscillation) to one (critical).
    """

    def __init__(self, *keys, frequency, damping=0.56):
        if not keys or not (isfinite(frequency) and frequency > 0 and 0 <= damping <= 1):
            raise ValueError("Provide keys, a positive frequency and damping in [0, 1]")
        times, values = zip(*keys, strict=True)
        self.times = tuple(map(float, times))
        if not all(map(isfinite, self.times)) or any(b <= a for a, b in itertools.pairwise(self.times)):
            raise ValueError("Spring keys need strictly increasing finite times")
        self.target = np.array(values, dtype=float)
        if self.target.ndim not in (1, 2) or not self.target.size or not np.isfinite(self.target).all():
            raise ValueError("Use finite scalar or equal-sized vector targets")
        self.omega = tau * frequency
        self.decay = damping * self.omega
        self.ringing = self.omega * sqrt(1 - damping * damping)
        self.lag = 2 * damping / self.omega
        self.slopes = np.zeros_like(self.target)
        # Exact boundary state for every change in target velocity. There is
        # no integration step or mutable playhead shared between frame jobs.
        self.states = [(self.target[0], self.target[0] * 0)]
        for i, (start, end) in enumerate(itertools.pairwise(self.times)):
            self.slopes[i] = (self.target[i + 1] - self.target[i]) / (end - start)
            self.states.append(self._advance(i, end - start))

    def _advance(self, i, dt):
        # x'' + 2 decay x' + omega² x = omega² (target + slope * dt).
        # Subtract the steadily moving solution, propagate the homogeneous
        # oscillator, then restore the target and its constant-velocity lag.
        x, v = self.states[i]
        slope = self.slopes[i]
        steady = self.target[i] - slope * self.lag
        dx, dv = x - steady, v - slope
        envelope = exp(-self.decay * dt)
        phase = self.ringing * dt
        c = envelope * cos(phase)
        s = envelope * (sin(phase) / self.ringing if self.ringing else dt)
        return (
            steady + slope * dt + (c + self.decay * s) * dx + s * dv,
            slope + (c - self.decay * s) * dv - self.omega**2 * s * dx,
        )

    def _sample(self, t, index):
        if not isfinite(t):
            raise ValueError("Expected a finite spring time")
        i = bisect_right(self.times, t) - 1
        state = self.states[0] if i < 0 else self._advance(i, t - self.times[i])
        value = state[index]
        return float(value) if self.target.ndim == 1 else tuple(value)

    def at(self, t):
        """Return the spring position."""
        return self._sample(t, 0)

    def velocity(self, t):
        """Return the derivative of the spring position per second."""
        return self._sample(t, 1)
