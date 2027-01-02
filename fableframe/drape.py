# SPDX-License-Identifier: Apache-2.0
"""Deterministic motion for the centreline of a loose piece of fabric."""

from math import ceil, isfinite

import numpy as np


class RibbonTrack:
    """A pinned strip under acceleration, damping and bending resistance.

    The first link exits the pin along a guide. Each input row is one
    equally spaced time step, starting at t=0. Positions are in metres,
    accelerations in metres per second squared, and drag in inverse seconds.
    Supply a single guide and acceleration or one per input position.

    Solve once per continuous shot. The result can be sampled in any order
    at arbitrary shutter times. Optional collision spheres have rows
    (x, y, z, radius), either (bodies, 4) or (samples, bodies, 4). Include
    clearance for the fabric width in each radius. These constraints act
    on free particles only, after the two guided points. They approximate
    contact at the simulation rate and do not resolve self-intersection,
    sweep between keys or apply reaction forces to the body.
    """

    def __init__(
        self,
        origins,
        guide,
        *,
        rate,
        length,
        acceleration=(0, 0, -9.81),
        drag=3.0,
        bend=0.35,
        links=20,
        iterations=18,
        settle=1.5,
        spheres=None,
    ):
        from .renderer import _load

        if not all(isfinite(x) and x > 0 for x in (rate, length)):
            raise ValueError("Rate and length must be finite and positive")
        if not all(isfinite(x) and x >= 0 for x in (settle, drag)) or not 0 <= bend <= 1:
            raise ValueError("Need nonnegative drag and settling time and bend in [0, 1]")
        if not all(isinstance(x, int) and 1 <= x <= 2**31 - 2 for x in (links, iterations)):
            raise ValueError("Link and iteration counts must be positive integers")
        p = np.asarray(origins, dtype=float)
        if p.ndim != 2 or p.shape[1] != 3 or not len(p):
            raise ValueError("Expected one or more 3D pin positions")
        if not isfinite(rate * settle) or rate * settle > 2**31 - 1 - len(p):
            raise ValueError("Track is too long")
        warm = ceil(rate * settle)
        keys = np.empty((len(p) + warm, 9), dtype=float)
        keys[warm:, :3] = p
        for offset, values in ((3, guide), (6, acceleration)):
            a = np.asarray(values, dtype=float)
            if a.shape not in ((3,), p.shape):
                raise ValueError("Expected one vector or one per position")
            keys[warm:, offset : offset + 3] = a
        if not np.isfinite(keys[warm:]).all():
            raise ValueError("All ribbon keys must be finite")
        directions = keys[warm:, 3:6]
        scale = np.max(np.abs(directions), axis=1, keepdims=True)
        if np.any(scale == 0):
            raise ValueError("Give each guide a nonzero direction")
        directions /= scale
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        keys[:warm] = keys[warm]
        axes = np.empty((len(keys), links, 3), dtype=float)
        self.step = length / links
        self.rate = rate
        library = _load()
        solve = library.ribbon_motion
        contact = ()
        if spheres is not None:
            obstacles = np.asarray(spheres, dtype=float)
            if obstacles.ndim == 2:
                obstacles = np.broadcast_to(obstacles, (len(p), *obstacles.shape))
            if (
                obstacles.ndim != 3
                or obstacles.shape[0] != len(p)
                or not 1 <= obstacles.shape[1] < 2**31
                or obstacles.shape[2] != 4
                or not np.isfinite(obstacles).all()
                or np.any(obstacles[..., 3] <= 0)
            ):
                raise ValueError(
                    "Expected one or more finite (x, y, z, radius) spheres per key with positive radii"
                )
            bodies = np.empty((len(keys), *obstacles.shape[1:]), dtype=float)
            bodies[warm:] = obstacles
            bodies[:warm] = obstacles[0]
            solve = library.ribbon_contact
            contact = (bodies.ctypes.data, bodies.shape[1])
        status = solve(
            keys.ctypes.data,
            len(keys),
            links,
            self.step,
            1.0 / rate,
            drag,
            bend,
            iterations,
            axes.ctypes.data,
            *contact,
        )
        if status:
            raise RuntimeError("Cannot solve ribbon motion")
        self._axes = axes[warm:]
        self._origins = keys[warm:, :3]

    @property
    def duration(self):
        return (len(self._origins) - 1) / self.rate

    def at(self, t, *, origin=None):
        """Return the (links + 1) x 3 points. Hold outside the track.

        Optionally align the first point with a higher-rate animation of
        the pin, preserving the simulated directions and arc length.
        """
        if not isfinite(t):
            raise ValueError("Expected a finite sample time")
        last = len(self._axes) - 1
        sample = min(last, max(0, t * self.rate))
        i = int(sample)
        j = min(i + 1, last)
        f = sample - i
        if origin is None:
            start = self._origins[i] * (1 - f) + self._origins[j] * f
        else:
            start = np.asarray(origin, dtype=float)
            if start.shape != (3,) or not np.isfinite(start).all():
                raise ValueError("Expected a finite 3D origin")
        a, b = self._axes[i], self._axes[j]
        axes = a + (b - a) * f
        norms = np.linalg.norm(axes, axis=1, keepdims=True)
        axes = np.divide(axes, norms, out=a.copy(), where=norms > 1e-10)
        return start + np.vstack((np.zeros(3), np.cumsum(axes * self.step, axis=0)))
