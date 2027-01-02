# SPDX-License-Identifier: Apache-2.0
"""Linear integration of geometry evaluated at distinct instants during exposure."""

import math
from bisect import bisect_right
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise

import numpy as np
from PIL import Image

from .renderer import _hold, develop, render


@dataclass(frozen=True)
class StackedViews:
    """Render independent cameras in equal-height rows on the same shutter clock.

    Each view is a (mesh, camera, lighting) tuple. Lenses, depth of field,
    shadows and bloom are evaluated inside each row before assembly.
    """

    views: tuple

    def __post_init__(self):
        if not isinstance(self.views, tuple) or len(self.views) < 2:
            raise ValueError("Provide at least two views")
        if any(not isinstance(view, tuple) or len(view) != 3 for view in self.views):
            raise ValueError("Each view needs a mesh, camera and lighting")

    def _rows(self, size):
        width, height = size
        rows = len(self.views)
        if height < rows:
            raise ValueError("Each camera needs at least one row of pixels")
        for i, view in enumerate(self.views):
            top, bottom = i * height // rows, (i + 1) * height // rows
            yield view, top, bottom, (width, bottom - top)

    def hold(self, size, ss, quality, indirect, offsets):
        width, height = size
        result = np.empty((height, width, 3), np.float32)
        for view, top, bottom, row_size in self._rows(size):
            result[top:bottom] = _hold(*view, row_size, ss, quality, indirect, offsets)
        return result

    def sample(self, size, ss, quality, *, indirect, jitter, linear):
        width, height = size
        result = np.empty((height, width, 3), np.float32) if linear else Image.new("RGB", size)
        for view, top, bottom, row_size in self._rows(size):
            pixels = render(
                *view,
                row_size,
                ss,
                quality,
                indirect=indirect,
                jitter=jitter,
                linear=linear,
            )
            if linear:
                result[top:bottom] = pixels
            else:
                result.paste(pixels, (0, top))
        return result


@lru_cache(maxsize=64)
def pixel_pattern(n):
    """Stratify the two spatial projections of an R2 sequence independently.

    Ordered pairs follow shutter time. The same pattern is used in each frame,
    so a completely stationary scene stays still, including subpixel details.
    """

    def axis(step):
        order = sorted(range(n), key=lambda k: (0.5 + (k + 1) * step) % 1)
        offsets = [0.0] * n
        for rank, index in enumerate(order):
            offsets[index] = (rank + 0.5) / n - 0.5
        return offsets

    if n == 4:
        return ((-0.125, -0.375), (0.375, -0.125), (-0.375, 0.125), (0.125, 0.375))
    return tuple(zip(axis(0.7548776662466927), axis(0.5698402909980532), strict=True))


@dataclass(frozen=True)
class Exposure:
    """One film frame. Angle is the open fraction of a 360-degree shutter."""

    samples: int = 1
    shutter: float = 180.0
    indirect: int = 0

    def __post_init__(self):
        if not isinstance(self.samples, int) or not 1 <= self.samples <= 256:
            raise ValueError("Use 1 to 256 shutter samples")
        if not 0 <= self.shutter <= 360:
            raise ValueError("Shutter angle must be between 0 and 360 degrees")
        if not isinstance(self.indirect, int) or not 0 <= self.indirect <= 128:
            raise ValueError("Use 0 to 128 indirect light rays")

    def interval(self, t, fps, duration, cuts=()):
        """Clip the exposure at cuts. A cut belongs to the incoming shot."""
        if self.samples == 1 or self.shutter == 0:
            return t, t
        index = bisect_right(cuts, t)
        previous = cuts[index - 1] if index else 0
        following = cuts[index] if index < len(cuts) else duration
        half = self.shutter / (720 * fps)
        return max(previous, t - half), min(following, t + half)

    def instants(self, t, fps, duration, cuts=()):
        start, end = self.interval(t, fps, duration, cuts)
        for k, jitter in enumerate(pixel_pattern(self.samples)):
            yield start + (end - start) * ((k + 0.5) / self.samples), jitter

    def integrate(self, take, t):
        """Keep only the running RGB sum and the current subframe in memory."""
        samples = [
            (take.render_time(time), (x / take.ss, y / take.ss))
            for time, (x, y) in self.instants(t, take.fps, take.scene.DURATION, take.cuts)
        ]
        first = samples[0][0]
        if len(samples) > 1 and all(moment == first for moment, _ in samples):
            view = take.scene.scene(first)
            settings = (
                take.size,
                take.ss,
                not take.draft,
                self.indirect,
                [offset for _, offset in samples],
            )
            if isinstance(view, StackedViews):
                total = view.hold(*settings)
            else:
                total = _hold(*view, *settings)
            total *= 1 / self.samples
            return develop(total)
        previous_time = None
        total = None
        for moment, jitter in samples:
            if moment != previous_time:
                view = take.scene.scene(moment)
                previous_time = moment
            if isinstance(view, StackedViews):
                pixels = view.sample(
                    take.size,
                    take.ss,
                    not take.draft,
                    indirect=self.indirect,
                    jitter=jitter,
                    linear=self.samples > 1,
                )
            else:
                pixels = render(
                    *view,
                    take.size,
                    take.ss,
                    not take.draft,
                    indirect=self.indirect,
                    jitter=jitter,
                    linear=self.samples > 1,
                )
            if self.samples == 1:
                return pixels
            if total is None:
                total = pixels
            else:
                total += pixels
        total *= 1 / self.samples
        return develop(total)


def shot_boundaries(scene):
    cuts = tuple(getattr(scene, "CUTS", ()))
    if any(not math.isfinite(c) or c < 0 or c > scene.DURATION for c in cuts) or any(
        b <= a for a, b in pairwise(cuts)
    ):
        raise ValueError("Declare increasing camera cuts in output seconds within the film")
    return cuts
