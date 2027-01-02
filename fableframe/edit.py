# SPDX-License-Identifier: Apache-2.0
"""Frame-accurate edit decisions. Display indices always refer to the untrimmed scene."""

import math
from bisect import bisect_right
from dataclasses import dataclass
from itertools import accumulate


@dataclass(frozen=True)
class FrameRange:
    """A zero-based, half-open interval of output frames."""

    first: int
    stop: int

    def __post_init__(self):
        if type(self.first) is not int or type(self.stop) is not int or not 0 <= self.first < self.stop:
            raise ValueError("Expected 0 <= first < stop in whole output frames")

    @classmethod
    def shot(cls, take, number):
        """One-based shot number, ignoring empty boundary markers."""
        if type(number) is not int or number < 1:
            raise ValueError("Shot numbers start at 1")
        edges = (0, *(t for t in take.cuts if 0 < t < take.scene.DURATION), take.scene.DURATION)
        if number >= len(edges):
            raise ValueError(f"Choose a shot from 1 to {len(edges) - 1}")

        # Use the same comparison as the shutter. A time on a cut belongs
        # to the next shot, including times that are not integer frame indices.
        def first_at(t):
            low, high = 0, take.count
            while low < high:
                mid = (low + high) // 2
                if take.at(mid) < t:
                    low = mid + 1
                else:
                    high = mid
            return low

        return cls(first_at(edges[number - 1]), first_at(edges[number]))

    def indices(self, take):
        if self.stop > take.count:
            raise ValueError(f"End of range is past frame count {take.count}")
        return range(self.first, self.stop)


@dataclass(frozen=True)
class Shot:
    """A named cut. Source time is in seconds. Use zero rate for a frozen pose."""

    name: str
    duration: float
    source: float = 0
    rate: float = 1

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Give each shot a name")
        if not all(map(math.isfinite, (self.duration, self.source, self.rate))) or self.duration <= 0:
            raise ValueError("A shot needs finite times and a positive duration")
        end = self.source + self.rate * self.duration
        if not math.isfinite(end) or min(self.source, end) < 0:
            raise ValueError("A shot needs finite, non-negative source times")


@dataclass(frozen=True)
class Cue:
    """The selected shot, local edit clock and retimed source clock."""

    shot: Shot
    local: float
    source: float


class Timeline:
    """An ordered cut list that can be sampled out of order by independent workers."""

    def __init__(self, *shots):
        if not shots or any(not isinstance(shot, Shot) for shot in shots):
            raise ValueError("Provide at least one Shot")
        if len({s.name for s in shots}) != len(shots):
            raise ValueError("Shot names must be unique")
        self.shots = shots
        ends = tuple(accumulate(s.duration for s in shots))
        self.cuts, self.duration = ends[:-1], ends[-1]
        if not math.isfinite(self.duration) or any(
            t >= u for t, u in zip(self.cuts, ends[1:], strict=True)
        ):
            raise ValueError("The shot durations exceed timeline precision")

    def at(self, t):
        if not math.isfinite(t) or not 0 <= t < self.duration:
            raise ValueError("Time outside the edit")
        index = bisect_right(self.cuts, t)
        shot = self.shots[index]
        local = t - (self.cuts[index - 1] if index else 0)
        return Cue(shot, local, max(0.0, shot.source + local * shot.rate))
