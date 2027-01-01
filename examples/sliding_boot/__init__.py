# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""The Sliding Boot. A 1.5-second teaser and a 24-second comparison drill."""

from pathlib import Path

from fableframe import Exposure

from .scene import CUTS, FIRST, FREEZE, HINT, INTRO, OUT, SLOW, scene
from .titles import composite

DURATION = 25.5
SIZE = (1080, 1920)
FPS = 24
AUDIO = Path(__file__).with_name("soundtrack.wav")
SOURCES = (
    "scene.py",
    "motion.py",
    "cast.py",
    "boots.py",
    "yard.py",
    *("../test663/" + p.name for p in sorted((Path(__file__).parent.parent / "test663").glob("*.py"))),
)


def scene_time(t):
    return FREEZE if FREEZE <= t < OUT else t


def exposure(t):
    if FREEZE <= t < OUT:
        return Exposure(18, 0, 14)
    if t < INTRO:
        return Exposure(14, 86, 12)
    if FIRST <= t < HINT:
        u = (t - FIRST) % 3
        if 0.57 < u < 1.38 or 2.36 < u < 2.88:
            return Exposure(16, 87, 12)
        return Exposure(9, 113, 12)
    if SLOW <= t < FREEZE:
        return Exposure(10, 102, 12)
    return Exposure(10, 132, 12)


__all__ = [
    "AUDIO",
    "CUTS",
    "DURATION",
    "FPS",
    "SIZE",
    "SOURCES",
    "composite",
    "exposure",
    "scene",
    "scene_time",
]
