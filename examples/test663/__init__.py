# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Test 663 — a 1.5 second cold open followed by the full 24 second scene."""

from pathlib import Path

from fableframe import Exposure

from . import scene as story
from .titles import INTRO, composite

DURATION = INTRO + story.DURATION
SIZE = story.SIZE
CUTS = tuple(INTRO + cut for cut in story.CUTS)
FPS = story.FPS
SOURCES = story.SOURCES
SHOT_SOURCES = story.SHOT_SOURCES
AUDIO = Path(__file__).with_name("soundtrack.wav")
scene = story.scene


def scene_time(t):
    return t - INTRO


def exposure(seconds):
    """Shorter shutter for weapon swings, longer exposures for dialogue."""
    t = scene_time(seconds)
    if -1.45 <= t <= -1.024 or 10.04 <= t <= 10.51 or t >= 23.62:
        return Exposure(20, 92, 12)
    if 0 <= t < 2.25:
        return Exposure(10, 115, 10)
    if 5.22 <= t < 196 / 24:
        return Exposure(20, 104, 12)
    if 196 / 24 <= t < 9.5:
        return Exposure(32, 78, 12)
    if 11.31 <= t <= 11.91 or 13.25 <= t <= 14.37 or 16.44 <= t <= 19.55:
        return Exposure(14, 122, 12)
    return Exposure(10, 137, 12)


__all__ = [
    "AUDIO",
    "CUTS",
    "DURATION",
    "FPS",
    "SHOT_SOURCES",
    "SIZE",
    "SOURCES",
    "composite",
    "exposure",
    "scene",
    "scene_time",
]
