# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Test 663 — a 1.5 second cold open followed by the full 24 second scene."""

from pathlib import Path

from . import scene as story
from .titles import INTRO, composite

DURATION = INTRO + story.DURATION
SIZE = (810, 1440)
FPS = story.FPS
SOURCES = story.SOURCES
AUDIO = Path(__file__).with_name("soundtrack.flac")
scene = story.scene


def scene_time(t):
    return t - INTRO


__all__ = ["AUDIO", "DURATION", "FPS", "SIZE", "SOURCES", "composite", "scene", "scene_time"]
