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
    if t < INTRO:
        # Match the footage used before the click without spoiling the reveal.
        return round((9.5 + 1.09 * t / INTRO) * FPS) / FPS
    return story.scene_time(t - INTRO)


__all__ = ["AUDIO", "DURATION", "FPS", "SIZE", "SOURCES", "composite", "scene", "scene_time"]
