# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""The Bridge Upgrade. A 36-frame cold open and a 22-second game puzzle."""

from pathlib import Path

from fableframe import Exposure

from .scene import CATCH_UP, CUTS, INTRO, REACT, scene
from .titles import composite

DURATION = 23.5
SIZE = (1080, 1920)
FPS = 24
AUDIO = Path(__file__).with_name("soundtrack.wav")
SOURCES = (
    "scene.py",
    "joinery.py",
    "brook.py",
    "stonework.py",
    "ponies.py",
    "wagons.py",
    "magic.py",
    "garden.py",
)


def exposure(t):
    if CATCH_UP <= t < REACT:
        return Exposure(15, 102, 12)
    if t < INTRO:
        return Exposure(12, 89, 12)
    return Exposure(10, 124, 12)


__all__ = ["AUDIO", "CUTS", "DURATION", "FPS", "SIZE", "SOURCES", "composite", "exposure", "scene"]
