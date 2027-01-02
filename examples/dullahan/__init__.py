# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""The Dullahan. A gold coin, three encounters and the name he never finished."""

from pathlib import Path

from fableframe import Exposure

from .beats import DURATION, FPS, INTRO
from .shots import CUTS, REEL, scene, shot_at
from .titles import composite

__all__ = (
    "AUDIO",
    "CUTS",
    "DURATION",
    "FPS",
    "INTRO",
    "REEL",
    "SIZE",
    "SOURCES",
    "composite",
    "exposure",
    "scene",
)
SIZE = (1080, 1920)
AUDIO = Path(__file__).with_name("soundtrack.wav")
SOURCES = (
    "beats.py",
    "shots.py",
    "nora.py",
    "eamon.py",
    "rider.py",
    "mare.py",
    "speech.py",
    "moor.py",
    "ford.py",
    "weather.py",
    "guinea.py",
    "../firefly/performance.py",
    "../firefly/portrait.py",
    "../firefly/hands.py",
    "../firefly/costume.py",
    "../hay_bridge/ponies.py",
    "../hay_bridge/joinery.py",
)


def exposure(t):
    mark = shot_at(t)[0].mark
    if mark in ("collapse", "fall", "splash", "hand", "grasp", "grip", "rescue", "foot", "track"):
        return Exposure(14, 107, 12)
    if mark in ("coin", "flood", "recoil", "riding", "pair", "crossing", "departure"):
        return Exposure(12, 104, 12)
    return Exposure(10, 95, 12)
