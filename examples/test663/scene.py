# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Test 663. Camera, action and lighting cues use seconds after the cold open."""

from functools import lru_cache

from fableframe import Camera, Lighting, merge

from . import fx
from .cast import character
from .choice import choice
from .duel import arena_camera, duel
from .garden import courtyard, decorations
from .grove import foliage
from .opening import opening
from .reaction import reaction
from .reward import reward
from .teaser import teaser

DURATION = 24
FPS = 24
SIZE = (1080, 1920)
CUTS = (0, 2.25, 136 / 24, 196 / 24, 9.5, 13.25, 16.25, 478 / 24)
SEED = 663


def outdoor(heal=0):
    return Lighting(
        key=(-0.53, -0.931, 0.55),
        sun=(0.85, 0.59, 0.395),
        key_color=(1.45 - 0.36 * heal, 1.10 + 0.34 * heal, 0.834 + 0.16 * heal),
        sun_color=(4.8, 2.52 + heal, 0.84),
        sky=(0.12, 0.53, 0.9),
        haze=(0.64, 0.72, 0.95),
        fog=0.017,
        exposure=0.67 + 0.10 * heal,
        bloom=0.58,
        ambient=0.886,
        key_radius=0.384,
        sun_radius=0.053,
        subsurface=0.0059,
        bounce=1.14,
        clouds=0.82,
        mist=0.009,
        vignette=0.127,
    )


@lru_cache(maxsize=2)
def strike_pose(tease):
    """Anchor a burst at impact, independent of the following recoil."""
    actor, _ = teaser(-1.282) if tease else choice(10.191)
    return actor.shield


def scene(t):
    actor = None
    effects = []
    light = outdoor()
    if t < 0:
        actor, cam = teaser(t)
        effects, light = fx.glance(actor, cam, light, t + 1.282, strike_pose(True))
    elif t < 2.25:
        # A reverse angle on the duel behind the running test grid.
        f = 138.5 + t * 24.65
        cast = duel(f).meshes()
        cam = Camera((2.61 - 1.42 * t, -4.75, 2.21), (0, 0, 1.389), 45, 5.19, 0.682, -2 * t)
        effects, light = fx.clash(f, cam, light)
    elif t < 136 / 24:
        actor, cam = opening(t)
    elif t < 9.5:
        f = t * FPS
        cast = duel(f).meshes()
        cam = arena_camera(f)
        effects, light = fx.clash(f, cam, light)
    elif t < 13.25:
        actor, cam = choice(t)
        effects, light = fx.glance(actor, cam, light, t - 10.191, strike_pose(False))
        if t >= 12.88:
            effects, light = fx.charge(cam, light, t)
    elif t < 478 / 24:
        actor, cam, heal = reward(t)
        effects, light = fx.spell(actor, cam, outdoor(heal), t)
    else:
        actor, cam = reaction(t)
    if actor is not None:
        cast = character(actor)
    world = merge(
        [cast, courtyard(SEED), foliage(SEED, t), decorations(t), fx.pollen(cam, t), *effects]
    )
    return world, cam, light


SOURCES = (
    "scene.py",
    "fx.py",
    "brin.py",
    "faces.py",
    "features.py",
    "hair.py",
    "cast.py",
    "garden.py",
    "grove.py",
    "actors.py",
    "props.py",
    "wardrobe.py",
)

# Each row matches one interval between cuts, in output order. The reverse
# angle, wide shot and dodge all draw their poses from the same duel.
SHOT_SOURCES = (
    ("teaser.py", "camera.py"),
    ("duel.py",),
    ("opening.py", "camera.py"),
    ("duel.py",),
    ("duel.py",),
    ("choice.py", "camera.py"),
    ("reward.py",),
    ("reward.py",),
    ("reaction.py", "camera.py"),
)
