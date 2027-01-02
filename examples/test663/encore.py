# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Another performance of Test 663. The characters and props share one clock."""

from dataclasses import replace
from functools import lru_cache

import numpy as np

from examples import sparring
from examples.sliding_boot.players import model
from examples.sliding_boot.silk import silk, tails
from examples.sparring.king import royal
from fableframe import Camera, Exposure, Lamp, merge, pull_focus
from fableframe.animation import curve

from . import AUDIO, CUTS, DURATION, FPS, SIZE, composite, fx, scene_time, story
from .closeups import block, impact, take
from .duel import arena_camera
from .garden import courtyard
from .gratitude import PUPIL as KING_PUPIL
from .gratitude import thanks
from .grove import foliage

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
SOURCES = (
    "__init__.py",
    *story.SOURCES,
    "duel.py",
    "../sliding_boot/players.py",
    "../sliding_boot/silk.py",
    "../sliding_boot/cast.py",
    "../sliding_boot/boots.py",
    "../sliding_boot/motion.py",
    "../firefly/portrait.py",
    "../sparring/grip.py",
    "../sparring/king.py",
    "../sparring/__init__.py",
)
_KNIGHT = ("closeups.py", "camera.py", "cards.py", "../sparring/performance.py")
_DUEL = ("../sparring/footwork.py", "../sparring/acting.py", "../sparring/performance.py")
_KING = ("gratitude.py", "reward.py", "../sparring/acting.py")
SHOT_SOURCES = (
    (*_KNIGHT, "teaser.py"),
    _DUEL,
    (*_KNIGHT, "opening.py"),
    _DUEL,
    _DUEL,
    (*_KNIGHT, "choice.py"),
    _KING,
    _KING,
    (*_KNIGHT, "reaction.py"),
)


def dialogue(eyes, boss=False, heal=0):
    scale = 2.41 if boss else 1

    def lamp(offset, color, radius):
        at = eyes + scale * np.array(offset)
        return Lamp(
            at, np.multiply(color, scale**2), radius * scale, target=eyes, beam=54, reach=2.19 * scale
        )

    # Brin has a narrower nose and much smaller features. Use a shorter
    # diffusion distance and a raking warm light to hold the cheek planes.
    if not boss:
        return replace(
            story.outdoor(),
            key=(-0.83, -0.461, 0.442),
            key_color=(1.68, 1.353, 1.172),
            ambient=0.485,
            subsurface=0.00206,
            sun=(-0.81, 0.549, 0.452),
            sun_color=(4.575, 2.638, 1.12),
            key_radius=0.157,
            fog=0.011,
            bloom=0.169,
            exposure=0.706,
            lamps=(
                lamp((-0.603, -0.461, 0.351), (0.764, 0.453, 0.38), 0.186),
                lamp((0.574, -0.474, 0.096), (0.162, 0.218, 0.348), 0.237),
                lamp((0.324, 0.517, 0.312), (0.836, 0.416, 0.216), 0.145),
            ),
        )
    return replace(
        story.outdoor(heal),
        key=(-0.704, -0.764, 0.53),
        key_color=(1.174, 0.974, 0.811),
        sun=(-0.511, 0.88, 0.599),
        sun_color=(4.008, 2.284, 1.158),
        ambient=0.701,
        subsurface=0.0036,
        fog=0.0151,
        exposure=0.744,
        bloom=0.24,
        lamps=(
            lamp((-0.42, -0.707, 0.31), (0.568, 0.373, 0.319), 0.186),
            lamp((0.574, -0.474, 0.096), (0.214, 0.309, 0.472), 0.237),
            lamp((0.324, 0.517, 0.312), (0.836, 0.416, 0.216), 0.145),
        ),
    )


def action_camera(t, pair):
    if t < 2.25:
        # A reverse angle behind the grid. The first shield block lands
        # at 0.63 s. Draw the sparks and dust in this camera's basis.
        return Camera((2.61 - 1.42 * t, -4.75, 2.21), (0, 0, 1.389), 45, 5.19, 0.682, -2 * t)
    f = t * FPS
    cam = arena_camera(f)
    h, _ = sparring.marks(pair)
    if f < 196:
        # Leave space for the overlapping cards, the two faces and crown.
        dx = curve(
            f, (136, 0.057), (153, -0.099), (166, -0.077), (183, 0.046), (187, 0.087), (196, -0.177)
        )
        target = np.add(cam.target, (dx, 0, -0.074))
        return replace(cam, target=target, lens=cam.lens * 0.956, fstop=1.39)
    return pull_focus(replace(cam, fstop=1.79, target=np.add(cam.target, (-0.103, 0, -0.073))), h)


def duel(t):
    f = 138.5 + t * 24.65 if t < 2.25 else t * FPS
    pair = sparring.partners(f)
    return sparring.stage(f, pair, action_camera(t, pair), sparring.light(pair, portrait=False))


@lru_cache(maxsize=4)
def close_trails(start, end):
    # The knot follows the same body as the close-up. Stop on this
    # side of a cut so an incoming pose cannot kick the scarf sideways.
    def performance(age, second):
        return take(min(start + age, np.nextafter(end, start)))[0]

    return tails(performance, False, end - start)


def scarf(knight, t):
    for start, end in ((-1.5, 0), (2.25, 136 / FPS), (9.5, 13.25), (478 / FPS, 24)):
        if t < end or end == 24:
            return silk(knight, t - start, close_trails(start, end))


def scene(t):
    if 0 <= t < 2.25 or 136 / 24 <= t < 9.5:
        return duel(t)
    pieces = []
    if 13.25 <= t < 478 / 24:
        king, cam, heal = thanks(t)
        lights = dialogue(king.pose.point("head", (0, -0.625, 0)), True, heal)
        cast = royal(king, pupil=KING_PUPIL.at(t))
        pieces, lights = fx.spell(king, cam, lights, t)
    else:
        knight, cam = take(t)
        lights = dialogue(knight.eyes)
        cast = model(knight, t, tails=scarf(knight, t))
        if t < 0 or 9.5 <= t < 13.25:
            moment = impact(t)
            pieces, lights = block(knight, cam, lights, t, moment)
        if 12.88 <= t < 13.25:
            spell, lights = fx.charge(cam, lights, t)
            pieces.extend(spell)
    return (
        merge(
            [cast, courtyard(663), foliage(663, t), sparring.festival(t), fx.pollen(cam, t), *pieces]
        ),
        cam,
        lights,
    )


def exposure(seconds):
    t = scene_time(seconds)
    if -0.151 < t + 1.282 < 0.317 or -0.151 < t - 10.191 < 0.317 or t > 23.65:
        return Exposure(18, 96, 12)
    if 136 / 24 <= t < 9.5:
        return Exposure(16, 87, 12)
    if 10.501 <= t <= 11.82 or 13.25 <= t < 14.42 or 16.37 <= t < 19.3:
        return Exposure(14, 111, 12)
    return Exposure(10, 114, 12)
