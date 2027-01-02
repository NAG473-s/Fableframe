# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""The Firefly. A silent character and lighting study in five shots."""

import numpy as np

from fableframe import CameraTrack, Exposure, Lamp, Lighting, Shot, Timeline, merge, orbit, pull_focus
from fableframe.animation import ease
from fableframe.finish import film_finish, thread_safe

from .costume import traveller
from .firelight import lantern, sparks
from .garden import garden
from .performance import performance

FPS = 24
SIZE = (1080, 1920)
SOURCES = ("costume.py", "hands.py", "portrait.py", "performance.py", "firelight.py", "garden.py")
EDIT = Timeline(
    Shot("The path", 1.75, 0),
    Shot("Invitation", 1.625, 1.75),
    Shot("Touchdown", 1.375, 3.375),
    Shot("A smile", 1.5, 4.75),
    Shot("Into the trees", 1.25, 6.25),
)
CUTS, DURATION = EDIT.cuts, EDIT.duration

# Frame the action on the path, allowing the actor to walk into a tighter
# shot. These keys are independent of the vertical bob of her gait.
WIDE = CameraTrack(
    (0.0, orbit((-0.075, 1.58, 0.88), 2.39, -5, 4, lens=44, fstop=2.2)),
    (0.9, orbit((0.178, 0.76, 0.93), 2.27, -5, 3, lens=44, fstop=2.2)),
    (1.75, orbit((0.214, 0.09, 1.10), 2.00, -8, 1, lens=45, fstop=2.5)),
)
INVITATION = CameraTrack(
    (1.75, orbit((0.214, -0.13, 1.293), 1.482, -9, 5, lens=58, fstop=2.9)),
    (2.53, orbit((0.171, -0.202, 1.291), 1.352, -16, 4, lens=61, fstop=2.9)),
    (3.375, orbit((0.105, -0.249, 1.314), 1.121, -21, 3, lens=64, fstop=3.6)),
)
MACRO = CameraTrack(
    (3.375, orbit((0.207, -0.442, 1.39), 0.483, -38, 3, lens=56, fstop=6.3)),
    (3.818, orbit((0.222, -0.44, 1.352), 0.375, -33, 6, lens=57, fstop=6.3)),
    (4.38, orbit((0.159, -0.44, 1.247), 0.251, -26, 13, lens=57, fstop=6.3)),
    (4.75, orbit((0.15, -0.429, 1.266), 0.257, -21, 16, lens=57, fstop=6.3)),
)
SMILE = CameraTrack(
    (4.75, orbit((0.073, -0.243, 1.332), 0.867, -18, 10, lens=66, fstop=3.3)),
    (5.67, orbit((0.067, -0.235, 1.356), 0.836, -11.2, 11, lens=66, fstop=3.7)),
    (6.25, orbit((0.179, -0.218, 1.41), 1.139, -13.6, 2, lens=62, fstop=4.9)),
)
FAREWELL = CameraTrack(
    (6.25, orbit((0.107, -0.13, 1.33), 1.60, -8, 1, lens=40, fstop=2.4)),
    (6.76, orbit((0.054, -0.14, 1.435), 1.589, -10, 5, lens=42, fstop=2.3)),
    (7.5, orbit((0.021, -0.08, 1.773), 1.639, -13, 14, lens=48, fstop=2.2)),
)
CAMERAS = dict(zip(EDIT.shots, (WIDE, INVITATION, MACRO, SMILE, FAREWELL), strict=True))


def camera_at(t, acting):
    track = CAMERAS[EDIT.at(t).shot]
    camera = track.at(t)
    if track is WIDE:
        return pull_focus(camera, acting.bug, acting.eyes, ease(t, 0.045, 0.43))
    if track is MACRO:
        return pull_focus(camera, acting.bug)
    if track is SMILE:
        return pull_focus(camera, acting.bug, acting.eyes, ease(t, 4.76, 5.25))
    if track is FAREWELL:
        return pull_focus(camera, acting.eyes, acting.bug, 0.41 * ease(t, 6.84, 7.46))
    return pull_focus(camera, acting.eyes)


def scene(t):
    actor = performance(t)
    camera = camera_at(t, actor)
    beetle, glow, footprints = lantern(actor, t, camera)
    environment, lamps = garden(t, camera)
    edge = Lamp(
        (1.13, 1.98, 2.1),
        (8.99, 3.717, 1.417),
        0.197,
        reach=4.5,
        target=(0, 0.347, 1.43),
        beam=55,
        feather=0.47,
    )
    # A cool card on the shadow side keeps a little colour in the face.
    # Feather both sources towards the collar so the beetle still lights
    # the hand, and ride the rig through camera cuts without a lighting pop.
    anchor = actor.eyes
    card = Lamp(
        np.add(anchor, (-0.762, -0.911, 0.253)),
        (0.143, 0.259, 0.487),
        0.345,
        reach=1.98,
        target=anchor,
        beam=46,
        feather=0.56,
    )
    hair_light = Lamp(
        np.add(anchor, (-0.635, 0.64, 0.22)),
        (0.867, 1.03, 1.83),
        0.099,
        reach=1.83,
        target=anchor,
        beam=39,
        feather=0.48,
    )
    light = Lighting(
        sky=(0.026, 0.075, 0.223),
        haze=(0.033, 0.081, 0.147),
        key=(0.654, -0.689, 0.693),
        key_radius=0.177,
        sun=(1.03, 0.47, 0.535),
        key_color=(1.894, 1.506, 1.392),
        sun_color=(4.292, 1.777, 0.833),
        exposure=0.842,
        ambient=0.32,
        bounce=1.073,
        bloom=0.289,
        fog=0.052,
        mist=0.018,
        subsurface=0.0019,
        clouds=0.043,
        lamps=(glow, edge, card, hair_light, *lamps),
    )
    mesh = merge([environment, traveller(actor, t, footprints), beetle, sparks(t, camera)])
    return mesh, camera, light


def exposure(t):
    if CAMERAS[EDIT.at(t).shot] is MACRO:
        return Exposure(12, 104, 14)
    return Exposure(10, 120, 12)


@thread_safe
def composite(frame, t):
    return film_finish(frame)
