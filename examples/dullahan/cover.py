# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""The Dullahan. A single portrait exposure with the two performances reblocked."""

from dataclasses import replace

import numpy as np
from PIL import Image, ImageChops

from fableframe import Exposure, merge, orbit
from fableframe.animation import ease
from fableframe.camera import unproject
from fableframe.effects import halos
from fableframe.finish import film_finish, thread_safe
from fableframe.geometry import rgb, transform, xyz

from . import SIZE, nora, rider, titles, weather
from . import SOURCES as FILM_SOURCES

DURATION = 1
FPS = 1
SOURCES = ("__init__.py", *FILM_SOURCES)


def exposure(t):
    return Exposure(20, 0, 24)


def _place(camera, eyes, x, y, depth, scale, heading):
    """Pin each pair of eyes to a ray in the camera gate."""
    goal = unproject(camera, (x * SIZE[0] - 0.5, y * SIZE[1] - 0.5, depth), SIZE)
    return transform(goal, (0, 0, heading), scale) @ transform(-eyes)


def blocking():
    camera = orbit((0, 0.50, 6.45), 2.16, 5.7, -5, lens=49, fstop=18, focus=2.57)
    girl = nora.acting(0.845, (0.50, 0.62, 1.94))
    king = rider.acting(22.07)
    # His hand follows the head. Move them together to separate his crown
    # from the opening in the collar, then turn his eyes towards the gold.
    face = king.face @ transform(rot=(16, -7, -4))
    face[:3, 3] += king.torso[:3, :3] @ np.array((0.075, 0, 0.055))
    king = replace(king, face=face)
    front = _place(camera, girl.eyes, 0.653, 0.544, 2.10, 1.491, 190)
    back = _place(camera, king.eyes, 0.693, 0.207, 4.455, 1.858, -14)
    return camera, girl, front, king, back


def _stage(camera, matrix, assemble, actor, levels, **options):
    # Billboards, sparks and catchlights must see the camera in the original
    # actor space. Transform lights with the actor and preserve inverse-square
    # falloff as the portrait scale changes.
    inv = np.linalg.inv(matrix)
    relative = replace(camera, eye=rider.point(inv, camera.eye), target=rider.point(inv, camera.target))
    mesh, lights = assemble(actor, relative, **options)
    scale = np.linalg.norm(matrix[:3, 0])
    rig = [
        replace(
            lamp,
            position=rider.point(matrix, lamp.position),
            target=rider.point(matrix, lamp.target) if lamp.target is not None else None,
            color=np.array(lamp.color) * (level * scale**2),
            reach=lamp.reach * scale,
            radius=lamp.radius * scale,
        )
        for lamp, level in zip(lights, levels, strict=True)
    ]
    return mesh.moved(matrix), rig


def _ghost_light(camera, collar):
    """Three narrowing trails of cold light spiral above the open gorget."""
    wisps = [
        halos(
            camera, collar + np.array((0, 0, 0.225)), 0.53, rgb("32ffd8") * 0.674, sides=22, aspect=1.5
        ),
        halos(camera, collar, 0.388, rgb("72ffde") * 0.922, sides=22),
    ]
    u = np.linspace(0, 1, 118)
    radius = np.sqrt(1 - u)
    tint = rgb("66fcce") * 0.027 * np.sin(np.pi * u[:, None]) ** 2
    for phase in (0, 0.627, 2.77):
        angle = phase + 7 * u
        path = collar + xyz(
            0.068 * np.sin(angle) * radius + 0.171 * u**2,
            0.081 * np.cos(angle) * radius,
            0.78 * u**0.91,
        )
        wisps.append(halos(camera, path, 0.042 * radius + 0.005, tint, sides=8, aspect=1.5))
    return merge(wisps)


def scene(t):
    camera, girl, front, king, back = blocking()
    traveller, gold = _stage(camera, front, nora.traveller_mesh, girl, (0.548, 1, 0.32, 2.61))
    rider_mesh, green = _stage(camera, back, rider.king, king, (1, 0.52, 1), with_horse=False)
    glow = _ghost_light(camera, rider.point(back, king.collar))
    mesh, camera, light = weather.stage(9.37, camera, [traveller, rider_mesh, glow], [*gold, *green])
    light.key_color *= 0.287
    light.sun_color *= 0.911
    light.sky *= 0.327
    light.clouds *= 0.53
    light.fog = 0.022
    light.mist = 0.007
    light.haze *= 0.222
    light.ambient = 0.13
    light.bloom = 0.405
    light.vignette = 0.38
    return mesh, camera, light


@thread_safe
def composite(frame, t):
    w, h = frame.size
    table, tint = titles.grade(frame.size)
    result = ImageChops.multiply(film_finish(frame).point(table), tint)
    fade = Image.new("L", (1, h))
    fade.putdata([round(218 * ease(j / h, 0.61, 0.838)) for j in range(h)])
    result.paste((4, 9, 16), (0, 0, w, h), fade.resize(frame.size))
    titles.caption(result, ["DEATH MISSED."], serif=True, center=0.704, point=0.085, spacing=0.002)
    titles.caption(
        result, ["TWICE."], serif=True, center=0.784, point=0.166, spacing=0.0071, color=titles.GOLD
    )
    titles.ornament(result, 0.853, 1)
    titles.caption(
        result, ["THE DULLAHAN"], serif=True, center=0.895, point=0.044, spacing=0.009, color="#f7ebd8"
    )
    return result
