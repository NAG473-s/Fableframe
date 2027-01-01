# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Contact sparks, weapon arcs and a restorative spell cast on the wrong side."""

from dataclasses import replace
from functools import lru_cache
from math import exp, pi, tau

import numpy as np

from fableframe import merge
from fableframe.animation import ease
from fableframe.effects import camera_axes, flight, halos, streaks, trail
from fableframe.geometry import normalize, rgb, transform, xyz

from .duel import BLOCK, COUNTER, duel
from .props import MAUL_FACE, maul, point

MINT = rgb("54ffc4")
GOLD = rgb("ffb039")
ICE = rgb("96ebff")


def glint(camera, p, r, color, level):
    """A small hot core inside two extended, softer crossed rays."""
    elements = [halos(camera, p, r * 1.52, color * level * 1.8, power=3)]
    for j in range(2):
        elements.append(
            halos(
                camera,
                p,
                r * (1 + 0.35 * j),
                color * level * 3.25,
                angle=0.27 + j * pi * 0.5,
                aspect=0.061,
                power=2,
            )
        )
    return merge(elements)


def burst(cam, origin, light, age, *, parry=False, scale=1, seed=154):
    """Ballistic metal chips leave the actual impact. Light follows the flash."""
    pieces = []
    if not -0.016 < age < 0.543:
        return pieces, light
    t = max(0, age + 0.016)
    rng = np.random.default_rng(seed)
    color = ICE if parry else GOLD
    n = 64 if scale > 0.8 else 39
    direction = normalize(np.subtract(cam.eye, origin))
    a, b = camera_axes(cam)
    angle = rng.uniform(-pi, pi, (n, 1))
    upward = rng.uniform(-0.234, 0.538, (n, 1))
    outward = rng.uniform(-0.44, 1.118, (n, 1))
    directions = normalize(a * np.cos(angle) + b * (np.sin(angle) + upward) + direction * outward)
    velocity = directions * rng.uniform(2.84, 10.48, (n, 1)) * scale
    duration = rng.uniform(0.125, 0.526, n)
    start = origin + directions * 0.034 * scale
    ages = np.maximum(0, t - rng.uniform(0, 0.026, n))
    life = np.maximum(0, 1 - ages / duration)
    gravity = np.array([0, 0, -12.63]) * scale
    tips = flight(start, velocity, ages, gravity=gravity, drag=3.128)
    tails = flight(start, velocity, np.maximum(0, ages - 0.032), gravity=gravity, drag=3.128)
    width = rng.uniform(0.006, 0.019, n) * scale * (0.48 + 0.52 * life)
    tint = color if parry else rgb("ff8133")
    bright = tint + (np.ones(3) - tint) * rng.uniform(0.016, 0.365, (n, 1)) ** 2.5
    energy = bright * life[:, None] ** 1.56 * rng.uniform(3.77, 14.4, (n, 1))
    pieces.extend(
        [
            streaks(cam, tails, tips, width, energy),
            halos(cam, tips, width * 1.15, energy * 0.52, power=1),
            halos(cam, tips, width * 3.4, energy * 0.145, power=2),
        ]
    )
    flash = exp(-19 * t) * (1 - ease(t, 0.197, 0.251))
    if flash > 0.001:
        hot = origin + direction * (0.19 * scale)
        pieces.append(glint(cam, hot, 0.54 * scale, color, 6 * flash))
        pieces.append(halos(cam, hot, 0.72 * scale, tint * 1.751 * flash, power=3))
        light = replace(
            light,
            point=tuple(hot),
            point_radius=0.166 * scale,
            point_color=tuple(color * (1.46 * flash * scale**2)),
            bloom=light.bloom + 0.37 * flash,
        )
    return pieces, light


@lru_cache(maxsize=384)
def tool_track(half_frame):
    p = duel(half_frame * 0.5)
    return np.array([p.sword((0, 0, 0.243)), p.sword(), p.hammer((0, 0, 0.61)), p.hammer((0, 0, 1.09))])


def weapon_arc(f, sword, gain):
    # Evaluate actual weapon positions through the swing. Intermediate knots
    # are cached in world coordinates and reprojected by the active camera.
    times = np.linspace(f - (2.72 if sword else 2.036), f, 19)
    path = []
    for frame in times * 2:
        i = int(frame)
        path.append(tool_track(i) * (1 - (frame - i)) + tool_track(i + 1) * (frame - i))
    a, b = np.stack(path)[:, (0, 1) if sword else (2, 3)].transpose(1, 0, 2)
    color = ICE if sword else GOLD
    tip = a * 0.056 + b * 0.944
    return [
        trail(a, b, color, gain, profile=(0, 0.053, 0.12, 0.17, 0.248, 0.42, 0.59, 0)),
        trail(tip, b, color, 1.37 * gain, profile=(0, 0.83, 0.85, 0)),
    ]


def clash(f, camera, light):
    parts = []
    for moment, parry in [(BLOCK, False), (COUNTER, True)]:
        age = (f - moment) / 24
        if -0.016 < age < 0.543:
            bits, light = burst(camera, duel(moment).hammer(), light, age, parry=parry, seed=moment)
            parts.extend(bits)
    for begin, peak, finish, sword, gain in [
        (146, 153.4, 155.61, False, 0.63),
        (170, 178.79, 181.16, True, 1.66),
        (184, 187, 190, False, 0.47),
        (198, 205.56, 213, False, 1.19),
        (210, 215, 220, True, 0.793),
    ]:
        if begin < f < finish:
            level = ease(f, begin, peak) - ease(f, peak, finish)
            parts.extend(weapon_arc(f, sword, gain * level))
    return parts, light


def glance(actor, cam, light, age, strike):
    """A glancing hammer blow just inside the edge of the portrait frame."""
    shield = actor.shield
    target = point(shield, (0.089, -0.166, 0.036))
    if not -0.16 < age < 0.49:
        return [], light
    rim = point(strike, (-0.126, -0.146, 0.069))
    pieces, light = burst(cam, rim, light, age, scale=0.374, seed=29)
    if -0.156 < age < 0.274:
        distance = ((-age / 0.143) if age < 0 else (age / 0.219)) ** 1.37
        m = shield @ transform(rot=(0, -54.0, 0)) @ transform(rot=(0, 0, 180))
        m[:3, 3] = target - m[:3, :3] @ MAUL_FACE + distance * np.array([0.965, -0.557, 0.779])
        pieces.append(maul().moved(m))
    return pieces, light


def orb(cam, light, path, radius, gain):
    end = path[-1]
    strength = np.linspace(0.03, 1, len(path)) ** 1.48 * gain
    pieces = [
        halos(cam, path, radius * np.linspace(0.156, 1, len(path)), MINT * strength[:, None] * 2.33),
        halos(cam, path, radius * 2.34, MINT * strength[:, None] * 0.142, power=3),
        glint(cam, end, radius * 1.98, MINT, gain * 1.181),
    ]
    return pieces, replace(
        light,
        point=tuple(end),
        point_radius=radius * 1.43,
        point_color=tuple(MINT * radius**2 * 5.73 * gain),
    )


def charge(cam, light, t):
    """Light rises from behind the receding Heal card before the hard cut."""
    u = np.linspace(max(t - 0.254, 12.88), t, 31)
    progress = (u - 12.88) / 0.37
    # Unproject from the flask in screen space into the lens frustum.
    # Its outgoing position matches the entering orb on the reverse angle.
    right, up = camera_axes(cam)
    axis = normalize(np.subtract(cam.target, cam.eye))
    z = (cam.focus - 0.281 - progress * 0.29)[:, None]
    x = 0.308 + 0.033 * progress + 0.121 * np.sin(pi * progress)
    y = 0.648 + 0.117 * progress + 0.069 * np.sin(pi * progress)
    path = cam.eye + z * (
        axis + 36 / cam.lens * (right * (x[:, None] - 0.5) * 9 / 16 + up * (0.5 - y[:, None]))
    )
    return orb(cam, light, path, 0.036, ease(t, 12.88, 13.16))


def spell(actor, cam, light, t):
    """The orb lands on the garnet. Two spirals lift green light past the armor."""
    pieces = []
    charm = point(actor.pose.deform_matrix("chest"), (0, -0.824, 1.231))
    if t < 13.93:
        u = np.linspace(min(1, max(0, (t - 13.25) / 0.433 - 0.42)), min(1, (t - 13.25) / 0.433), 29)
        start = np.array([-0.543, -2.61, 0.723])
        path = start + (charm - start) * u[:, None]
        path += xyz(-0.29 * np.sin(tau * u), -0.13 * np.sin(pi * u), 0.48 * np.sin(pi * u))
        pieces, light = orb(cam, light, path, 0.129, 1 - ease(t, 13.668, 13.913))
    t0 = t - 13.634
    if not 0 < t0 < 2.58:
        return pieces, light
    flash = exp(-8 * t0)
    power = ease(t0, 0, 0.521) - ease(t0, 1.05, 2.489)
    if flash > 0.001:
        pieces.append(glint(cam, np.add(charm, [0, -0.1, 0]), 0.869, MINT, flash * 6.82))
    color = rgb("36ffab")
    light = replace(
        light,
        point=tuple(np.add(charm, [0, -0.286, 0.159])),
        point_radius=0.485,
        point_color=tuple(color * (0.791 * flash + 0.63 * power)),
        bloom=0.624 + 0.18 * power,
    )
    for k in (-1, 1):
        u = np.linspace(0, 1, 73)
        angle = t0 * 4.679 + tau * 0.684 * (u - 1) + k * pi * 0.5
        height = 0.232 + 1.029 * t0 - 0.969 * (1 - u)
        radius = 1.206 + 0.119 * np.sin(3 * t0 + 3 * u)
        path = xyz(k * 0.094 + radius * np.cos(angle), radius * np.sin(angle), height)
        width = (0.016 + 0.102 * u) * np.sin(pi * u) ** 0.43
        a = path + xyz(0, 0, width)
        b = path - xyz(0, 0, width)
        hide = 1 - ease(t0, 1.313, 2.15)
        pieces.append(
            trail(a, b, MINT, power * hide * 1.81, profile=(0, 0.083, 0.32, 1.65, 0.43, 0.09, 0))
        )
    # Place crosses in the actual air around Mallow. Those behind him are
    # occluded by his body. Keep his eyes free of foreground sparkles.
    n = 91
    rng = np.random.default_rng(11663)
    elapsed = t0 - rng.uniform(-0.09, 1.613, n)
    life = elapsed / rng.uniform(0.719, 1.053, n)
    angle = rng.uniform(-pi, pi, n) + elapsed * 1.193
    r = rng.uniform(0.718, 1.52, n)
    spots = xyz(
        r * np.cos(angle), r * np.sin(angle) - 0.177, 0.546 + elapsed * rng.uniform(1.17, 2.381, n)
    )
    valid = (life > 0) & (life < 1) & ((abs(spots[:, 0]) > 0.54) | (spots[:, 2] < 1.797))
    active = spots[valid]
    if len(active):
        falloff = 1 - np.interp(abs(active[:, 0]), [0.54, 0.789], [1, 0]) * np.interp(
            active[:, 2], [1.421, 1.797], [0, 1]
        )
        size = np.sin(pi * life[valid]) ** 0.811 * falloff * rng.uniform(0.054, 0.155, n)[valid]
        tilt = 0.177 * np.cos(4.29 * t0 + angle[valid])
        intensity = color * rng.uniform(1.08, 2.795, (n, 1))[valid]
        pieces.append(halos(cam, active, size * 2.06, intensity * 0.213, power=3))
        for a in (0, pi / 2):
            pieces.append(
                halos(cam, active, size, intensity, aspect=0.367, angle=tilt + a, power=1, sides=8)
            )
    return pieces, light


@lru_cache(maxsize=1)
def field():
    """Tiny seed pods drift on a common breeze between the trees."""
    rng = np.random.default_rng(413)
    seeds = np.vstack(
        [
            rng.uniform((-5.1, -3.76, 0), (5.1, 4.86, 5.3), (3060, 3)),
            rng.uniform((-1.53, -1.53, 0.1), (1.53, 2.9, 2.63), (412, 3)),
        ]
    )
    radius = rng.uniform(0.0026, 0.012, len(seeds))
    radius[3060:] *= 0.613
    return seeds, radius, rng.uniform(-pi, pi, (len(seeds), 3)).T


def pollen(cam, t):
    seeds, radius, (phase, a, b) = field()
    wave = np.sin(0.793 * t + 1.047 * seeds[:, 1] + 0.548 * seeds[:, 0])
    p = seeds + xyz(
        0.276 * wave + 0.041 * np.cos(1.71 * t + a),
        0.142 * np.sin(0.46 * t + phase) + 0.079 * wave,
        0.097 * np.cos(1.33 * t + b) - 0.089 * wave,
    )
    axis = normalize(np.subtract(cam.target, cam.eye))
    right, up = camera_axes(cam)
    rel = p - cam.eye
    z = rel @ axis
    scale = np.maximum(0.001, z) * 36 / cam.lens
    x = (rel @ right) / (scale * 9 / 16)
    y = (rel @ up) / scale
    visible = (np.abs(x) < 0.55) & (np.abs(y) < 0.55) & (z > 0.426)
    near = np.interp(z, (0.432, cam.focus * 0.954), (0, 1))
    # Keep glints from crossing the eyes and pulling focus during a close-up.
    edge = np.hypot(x, 2 * (y - 0.089))
    veil = np.maximum(
        np.interp(edge, [0.222, 0.463], [0, 1]), np.interp(z, (cam.focus, cam.focus + 0.76), (0, 1))
    )
    gain = (0.102 + 1.91 * (0.5 + 0.5 * np.sin(t * 2.093 + phase)) ** 3.84) * near**1.5 * veil
    tint = rgb("ffd689") * gain[visible, None]
    return halos(
        cam, p[visible], radius[visible], tint, aspect=0.748, angle=phase[visible] + t, power=1, sides=8
    )
