# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Éamon. Fallen king of the west road. A silver beard and a crown of thorns."""

from functools import lru_cache
from math import sin, tau

import numpy as np

from examples.firefly import portrait as face
from fableframe import Expression, merge
from fableframe import Material as M
from fableframe.animation import blink, track
from fableframe.geometry import ball, gem, hoop, rgb, surface, tube, xyz
from fableframe.groom import lock

from .speech import EAMON, breath

PALLOR = "7eaaaf"
SHADE = "212635"
SILVER = "96a6b0"
CROWN = "769391"
EMERALD = "3deeb7"


def fright(t):
    return track(
        t,
        (22.86, 0),
        (23.16, 1),
        (24.14, 0.91),
        (25.34, 0.27),
        (27, 0),
        (36.064, 0),
        (36.45, 1),
        (38.53, 0.81),
        (39.49, 0.63),
        (41.69, 0),
    )


def expression(t):
    scare = fright(t)
    pity = track(
        t,
        (40, 0),
        (43.61, 0.39),
        (47, 0.89),
        (49, 1),
        (52.5, 0.57),
        (53.19, 0.25),
        (54.35, 0.72),
        (55, 0.11),
        (62, 0.27),
        (64.85, 0.44),
        (68, 0.68),
        (72, 0.46),
        (76.7, 0.89),
        (80, 0.65),
        (82.9, 0.81),
        (86, 0.08),
    )
    force = track(
        t,
        (0, 0.84),
        (9, 0.77),
        (14, 0.93),
        (20, 0.52),
        (21.64, 0.94),
        (22.91, 0.73),
        (23.18, 0.16),
        (29, 0.37),
        (32, 0.66),
        (35.36, 0.97),
        (36.21, 0.69),
        (37, 0.18),
        (42, 0.033),
        (54, 0.04),
        (55, 0.42),
        (64.31, 0.84),
        (65.22, 0.93),
        (66.37, 0.46),
        (68, 0.12),
        (79, 0.03),
    )
    soft = track(
        t,
        (68, 0),
        (73.23, 0.56),
        (76.76, 0.11),
        (79, 0.29),
        (80.07, 0.64),
        (82, 0.18),
        (82.63, 0.069),
        (85.31, 0.54),
        (87, 0.91),
    )
    brow = -0.536 * force + 0.47 * scare + 0.34 * pity + 0.13 * sin(t * 2.71)
    close = blink(
        t,
        7.36,
        10.26,
        14.56,
        20.54,
        23.08,
        24.62,
        33.86,
        36.27,
        37.41,
        41.42,
        44.38,
        47.909,
        52.74,
        54.16,
        60.87,
        64.16,
        66.97,
        69.87,
        72.51,
        74.18,
        77.56,
        81.97,
        85.36,
        87.79,
        duration=0.212,
        closing=0.37,
        hold=0.029,
    )
    slow = blink(t, 46.84, 75.97, 83.67, duration=0.579, closing=0.35, hold=0.175)
    close = max(close, slow)
    m = breath(EAMON, t, 0.12 * scare + 0.04 * pity + 0.034 * force)
    return Expression(
        -0.25 * force - 0.17 * pity + 0.63 * soft,
        brow,
        0.128 + 0.13 * sin(t * 1.94) + 0.16 * scare,
        close,
        min(1, close * 1.018),
        m,
        smile_bias=0.17 * soft - 0.052 * force,
        squint=0.34 * force + 0.14 * pity + 0.34 * scare,
        furrow=0.78 * force + 0.113 * scare + 0.133 * pity,
        flare=0.47 * force + 0.4 * scare,
    )


def elder(q):
    x, y, z = q.T
    u = abs(x)
    front = face.smooth((-y - 0.2) / 0.417)
    bridge = face.bump(x, z, 0, -0.124, 0.137, 0.277) * front
    brow = face.bump(u, z, 0.347, 0.16, 0.241, 0.15) * front
    jaw = face.bump(x, z, 0, -0.686, 0.88, 0.324)
    cheek = face.bump(u, z, 0.562, -0.452, 0.22, 0.187) * front
    wing = face.bump(u, z, 0.149, -0.33, 0.102, 0.107) * front
    orbit = face.bump(u, z, 0.336, -0.031, 0.235, 0.172) * front * face.smooth(u / 0.102)
    lip = face.bump(x, z, 0, -0.527, 0.361, 0.17) * front
    x1 = x * (0.991 + 0.214 * jaw - 0.124 * cheek + 0.125 * lip + 0.13 * wing)
    x1 -= (x - 0.345 * np.sign(x)) * 0.155 * orbit
    y1 = (
        y
        - 0.119 * bridge
        - 0.087 * brow
        - 0.09 * jaw * front
        + 0.111 * cheek
        + 0.031 * orbit
        - 0.019 * lip
    )
    z1 = z * 1.036 - 0.029 * lip - 0.046 * brow - 0.059 * bridge - 0.062 * jaw
    z1 -= (z + 0.037) * 0.17 * orbit
    return xyz(x1, y1, z1)


def marble(mesh):
    v = mesh.vertices
    x, y, z = v[:, :3].T
    skin = (v[:, 11] == M.COMPLEXION) | (v[:, 11] == M.SKIN)
    u = abs(x)
    hollow = face.bump(u, z, 0.336, -0.073, 0.28, 0.144)
    temple = face.bump(u, z, 0.635, -0.43, 0.191, 0.238)
    tone = v[:, 6:9]
    lum = tone @ np.array([0.31, 0.61, 0.08], np.float32)
    light = (0.153 + 1.68 * lum) * (1 - 0.715 * hollow - 0.29 * temple)
    surface = light[:, None] * rgb(PALLOR)
    surface += face.bump(x, z, 0, -0.245, 0.23, 0.186)[:, None] * rgb("4c262f")
    scar = face.bump(x + 0.24 * z, z, 0.327, -0.02, 0.0103, 0.433) * face.smooth((-y - 0.49) / 0.29)
    scar *= 1 - face.smooth((0.119 - abs(z + 0.024)) / 0.043)
    surface = face.mix(surface, rgb("395960"), 0.68 * scar)
    bruise = face.bump(u, z, 0.363, -0.141, 0.163, 0.052)
    surface *= 1 - 0.297 * bruise[:, None]
    beard = face.smooth((-z - 0.347 + 0.249 * face.smooth((u - 0.329) / 0.36)) / 0.316) * face.smooth(
        (u - 0.202) / 0.233
    )
    surface *= 1 - 0.715 * beard[:, None]
    tone[skin] = surface[skin]
    hair = v[:, 11] == M.HAIR
    tone[hair] = np.clip(0.073 + 3.46 * lum[hair, None], 0.027, 0.61) * rgb("405469")
    tone[v[:, 11] == M.CORNEA] = rgb("46ffd0") * 1.36
    return mesh


@lru_cache(maxsize=1)
def crown():
    """Hammered silver, the thirteen points folded out of the same sheet."""
    x = np.linspace(0, tau, 13 * 22 + 1)[None, :]
    u = np.linspace(0, 1, 16)[:, None]
    ridge = 0.5 + 0.5 * np.cos(13 * x)
    h = 0.681 + ridge**3 * (0.357 + 0.421 * np.cos(x / 2) ** 16)
    z = 0.434 + (h - 0.434) * u - 0.108 * np.cos(x / 2) ** 68 * (1 - u) ** 3
    r = 1 - 0.15 * u**3 + 0.076 * ridge * u
    r += 0.016 * np.cos(26 * x) + 0.011 * np.sin(x * 52) * u
    tint = rgb("628e98") * (0.43 + 0.71 * ridge + 0.46 * u)[..., None]
    top = xyz(0.857 * r * np.sin(x), -0.988 * r * np.cos(x), z)
    trim = [
        hoop((0, 0, 0.517), (0.855, 0.97), 0.051, CROWN, M.METAL),
        surface(top, tint, M.METAL, closed=True),
        tube(top[-1], 0.017, "cdeaf1", M.METAL, 9),
    ]
    for i, c in ((0, "89c2c6"), (2, "8baeae")):
        trim.append(tube(top[i], 0.023, c, M.METAL, 8))
    for j in range(13):
        a = tau * j / 13
        s = 1.27 if j == 0 else 0.646
        bezel = gem((0, -1.017, 0.615), (0.133 * s, 0.071, 0.213 * s), "1c2633", M.METAL)
        stone = gem(
            (0, -1.077, 0.615), (0.089 * s, 0.049, 0.153 * s), EMERALD if not j else "53a6a0", M.GEM
        )
        crest = tube(
            [(-0.168, -0.998, 0.533), (0, -1.026, 0.941 if not j else 0.844), (0.168, -0.998, 0.533)],
            0.0124,
            "bfeae8",
            M.METAL,
            7,
        )
        trim.append(
            merge([bezel, stone, crest]).place(rot=(0, 0, np.degrees(a)), scale=(0.875, 0.963, 1))
        )
    trim.append(gem((0, -1.076, 0.613), (0.041, 0.022, 0.091), "8bffdf", M.GLOW))
    trim.append(ball((0, 0.027, 0.577), (0.783, 0.893, 0.627), "17263b", M.HAIR, 52))
    return merge(trim)


@lru_cache(maxsize=1)
def mane():
    pieces = [
        ball((0, 0.18, 0.381), (0.838, 0.866, 0.794), SHADE, M.HAIR, 44),
        ball((0, 0.446, -0.104), (0.723, 0.568, 0.866), SHADE, M.HAIR, 32),
    ]
    for s in (-1, 1):
        for i in range(8):
            k = i / 7
            path = [
                (0.536, -0.094 + k * 0.451, 0.779),
                (0.737 - 0.28 * k, -0.236 + k * 0.751, 0.523),
                (0.84 - 0.24 * k, -0.236 + k * 1.056, 0.25),
                (0.862 - 0.13 * k, -0.061 + 1.01 * k, 0.03),
                (0.747 - 0.146 * k, 0.132 + 0.898 * k, -0.339),
                (0.996 - 0.691 * k, 0.476 + 0.69 * k, -0.716),
                (0.82 - 0.731 * k, 0.51 + 0.966 * k, -1.05 - 0.24 * k),
            ]
            pieces.append(
                lock(
                    np.array(path) * [s, 1, 1],
                    0.165 + 0.062 * k,
                    "43515e" if i % 2 else "293448",
                    seed=i + 15 + s * 2,
                    twist=0.626 * s,
                    normal=(s, 0, 0),
                    strands=13,
                    steps=22,
                )
            )
        for i in range(3):
            k = i / 3
            pieces.append(
                lock(
                    np.array(
                        [
                            (0.127, -0.364, 0.764),
                            (0.267 + k * 0.137, -0.697, 0.546),
                            (0.495 + k * 0.165, -0.656 + k * 0.19, 0.401),
                            (0.68 + k * 0.114, -0.524 + k * 0.17, 0.241),
                            (0.728 + k * 0.11, -0.331 + k * 0.121, 0.043),
                            (0.717 + k * 0.113, -0.392 + k * 0.096, -0.319),
                        ]
                    )
                    * [s, 1, 1],
                    0.123 - 0.019 * k,
                    "60707b" if i == 0 else "4a5368",
                    seed=56 + i,
                    twist=-0.24 * s,
                    normal=(0, -1, 0),
                    strands=16,
                    steps=29,
                )
            )
    return merge(pieces)


@lru_cache(maxsize=1)
def beard():
    # The lower beard is a separate groom. Its roots ride the jaw, the side
    # tufts stay by the ear. The moustache is attached above the lip roll.
    pieces = [ball((0, -0.565, -0.853), (0.463, 0.399, 0.336), "273444", M.HAIR, 28)]
    for s in (-1, 1):
        for i in range(9):
            k = i / 8
            x = 0.039 + 0.547 * k
            path = [
                (x, -0.793 + 0.317 * k, -0.651 + 0.273 * k),
                (x + 0.038 * k, -0.939 + 0.283 * k * k, -0.78 + 0.249 * k),
                (x + 0.086 * k, -0.943 + 0.398 * k * k, -0.984 + 0.242 * k),
                (0.883 * x, -0.908 + 0.376 * k * k, -1.177 + 0.302 * k),
                (0.69 * x, -0.863 + 0.279 * k * k, -1.206 - 0.099 * sin(i * 2.489) + 0.352 * k),
            ]
            pieces.append(
                lock(
                    np.array(path) * [s, 1, 1],
                    0.098 + 0.051 * k,
                    ["34505d", "425363", "556870", "43576b"][i % 4],
                    seed=8 * i + s + 7,
                    normal=(0, -1, 0),
                    strands=14,
                    steps=17,
                    twist=0.92 * s,
                )
            )
        for i in range(4):
            path = [
                (0.692, -0.286, 0.162),
                (0.713, -0.329, -0.17),
                (0.754, -0.378, -0.349),
                (0.678, -0.446, -0.54),
                (0.741, -0.336, -0.79),
                (0.568, -0.42, -0.977),
            ]
            pieces.append(
                lock(
                    (np.array(path) + np.array([0.017 * i, 0.073 * i, -0.041 * i])) * [s, 1, 1],
                    0.128,
                    ["4c5a68", "666f7d"][i % 2],
                    seed=331 + i,
                    twist=-0.381 * s,
                    normal=(s, 0, 0),
                    strands=14,
                    steps=19,
                )
            )
    return merge(pieces)


@lru_cache(maxsize=1)
def moustache():
    parts = []
    for s in (-1, 1):
        for i in range(4):
            path = [
                (0.002, -0.93, -0.407),
                (0.104, -0.932, -0.421),
                (0.219, -0.871, -0.453),
                (0.33, -0.835, -0.547),
                (0.432, -0.795, -0.597),
                (0.563, -0.81, -0.572),
            ]
            parts.append(
                lock(
                    (np.array(path) + np.array([0, -0.009 * i, -0.011 * i])) * [s, 1, 1],
                    0.062,
                    ["2a3a47", "485865", "405968", "2b3942"][i],
                    seed=26 + i,
                    normal=(0, -1, 0),
                    strands=12,
                    steps=18,
                    twist=-0.29 * s,
                )
            )
    return merge(parts)


@lru_cache(maxsize=1)
def trimmed_beard():
    return beard().deformed(elder, chunk_size=16384)


@lru_cache(maxsize=1)
def trimmed_moustache():
    return moustache().deformed(elder, chunk_size=16384)


def head(t, gaze=(0, -0.085)):
    e = expression(t)
    drop = e.mouth.opening * (1 - e.mouth.seal)
    skull = face.shapes(571).deform(smile=max(e.smile, 0), open=drop)
    face.facial_motion(skull, e, 1)
    parts = [skull, face.mouth(skull, e), face.ear(1), face.ear(-1)]
    for s in (-1, 1):
        lid = e.blink_left if s > 0 else e.blink_right
        parts.append(
            face.eye(
                skull,
                s,
                np.asarray(gaze),
                lid,
                e.brows + s * e.asymmetry * 0.5,
                e.smile,
                0.187 * fright(t) - 0.019,
                furrow=e.furrow,
                squint=e.squint,
                bias=-0.37,
            )
        )
    skull = marble(merge(parts))
    mask = skull.vertices[:, 11] == M.CORNEA
    chin = trimmed_beard().place((0, 0.013 * drop, -0.101 * drop), (0, 0.732 * sin(t * 3.86), 0))
    moust = trimmed_moustache().place(
        (0, -0.023 * e.mouth.roundness, 0.045 * e.smile), scale=(1 + 0.087 * e.smile, 1, 1)
    )
    m = skull.deformed(elder, chunk_size=16384)
    idx = np.flatnonzero(mask)
    m.vertices[idx, 3:6] = skull.vertices[idx, 3:6]
    return merge([m, crown(), mane(), chin, moust])
