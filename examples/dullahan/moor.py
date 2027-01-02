# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""The west road and the village. Metres, north along +Y, river flowing east."""

from functools import lru_cache
from math import cos, sin, tau

import numpy as np

from examples.hay_bridge.joinery import block, bunch
from fableframe import Lamp
from fableframe.effects import halos
from fableframe.geometry import Material as M
from fableframe.geometry import (
    hoop,
    merge,
    normalize,
    rgb,
    rings,
    surface,
    tube,
    tubes,
    xyz,
)

COPPER = "a97646"
OAK = "4e3734"
SLATE = "3c4658"
FIRE = "ffaf55"


def land(x, y):
    # The road stays level for both the hoof plant and human walk cycles.
    shore = np.clip((abs(y) - 3.42) / 0.88, 0, 1)
    flank = np.clip((abs(x) - 1.44) / 1.73, 0, 1)
    hill = 0.43 + 0.19 * np.sin(0.62 * y + x * 0.65) + 0.21 * np.sin(x * 0.31 - y * 0.3)
    hill += 0.066 * np.sin(1.7 * x - 0.86 * y) + 0.026 * np.cos(2.4 * y - 7 * x)
    return -0.018 + hill * flank * shore - 2.37 * np.clip((3.57 - abs(y)) / 0.86, 0, 1)


@lru_cache(maxsize=1)
def banks():
    parts = []
    rng = np.random.default_rng(814)
    for sign in (-1, 1):
        x, y = np.meshgrid(
            np.r_[-42, -26, np.linspace(-13, 13, 121), 26, 42],
            np.r_[np.linspace(2.6, 4.4, 19), np.linspace(4.5, 26, 98), 41, 53] * sign,
        )
        z = land(x, y)
        d = np.clip((abs(x) - 1.12 + 0.071 * np.sin(y * 2.9)) * 2.4, 0, 1)[..., None]
        dirt = rgb("66514a") * (0.69 + 0.38 * np.cos(x * 7.2 + 0.22 * np.cos(y * 2)) ** 4)[..., None]
        tint = dirt * (1 - d) + rgb("346050") * d
        parts.append(surface(xyz(x, y, z), tint * rng.uniform(0.66, 1.22, (*z.shape, 1)), M.STONE))
        # Moraine boulders and the two dry stone walls.
        x0 = np.r_[np.linspace(-19, -1.92, 39), np.linspace(1.92, 19, 39)]
        y0 = rng.uniform(3.21, 3.54, len(x0)) * sign
        boulders = xyz(x0, y0, land(x0, y0) - 0.69)
        for i in range(3):
            boulders[:, 1] -= 0.158 * sign
            boulders[:, 2] += 0.46
            parts.append(
                bunch(
                    boulders,
                    rng.uniform([0.28, 0.33, 0.32], [0.56, 0.84, 0.59], (len(x0), 3)),
                    rng.choice(["565b69", "4f5051", "59585e", "505369"], len(x0)),
                    M.STONE,
                    8,
                    0.73,
                )
            )
        x0 = np.r_[np.linspace(-18, -1.96, 32), np.linspace(1.96, 18, 32)]
        y0 = rng.uniform(3.52, 3.82, len(x0)) * sign
        parts.append(
            bunch(
                xyz(x0, y0, land(x0, y0) - 0.29),
                rng.uniform([0.22, 0.21, 0.23], [0.64, 0.52, 0.33], (len(x0), 3)),
                rng.choice(["4c6154", "41624c", "364e42"], len(x0)),
                M.STONE,
                9,
                0.73,
            )
        )
        for side in (-1, 1):
            for h in range(4):
                yh = np.arange(4.21, 25, 0.55) + 0.15 * (h % 2) + rng.uniform(-0.041, 0.041, 38)
                xh = rng.uniform(2.27, 2.4, len(yh)) * side
                zh = land(xh, yh) + 0.18 * h + 0.03
                parts.append(
                    bunch(
                        xyz(xh, yh * sign, zh),
                        rng.uniform([0.22, 0.271, 0.123], [0.31, 0.397, 0.192], (len(yh), 3)),
                        rng.choice(["736863", "4d4d52", "615855", "575355", "5c6456"], len(yh)),
                        M.STONE,
                        8,
                        0.56,
                    )
                )
        k = 1750
        xg = rng.choice([-1, 1], k) * rng.uniform(1.2, 5.6, k)
        yg = sign * rng.uniform(3.53, 20, k)
        ag = rng.uniform(-1.3, 1.3, k)
        foot = xyz(xg, yg, land(xg, yg) - 0.02)
        rise = xyz(0.07 * np.sin(ag), 0.053 * np.cos(ag), rng.uniform(0.09, 0.43, k))
        spread = xyz(0.035 * np.cos(ag), -0.035 * np.sin(ag), 0)
        path = np.stack(
            (foot - spread, foot + spread, foot + rise * 0.57, foot + rise + np.array([0.052, 0, 0])),
            axis=1,
        )
        parts.append(blades(path, rng))
        n = 420
        xp = rng.uniform(-1.64, 1.64, n)
        yp = sign * rng.uniform(3.67, 18, n)
        parts.append(
            bunch(
                xyz(xp, yp, land(xp, yp) + 0.002),
                rng.uniform([0.01, 0.01, 0.004], [0.065, 0.044, 0.026], (n, 3)),
                rng.choice(["514845", "736858", "b39776"], n),
                M.STONE,
                6,
            )
        )
    return merge(parts)


def blades(path, rng):
    from fableframe.geometry import Mesh

    n = len(path)
    v = np.zeros((n, 4, 12), np.float32)
    v[:, :, :3] = path
    v[:, :, 3:6] = normalize(rng.uniform([-1, -1, 0.27], [1, 1, 1], (n, 1, 3)))
    v[:, :, 6:9] = (
        rgb("6c9255")
        * np.array([0.18, 0.24, 0.71, 1])[None, :, None]
        * rng.uniform(0.58, 1.33, (n, 1, 1))
    )
    v[:, :, 11] = M.LEAF
    f = (
        np.array([[0, 1, 2], [2, 1, 3]], np.int32)[None, ...]
        + np.arange(n, dtype=np.int32)[:, None, None] * 4
    )
    return Mesh(v.reshape(-1, 12), f.reshape(-1, 3))


def thorn(seed):
    """Wind-pruned hawthorn. Every branch forks in a new local plane."""
    r = np.random.default_rng(seed)
    paths = []
    radii = []
    tips = []

    def grow(start, axis, length, width, depth):
        end = start + axis * length
        p = start + axis * length * 0.39 + r.normal(0, 0.084, 3) * length
        q = start + axis * length * 0.72 + r.normal(0, 0.071, 3) * length
        paths.append([start, p, q, end])
        radii.append([width * 1.14, width * 0.89, width * 0.75, width * (0.49 if depth else 0.031)])
        if depth:
            for i in range(3 if depth > 2 else 2):
                a = tau * (0.37 * i + r.random() * 0.24) + depth
                direction = normalize(
                    axis * 0.61 + np.array([cos(a) * 0.56, sin(a) * 0.56, r.uniform(-0.27, 0.45)])
                )
                grow(
                    end - 0.135 * (end - q),
                    direction,
                    length * r.uniform(0.58, 0.88),
                    width * r.uniform(0.44, 0.67),
                    depth - 1,
                )
        elif r.random() < 0.54:
            tips.append(end)

    grow(np.zeros(3), normalize([0.17, 0, 1]), 2.41, 0.331, 4)
    roots = []
    for a in np.arange(0, tau, 0.81):
        roots.append(
            [
                [0, 0, 0.68],
                [0.22 * cos(a), 0.22 * sin(a), 0.24],
                [0.56 * cos(a), 0.56 * sin(a), 0.073],
                [0.92 * cos(a), 0.92 * sin(a), -0.14],
            ]
        )
    seeds = np.repeat(tips, 8, axis=0)
    leaves = seeds + np.clip(
        r.normal(0, [0.31, 0.28, 0.167], seeds.shape), [-0.39, -0.39, -0.179], [0.39, 0.39, 0.179]
    )
    return merge(
        [
            bunch(
                leaves,
                r.uniform([0.146, 0.149, 0.112], [0.333, 0.376, 0.218], leaves.shape),
                r.choice(["244437", "3e6257", "4a5942", "264543", "647054"], len(leaves)),
                M.LEAF,
                5,
            ),
            tubes(paths, radii, rgb("443334") * r.uniform(0.6, 1.42, (len(paths), 1)), M.STONE, n=6),
            tubes(roots, [0.2, 0.29, 0.12, 0.02], "473838", M.STONE, n=6),
            bunch(
                tips,
                r.uniform([0.414, 0.435, 0.249], [0.694, 0.738, 0.415], (len(tips), 3)),
                r.choice(["285045", "264442", "283f44", "444a39"], len(tips)),
                M.LEAF,
                7,
            ),
        ]
    )


@lru_cache(maxsize=1)
def distance():
    rng = np.random.default_rng(1536)
    parts = []
    for i, base in enumerate((16.0, 31.0, 55.0)):
        a = np.linspace(0, tau, 161)
        r = base * (1 + 0.085 * np.sin(8 * a + i))
        z = base * (
            0.142 + 0.064 * np.sin(6 * a + i) + 0.028 * np.sin(a * 19 - i) + 0.009 * np.cos(a * 59)
        )
        if i == 0:
            z *= np.clip(abs(np.cos(a)) * 0.88, 0.06, 1)
        x, y = np.cos(a) * r, np.sin(a) * r
        parts.append(
            surface(
                xyz(
                    np.stack((x * 0.57, x * 0.83, x, x * 1.09)),
                    np.stack((y * 0.57, y * 0.83, y, y * 1.09)),
                    np.stack((z * 0 - 5, z * 0.52, z, z * 0.8)),
                ),
                "1c3c39",
                M.MATTE,
                closed=True,
            )
        )
    trees = [thorn(i * 17 + 2) for i in range(4)]
    for sign in (-1, 1):
        for side in (-1, 1):
            for j in range(5):
                x = rng.uniform(4.96, 6.473) * side
                y = (4.81 + j * 5.2 + rng.uniform(-0.65, 0.65)) * sign
                parts.append(
                    trees[(j + side + sign) % 4].place(
                        (x, y, land(x, y) - 0.1),
                        (0, rng.uniform(-11, 11), rng.uniform(0, 360)),
                        rng.uniform(0.77, 1.24),
                    )
                )
    # Far spires, open tracery and the bell tower on the ridge.
    for sign in (-1, 1):
        for i in range(12):
            x, y = rng.uniform(-28, 28), sign * rng.uniform(17, 29)
            if abs(x) < 4:
                continue
            h = rng.uniform(1.49, 3.6)
            parts.extend(cottage(x, y, h))
        for x, y, h in ((-9, 24, 7), (-11, 25, 5.4), (-6, 26, 4)):
            y *= sign
            parts.append(block((x, y, h * 0.5), (1.96, 2.1, h), SLATE, M.STONE, 0.06))
            parts.append(
                rings(
                    [
                        (0, 1.68, 1.68),
                        (0.18, 1.59, 1.59),
                        (h * 0.42, 0.23, 0.23),
                        (h * 0.65, 0.014, 0.014),
                    ],
                    "263547",
                    M.METAL,
                    n=8,
                ).place((x, y, h))
            )
            for s in (-0.43, 0, 0.43):
                parts.append(
                    block((x + s, y - sign * 1.06, h - 0.8), (0.2, 0.19, 0.76), "ef9741", M.GLOW)
                )
    return merge(parts)


def cottage(x, y, h):
    return [
        block((x, y, h * 0.5), (3.8, 2.63, h), "b5aa92", M.STONE, 0.04),
        rings([(0, 3.15, 2.24), (1.58, 2.89, 0.04)], "42373b", M.STONE, n=12, power=0.24).place(
            (x, y, h)
        ),
        block((x - 1.42, y + 0.31, h + 0.67), (0.46, 0.51, 2.32), "54464b", M.STONE),
        *[
            block(
                (x + dx + off, y - np.sign(y) * 1.32, h - 0.68 + j * 0.116),
                (0.132, 0.085, 0.19),
                FIRE,
                M.GLOW,
                0.01,
            )
            for dx in (-1.24, -0.58, 0.91, 1.54)
            for off in (-0.082, 0.082)
            for j in (-1, 1)
        ],
    ]


@lru_cache(maxsize=1)
def lantern():
    parts = [
        rings(
            [(0, 0.069, 0.069), (0.039, 0.132, 0.132), (0.08, 0.121, 0.121), (0.111, 0.083, 0.083)],
            COPPER,
            M.METAL,
            n=8,
        ),
        rings(
            [(0.09, 0.074, 0.074), (0.27, 0.088, 0.088), (0.297, 0.062, 0.062)], "ffab45", M.GLOW, n=8
        ),
        rings(
            [
                (0.278, 0.127, 0.127),
                (0.298, 0.142, 0.142),
                (0.323, 0.136, 0.136),
                (0.414, 0.042, 0.042),
                (0.437, 0.028, 0.028),
            ],
            SLATE,
            M.METAL,
            n=8,
        ),
        hoop((0, 0, 0.453), (0.051, 0.061), 0.01, COPPER, M.METAL, rot=(90, 0, 0), n=18, sides=5),
    ]
    for a in np.arange(0, tau - 0.001, tau / 6):
        x, y = 0.092 * sin(a), 0.092 * cos(a)
        parts.append(tube([(x * 0.92, y * 0.92, 0.082), (x, y, 0.29)], 0.011, OAK, M.METAL, 6))
    return merge(parts)


LANTERNS = [(x, y, 1.08) for y in (-3.38, 3.38) for x in (-1.28, 1.28)]


def fires(camera, t):
    pieces, lights = [], []
    for i, (x, y, z) in enumerate(LANTERNS):
        pulse = 0.91 + 0.047 * sin(t * 16 + i * 2) + 0.087 * sin(t * 8.46 + i * 3)
        p = np.array((x, y, z + 0.189))
        c = rgb("ff8432") * pulse
        lights.append(Lamp(p, c * 0.88, 0.123, reach=2.97))
        towards = normalize(camera.eye - p)
        pieces.extend(
            [
                lantern().place((x, y, z)),
                halos(camera, p + 0.13 * towards, 0.68, c * 0.59),
                halos(camera, p + 0.145 * towards, 0.218, c * 1.99),
            ]
        )
    return merge(pieces), lights
