# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Tailoring and rigid fittings around Mira's articulated skeleton."""

from functools import lru_cache

import numpy as np

from fableframe import SpringTrack, merge
from fableframe.biped import FINGERS, SIDES
from fableframe.geometry import Material as M
from fableframe.geometry import (
    ball,
    bend,
    gem,
    hoop,
    normalize,
    rgb,
    rings,
    spline,
    surface,
    transform,
    tube,
    xyz,
)
from fableframe.groom import frames
from fableframe.skeleton import align

from .performance import PUPIL, RIG, satchel_frame
from .portrait import SKIN, portrait

COAT = "13737a"
CUFF = "19485d"
GOLD = "eca846"
BOOT = "70312c"
CAPE = "d64529"
PANTS = "24315a"

# Centre, semi-axes, superellipsoid exponent and dye in satchel space.
SATCHEL = (
    ((-0.165, -0.062, -0.026), (0.095, 0.06, 0.098), 0.52, "793823"),
    ((-0.164, -0.101, 0.013), (0.096, 0.035, 0.063), 0.53, "9d4c2b"),
    ((-0.164, -0.134, -0.021), (0.023, 0.007, 0.032), 0.59, "743122"),
)
CLASP = (-0.164, -0.14, -0.024)


def trim(path, radius=0.003, color=GOLD, material=M.FABRIC):
    return tube(path, radius, color, material, n=8, steps=32)


def loft(profile, color, material=M.FABRIC, power=1):
    return rings(spline(profile, 34), color, material, n=56, power=power)


@lru_cache(maxsize=1)
def satchel():
    # Keep the thick leather case and flap rigid at the belt. The hand
    # follows these same surfaces even when the coat folds at the hips.
    pieces = [ball(p, radii, dye, M.LEATHER, n=48, power=power) for p, radii, power, dye in SATCHEL]
    pieces.extend(
        [
            trim(
                [
                    (-0.252, -0.117, 0.009),
                    (-0.228, -0.133, -0.026),
                    (-0.205, -0.132, -0.038),
                    (-0.159, -0.133, -0.042),
                    (-0.110, -0.131, -0.034),
                    (-0.077, -0.122, -0.006),
                ],
                0.0021,
                "df8950",
            ),
            ball(CLASP, (0.019, 0.01, 0.019), GOLD, M.METAL, n=24),
            hoop((-0.164, -0.149, -0.024), 0.013, 0.0014, "ffde82", M.METAL, rot=(90, 0, 0), n=24),
            gem((-0.164, -0.152, -0.024), (0.009, 0.006, 0.009), "24babc"),
        ]
    )
    return merge(pieces)


@lru_cache(maxsize=1)
def coat():
    pieces = [
        loft(
            [
                (-0.137, 0.185, 0.134, 0),
                (-0.126, 0.192, 0.136, 0),
                (-0.041, 0.18, 0.119, 0.003),
                (0.087, 0.132, 0.096, 0.003),
                (0.185, 0.132, 0.088, 0),
                (0.296, 0.158, 0.104, 0),
                (0.382, 0.183, 0.093, 0.003),
                (0.434, 0.176, 0.077, 0.008),
                (0.476, 0.122, 0.065, 0),
                (0.494, 0.038, 0.038, 0),
            ],
            COAT,
        )
    ]
    for h, rx, ry in [(0.064, 0.141, 0.099), (-0.105, 0.191, 0.135), (-0.122, 0.193, 0.137)]:
        pieces.append(hoop((0, 0, h), (rx, ry), 0.0042, GOLD, M.FABRIC, n=56))
    pieces.extend(
        [
            loft(
                [
                    (0.058, 0.136, 0.10),
                    (0.061, 0.144, 0.104),
                    (0.10, 0.141, 0.099),
                    (0.107, 0.135, 0.097),
                ],
                "6b3428",
                M.LEATHER,
            ),
            ball((0, -0.106, 0.084), (0.047, 0.01, 0.031), GOLD, M.METAL, n=28, power=0.46),
            ball((0, -0.116, 0.084), (0.034, 0.009, 0.021), BOOT, M.LEATHER, n=20, power=0.44),
            gem((0, -0.126, 0.084), (0.014, 0.007, 0.015), "29ebbd"),
        ]
    )
    for side in (-1, 1):
        pieces.append(
            trim(
                [
                    (side * 0.026, -0.136, -0.126),
                    (side * 0.021, -0.111, -0.006),
                    (side * 0.019, -0.096, 0.092),
                    (side * 0.022, -0.093, 0.218),
                    (side * 0.036, -0.104, 0.31),
                    (side * 0.059, -0.091, 0.411),
                ],
                0.0024,
                "5bbd9e",
            )
        )
        for j in range(3):
            h = 0.158 + 0.07 * j
            pieces.append(
                ball((side * 0.048, -0.089 - 0.003 * j, h), (0.011, 0.007, 0.012), GOLD, M.METAL, n=16)
            )
    # Only the coat hem follows the thighs. The strap bends with the torso.
    cloth = sum(len(part.vertices) for part in pieces)
    pieces.append(
        tube(
            [
                (-0.141, -0.111, -0.032),
                (-0.099, -0.108, 0.066),
                (-0.065, -0.1, 0.176),
                (0.041, -0.113, 0.312),
                (0.126, -0.081, 0.412),
                (0.14, -0.031, 0.468),
                (0.131, 0.029, 0.476),
                (0.114, 0.078, 0.421),
                (0.029, 0.112, 0.314),
                (-0.066, 0.096, 0.211),
                (-0.121, 0.071, 0.113),
                (-0.164, 0.037, 0.069),
                (-0.168, -0.017, 0.034),
            ],
            0.019,
            "713224",
            M.LEATHER,
            flat=0.26,
            n=12,
            steps=78,
            up=(0, -1, 0),
        )
    )

    # Move the hem with the thighs and keep the belt on the pelvis. The
    # shoulder seam follows the rib cage while the fabric in between twists.
    mesh = merge(pieces)
    x, _, z = mesh.vertices[:, :3].T

    def smooth(k):
        t = np.clip(k, 0, 1)
        return t * t * (3 - 2 * t)

    left = smooth(0.5 + x / 0.157)
    # Let the hem slide behind the satchel. Keep the inside panel loose
    # enough to fan over the thigh below the bottom of the case.
    pinned = smooth((-x - 0.024) / 0.057) * smooth(-mesh.vertices[:, 1] / 0.068)
    skirt = 0.924 * smooth((0.054 - z) / 0.142) * (1 - 0.075 * pinned)
    skirt[cloth:] = 0
    spine = smooth((z - 0.09) / 0.15)
    chest = smooth((z - 0.24) / 0.118)
    weights = {
        "hip.R": skirt * (1 - left),
        "hip.L": skirt * left,
        "pelvis": (1 - skirt) * (1 - spine),
        "spine": spine * (1 - chest),
        "chest": chest,
    }
    return RIG.skin(mesh.place(RIG.bind[RIG.index["pelvis"]]), weights)


@lru_cache(maxsize=1)
def collar():
    # A bias-cut roll. The middle hangs below the shoulders, the high
    # edge gathers under the pin and the back tucks into the knot.
    a = np.linspace(-np.pi, np.pi, 191)
    v = np.linspace(0, 1, 81)[:, None]
    s, c = np.sin(a), np.cos(a)
    bib = np.maximum(0, np.cos(a + 0.172)) ** 2.64
    pin = np.exp(5.2 * (np.cos(a - 0.66) - 1))
    # Depth, height and width across the rolled lower hem, front and
    # return. The inner side goes back into the neck so no edge floats.
    radius, height = spline(
        [
            (0.055, 0.01),
            (0.085, 0.00),
            (0.119, -0.002),
            (0.128, 0.032),
            (0.131, 0.13),
            (0.128, 0.30),
            (0.126, 0.49),
            (0.122, 0.64),
            (0.118, 0.75),
            (0.109, 0.87),
            (0.102, 0.95),
            (0.091, 1.0),
            (0.081, 1.005),
            (0.067, 0.951),
            (0.055, 0.83),
            (0.045, 0.63),
        ],
        len(v),
    ).T[:, :, None]
    low = 0.025 + 0.004 * s - 0.115 * bib - 0.027 * c
    high = 0.107 - 0.021 * c + 0.012 * np.sin(2 * a - 0.54)
    height = height + 0.097 * np.sin(a + 1.4) * np.sin(np.pi * height)
    z = low + (high - low) * height
    z += 0.014 * np.sin(a - 0.67 + 1.2 * v) * np.sin(v * np.pi)
    # Compression at the clasp creates diagonal valleys that spread to
    # the loose edge. Avoid hard transverse ridges around the neck.
    bias = v + 0.053 * s - 0.03 * np.cos(2 * a + v * 4.1)
    outer = np.sin(np.pi * v) ** 2
    valley = np.exp(-(((bias - 0.421 - 0.054 * s) / 0.041) ** 2))
    valley += 0.64 * np.exp(-(((bias - 0.664 + 0.059 * s) / 0.037) ** 2))
    puckers = pin * (0.005 * np.sin(41 * v - 4.6 * a) + 0.003 * np.sin(56 * v + 1.47 * a))
    r = radius - 0.009 * valley + outer * (0.003 * np.sin(6 * a + 8.6 * v) + puckers)
    r += 0.0105 * (1 - height) * (1 - bib) + 0.009 * np.exp(-(((bias - 0.55) / 0.13) ** 2))
    x = s * r * (1 - 0.03 * c) - 0.012 * bib * (1 - height)
    y = -c * (r + 0.014 * bib * outer) - 0.009 * height
    dye = rgb("ac1428") + (rgb("fa5d21") - rgb("ac1428")) * (0.77 * v[..., None])
    dye = dye * (1.07 - 0.23 * valley + 0.055 * np.sin(7 * a + 3 * v))[..., None]
    scarf = xyz(x, y, z)
    pieces = [surface(scarf, dye, M.FABRIC, closed=True)]
    for j, width, tint in ((17, 0.00155, "e39538"), (20, 0.00094, "ffb556"), (52, 0.0015, "ffb53b")):
        pieces.append(tube(scarf[j], width, tint, M.FABRIC, n=7))
    pieces.extend(
        [
            ball((0.07, -0.108, -0.004), (0.044, 0.026, 0.041), "c13322", M.FABRIC, n=30),
            ball((0.069, -0.127, 0.001), (0.034, 0.009, 0.034), GOLD, M.METAL, n=28),
            hoop((0.069, -0.134, 0.001), 0.029, 0.0024, "ffdf80", M.METAL, rot=(90, 0, 0), n=34),
            ball((0.069, -0.136, 0.001), (0.026, 0.007, 0.026), "166073", M.METAL, n=28),
            gem((0.069, -0.147, 0.001), (0.012, 0.0065, 0.012), "1be1c8"),
        ]
    )
    for i in range(8):
        t = i * np.pi / 4
        size = 0.021 if i % 2 == 0 else 0.015
        point = np.array([np.sin(t), 0, np.cos(t)])
        pieces.append(
            ball(
                np.array([0.069, -0.143, 0.001]) + point * (size * 0.69),
                (0.0034, 0.002, 0.47 * size),
                "ffce64",
                M.METAL,
                n=12,
                rot=(0, i * 45, 0),
            )
        )
    return merge(pieces)


# Side wind, lift and twist at the pin, in degrees. The fabric catches
# up after the stop, and briefly flares as she turns towards the garden.
BREEZE = SpringTrack(
    (-0.38, (21, 33, -5)),
    (0.53, (30, 42, 17)),
    (1.38, (17, 26, -8)),
    (2.12, (30, 38, 13)),
    (2.4, (45, -7, -11)),
    (2.78, (29, 10, 4)),
    (3.67, (33, 3, 10)),
    (4.38, (24, 11, -7)),
    (5.34, (19, 17, -19)),
    (5.92, (23, 12, 4)),
    (6.28, (15, 23, 11)),
    (6.91, (29, 5, -12)),
    (7.4, (19, 27, -2)),
    (7.83, (37, 8, 24)),
    frequency=1.27,
    damping=0.46,
)


def ribbon(t, j):
    # Integrate unit tangents instead of displacing the tips. Each strip
    # retains its centreline length during a gust. Parallel transport keeps
    # the embroidery on the same side of the cloth through a tight turn.
    u = np.linspace(0, 1, 49)
    delay = (0.25 + 0.13 * j) * u
    heading, lift, twist = np.deg2rad([BREEZE.at(t - lag) for lag in delay]).T
    wave = 6.84 * t - 7.01 * u + 2.98 * j
    heading += 0.183 * (1 - 2 * j) + 0.107 * np.sin(wave)
    dip = 1.38 * u + 0.284 * j + 0.386 - lift - 0.17 * np.cos(wave)
    # A gentle turn back in the hem.
    dip -= 0.67 * np.exp(-(((u - 0.94) / 0.17) ** 2))
    tangent = xyz(-np.cos(heading) * np.cos(dip), np.sin(heading) * np.cos(dip), -np.sin(dip))
    origin = np.array([-0.064, 0.099 + 0.008 * j, 0.055 + 0.006 * j])
    segments = normalize(tangent[1:] + tangent[:-1]) * ((0.449 + 0.102 * j) / (len(u) - 1))
    path = origin + np.cumsum(np.vstack(([0, 0, 0], segments)), axis=0)
    a, b = frames(path[None], normal=(0, 0, 1))
    roll = (twist + (0.24 * np.cos(wave + 2.42) + 0.56 * (j - 0.38)) * u)[:, None]
    wide = a[0] * np.cos(roll) + b[0] * np.sin(roll)
    deep = b[0] * np.cos(roll) - a[0] * np.sin(roll)
    v = np.linspace(-1, 1, 25)[None]
    width = 0.041 * (1 + 0.184 * np.sin(np.pi * u) - 0.42 * np.exp(-((u / 0.161) ** 2)))
    # Keep the sewn centre fixed as the two edges flutter.
    wave = 0.69 * wave[:, None]
    fold = 0.0045 * (np.cos(5.42 * v + wave) - np.cos(wave)) * (1 + 0.44 * np.cos(np.pi * u[:, None]))
    p = (
        path[:, None]
        + wide[:, None] * (v * width[:, None])[..., None]
        + deep[:, None] * fold[..., None]
    )
    return p


def scarf(t, pose):
    parts = [collar(), ball((-0.062, 0.088, 0.064), (0.049, 0.034, 0.057), CAPE, M.FABRIC, n=25)]
    for j in range(2):
        p = ribbon(t, j)
        parts.append(surface(p, "e04021" if j == 0 else CAPE, M.FABRIC))
        parts.extend(tube(edge, 0.0021, GOLD, M.FABRIC, n=6) for edge in (p[:, 1], p[:, -2], p[-2]))
    frame = pose.matrix("chest")
    frame[:3, 3] = pose.point("neck")
    return merge(parts).moved(frame @ transform((0, 0, -0.079)))


@lru_cache(maxsize=1)
def boot():
    sole = loft(
        [
            (-0.083, 0.049, 0.119, -0.07),
            (-0.079, 0.066, 0.132, -0.07),
            (-0.062, 0.066, 0.135, -0.07),
            (-0.056, 0.061, 0.132, -0.071),
        ],
        "3c1f24",
        M.LEATHER,
        0.71,
    )
    parts = [
        sole,
        loft(
            [
                (-0.06, 0.062, 0.133, -0.071),
                (-0.029, 0.065, 0.132, -0.068),
                (-0.012, 0.063, 0.12, -0.061),
                (0.021, 0.061, 0.075, -0.018),
                (0.057, 0.056, 0.059, 0),
                (0.082, 0.058, 0.06, 0),
            ],
            BOOT,
            M.LEATHER,
            0.78,
        ),
    ]
    parts.append(hoop((0, -0.07, -0.058), (0.064, 0.132), 0.0049, "cb7336", M.LEATHER, n=36))
    parts.append(hoop((0, 0, 0.064), (0.057, 0.062), 0.012, "bc6633", M.LEATHER, n=36))
    parts.append(ball((0, -0.067, 0.053), (0.023, 0.009, 0.02), GOLD, M.METAL, n=18, power=0.56))
    for j in range(3):
        y = -0.086 - 0.019 * j
        z = 0.026 - 0.011 * j
        parts.append(trim([(-0.042, y, z - 0.012), (0, y, z), (0.042, y, z - 0.012)], 0.0042, "ddd094"))
    return merge(parts)


@lru_cache(maxsize=2)
def pattern(side):
    # Cut the entire sleeve in the shoulder's bind frame, elbow at zero.
    profile = [
        (-0.219, 0.042, 0.043),
        (-0.163, 0.046, 0.045),
        (-0.117, 0.048, 0.047),
        (-0.082, 0.055, 0.054),
        (-0.053, 0.054, 0.054),
        (-0.030, 0.051, 0.051),
        (0.000, 0.049, 0.05),
        (0.034, 0.05, 0.051),
        (0.058, 0.053, 0.053),
        (0.087, 0.055, 0.055),
        (0.126, 0.054, 0.056),
        (0.179, 0.058, 0.058),
        (0.220, 0.065, 0.064),
        (0.260, 0.069, 0.069),
        (0.294, 0.064, 0.065),
        (0.312, 0.049, 0.051),
        (0.321, 0.031, 0.039),
        (0.323, 0.003, 0.003),
    ]
    z, rx, ry = spline(profile, 103).T[:, :, None]
    a = np.linspace(-np.pi, np.pi, 65)
    yoke = np.clip((z - 0.196) / 0.137, 0, 1)
    x = rx * np.sin(a)
    y = -ry * np.cos(a)
    height = z - side * x * yoke * 0.44
    grid = xyz(x - side * 0.046 * yoke**2, y, height)
    # Sew a sloping yoke onto the clavicle. Leave the trim on the humerus.
    w = np.clip((height - 0.201 - side * grid[..., 0] * 0.347) / 0.124, 0, 1)
    w = w * w * (3 - 2 * w)
    radial = xyz(np.sin(a), -np.cos(a), 0)
    # Restrict the shoulder solver to rows above the mid-biceps. When
    # she lifts her palm to her face, part of the bent forearm comes
    # back into the shoulder's local bend region.
    yoke_start = np.searchsorted(z[:, 0], 0.114)
    # Let loose fabric slip near the elbow and tighten at the cuff.
    twist = np.clip((-z - 0.031) / 0.139, 0, 1)
    twist = twist**2 * (3 - 2 * twist)
    return grid, radial, z, a, w[..., None], yoke_start, twist


def arm(pose, side, sign):
    shoulder = pose.matrix("shoulder." + sign)
    lift = pose.matrix("clavicle." + sign)[:3, :3]
    elbow = pose.matrix("elbow." + sign)
    upper = shoulder[:3, :3]
    d = -upper.T @ elbow[:3, 2]
    grid, radial, z, a, weight, yoke_start, roll = pattern(side)
    # Advect the material around fixed sampling rings. Twisting the mesh
    # indices as well would shear triangles at the inside of a tight bend.
    phase = a - np.deg2rad(pose.axial_twist("foreTwist." + sign)) * roll
    drift = 0.0016 * np.sin(4 * phase + 11 * z)
    diagonal = z + 0.011 * np.sin(2 * phase + 0.72) + side * 0.004 * np.sin(phase)
    wrinkle = np.sin(diagonal * 143 + 0.7) * np.exp(-((z / 0.09) ** 2))
    compression = np.clip(radial @ d / max(0.001, np.hypot(*d[:2])), 0, 1)
    flex = np.sqrt(np.clip((1 + d[2]) / 2, 0, 1))
    depth = 0.0009 + flex * (0.0008 + 0.0027 * compression)
    flat = grid + radial * (depth * wrinkle + drift)[..., None]
    drape = bend(flat, d, span=0.032, clearance=0.011)
    # Separate the swing of the upper arm from its twist. Distribute
    # the twist over the shoulder seam and curve the sleeve over the joint.
    d = -lift.T @ upper[:, 2]
    twist = align((0, 0, -1), d).T @ lift.T @ upper
    p = drape @ upper.T + elbow[:3, 3]
    cloth = drape[yoke_start:] + RIG.offset[RIG.index["elbow." + sign]]
    cloth += (1 - weight[yoke_start:]) * (cloth @ twist.T - cloth)
    p[yoke_start:] = bend(cloth, d, span=0.022, clearance=0.008) @ lift.T + shoulder[:3, 3]
    return surface(p, COAT, M.FABRIC, closed=True)


@lru_cache(maxsize=1)
def trim_rings():
    return merge(
        [
            hoop((0, 0, -0.106), 0.06, 0.005, GOLD, M.FABRIC),
            hoop((0, 0, -0.118), 0.059, 0.0024, "81e1bd", M.FABRIC),
        ]
    )


def cuff_frame(pose, sign):
    matrix = pose.matrix("foreTwist." + sign)
    matrix[:3, 3] = pose.point("elbow." + sign)
    return matrix


@lru_cache(maxsize=1)
def cuff():
    # A row of alternating diamonds and knots on the turned fastening.
    pieces = []
    for i in range(8):
        middle = np.pi * i / 4
        if i % 2:
            point = (0.049 * np.sin(middle), -0.049 * np.cos(middle), -0.195)
            pieces.append(ball(point, 0.0026, "f0b251", M.METAL, n=8))
            continue
        a = middle + np.array([0, 0.19, 0, -0.19, 0])
        z = np.array([0.013, 0, -0.013, 0, 0.013]) - 0.195
        path = xyz(0.0492 * np.sin(a), -0.0492 * np.cos(a), z)
        pieces.append(tube(path, 0.00133, "eeb869", M.FABRIC, n=7, steps=21))
    return merge(
        [
            *pieces,
            ball((0, 0, -0.224), (0.043, 0.043, 0.036), CUFF, M.FABRIC, n=24),
            loft(
                [
                    (-0.235, 0.043, 0.045),
                    (-0.218, 0.049, 0.049),
                    (-0.164, 0.049, 0.049),
                    (-0.16, 0.048, 0.048),
                ],
                CUFF,
            ),
            hoop((0, 0, -0.218), 0.05, 0.0039, GOLD, M.FABRIC),
            hoop((0, 0, -0.173), 0.05, 0.004, "a8e8d1", M.FABRIC),
        ]
    )


@lru_cache(maxsize=2)
def palm(side):
    # The metacarpals broaden towards the knuckles. Cup the hand and
    # sculpt the two muscle pads into the same surface as the wrist.
    z, rx, ry = spline(
        [
            (-0.102, 0.004, 0.003),
            (-0.093, 0.029, 0.009),
            (-0.085, 0.042, 0.013),
            (-0.068, 0.045, 0.018),
            (-0.046, 0.043, 0.020),
            (-0.022, 0.035, 0.021),
            (0, 0.030, 0.023),
            (0.023, 0.031, 0.023),
        ],
        67,
    ).T[:, :, None]
    theta = np.linspace(-np.pi, np.pi, 113)[None]
    x = rx * np.sin(theta)
    y = -ry * np.cos(theta)
    u = side * x
    v = -z
    muscle = np.exp(-(((u - 0.022) / 0.016) ** 2 + ((v - 0.038) / 0.031) ** 2))
    edge = np.exp(-(((u + 0.029) / 0.015) ** 2 + ((v - 0.044) / 0.029) ** 2))
    base = np.exp(-(((v - 0.078 + 0.17 * u) / 0.009) ** 2))
    inside = np.maximum(0, np.cos(theta))
    y -= inside * (0.009 * muscle + 0.005 * edge + 0.003 * base)
    y -= (u / 0.043) ** 2 * np.minimum(0.006, v * 0.12).clip(0)
    # Curved transverse crease, life line and two faint wrist folds.
    fold = np.exp(-(((v - 0.067 + 0.115 * u + 5 * u * u) / 0.00125) ** 2))
    fold += np.exp(-(((u - 0.008 - 14 * (v - 0.045) ** 2) / 0.0014) ** 2)) * np.exp(
        -(((v - 0.043) / 0.024) ** 4)
    )
    fold += 0.6 * np.exp(-(((v - 0.005 + u * 0.039) / 0.001) ** 2))
    y += 0.00054 * fold * inside
    # Blend thumb web into the heel of the hand. Low ridges follow the
    # metacarpals over the back of the hand as far as the wrist.
    web = np.exp(-(((u - 0.039) / 0.012) ** 2 + ((v - 0.042) / 0.025) ** 2))
    x += 0.0071 * side * web
    y -= 0.011 * web
    tendons = sum(
        np.exp(-(((u - lane * (0.012 + v * 0.123)) / 0.00473) ** 2)) for lane in (-1.5, -0.5, 0.5, 1.5)
    )
    tendons *= np.exp(-(((v - 0.043) / 0.030) ** 2))
    y += 0.00155 * tendons * np.maximum(0, -np.cos(theta))
    base = rgb(SKIN) + inside[..., None] * np.array([0.137, 0.081, 0.052])
    base = base + (edge + web + muscle)[..., None] * np.array([0.038, -0.018, -0.009])
    tint = base * (1 - 0.23 * fold[..., None] * inside[..., None])
    return surface(xyz(x, y, z), tint, M.SKIN, closed=True)


@lru_cache(maxsize=1)
def nail():
    u = np.linspace(-1, 1, 21)[None]
    v = np.linspace(0, 1, 19)[:, None]
    x = u * (0.626 - 0.092 * (1 - v) ** 3)
    y = 0.704 + 0.226 * (1 - u * u) - 0.16 * (v - 0.47) ** 2
    z = 1.643 - 1.55 * v + 0.216 * u * u * (2 * v - 1)
    color = rgb("dc886e") + (rgb("ffdab5") - rgb("dc886e")) * np.clip((v - 0.79) * 7, 0, 1)[..., None]
    color += np.array([0.1, 0.065, 0.041]) * np.exp(-(((v - 0.12) / 0.095) ** 2))[..., None]
    return surface(xyz(x, y, z), color, M.SKIN)


def hand(pose, sign, footprints=None):
    suffix = "." + sign
    side = 1 if sign == "L" else -1
    skin = palm(side).moved(pose.matrix("wrist" + suffix))
    if sign == "L" and footprints is not None:
        # Keep tiny contact shadows inside the skin pass. They dissipate
        # as each foot lifts between steps. Never edit the cached hand.
        shade = np.zeros(len(skin.vertices))
        up = -pose.matrix("wrist.L")[:3, 1]
        for tip in footprints:
            relative = skin.vertices[:, :3] - tip
            height = relative @ up
            lateral = np.maximum(0, np.sum(relative**2, axis=1) - height**2)
            shade += np.exp(-lateral / 0.00242**2 - (height / 0.0019) ** 2)
        skin.vertices[:, 6:9] *= 1 - 0.67 * np.minimum(1, shade)[:, None]
    parts = [skin]
    # Loft a single continuous surface per digit. Transport from the nail
    # backwards so the fleshy pads and transverse creases always face inward.
    paths, nail_axes = [], []
    radii = np.array([0.00864, 0.00894, 0.00843, 0.00747, 0.01092])
    for digit, size in zip((*FINGERS, "thumb"), radii, strict=True):
        thumb = digit == "thumb"
        base = "palm" if thumb else digit + "Base"
        a, b, c, d = [pose.point(digit + k + suffix) for k in ("1", "2", "3", "Tip")]
        axes = pose.matrix(digit + "3" + suffix)
        axes[:3, 3] = d
        if thumb:
            axes = axes @ transform(rot=(0, 0, -side * 43))
        nail_axes.append(axes[:3, 1])
        parts.append(nail().moved(axes @ transform(scale=size)))
        anchor = pose.point(base + suffix)
        if thumb:
            anchor += (a - anchor) * 0.47
        paths.append(
            [
                anchor,
                a * 0.72 + anchor * 0.28,
                a,
                a * 0.51 + b * 0.49,
                b,
                b * 0.51 + c * 0.49,
                c,
                c * 0.32 + d * 0.68,
                d,
                d - size * 0.631 * axes[:3, 2],
                d - size * 0.832 * axes[:3, 2],
            ]
        )
    paths = spline(np.swapaxes(paths, 0, 1), 81).swapaxes(0, 1)
    back, across = frames(paths[:, ::-1], normal=nail_axes)
    back = back[:, ::-1, None, :]
    across = across[:, ::-1, None, :]
    a = np.linspace(-np.pi, np.pi, 25)[None]
    u = np.linspace(0, 10, paths.shape[1])[:, None]
    pad = np.maximum(0, np.cos(a))
    width = spline([0.0, 1.063, 1.293, 1.094, 1.165, 1.008, 1.026, 1.008, 0.95, 0.604, 0.0], len(u))
    width = width[:, None]
    bump = np.exp(-(((u - 3.99) / 0.44) ** 2)) + 0.71 * np.exp(-(((u - 6) / 0.36) ** 2))
    fold = sum(
        np.exp(-(((u - v - 0.11 * np.sin(a) ** 2) / span) ** 2))
        for v, span in ((2.39, 0.079), (3.85, 0.097), (4.11, 0.066), (6.07, 0.083))
    )
    fold *= pad**2
    pulp = 0.171 * np.exp(-(((u - 7.72) / 0.87) ** 2))
    profile = (0.881 + 0.06 * bump + pulp * pad - 0.129 * fold) * width
    across_offset = across * (np.sin(a) * width)[..., None]
    depth = back * (np.cos(a) * profile)[..., None]
    points = paths[:, :, None, :] + radii[:, None, None, None] * (across_offset - depth)
    pink = np.minimum(1, bump * 0.63 + 4 * pulp + np.clip((u - 7) / 3, 0, 1))
    dye = rgb(SKIN) + np.array([0.129, 0.064, 0.04]) * pad[..., None]
    dye = dye + np.array([0.059, -0.022, -0.005]) * pink[..., None]
    dye *= 1 - 0.46 * fold[..., None]
    parts.extend(surface(grid, dye, M.SKIN, closed=True) for grid in points)
    return merge(parts)


def traveller(acting, t, footprints=None):
    pose = acting.pose
    pelvis = pose.matrix("pelvis")
    pieces = [
        portrait(pose, acting.face, t, PUPIL.at(t)),
        coat().deform(pose),
        satchel().moved(satchel_frame(pose)),
        scarf(t, pose),
        tube(
            [pose.point("chest"), pose.point("neck"), pose.point("head")],
            [0.086, 0.055, 0.064],
            SKIN,
            M.SKIN,
            n=25,
            steps=15,
        ),
        ball((0, 0, -0.029), (0.139, 0.087, 0.114), PANTS, M.FABRIC, n=28).moved(pelvis),
    ]
    for side, sign in SIDES:
        s = "." + sign
        pieces.extend(
            [
                arm(pose, side, sign),
                trim_rings().moved(pose.matrix("shoulder" + s)),
                cuff().moved(cuff_frame(pose, sign)),
                hand(pose, sign, footprints),
                boot().moved(pose.matrix("ankle" + s)),
            ]
        )
        hip, knee, ankle = (pose.point(j + s) for j in ("hip", "knee", "ankle"))
        leg = [
            hip,
            hip * 0.69 + knee * 0.31,
            hip * 0.32 + knee * 0.68,
            knee,
            knee * 0.61 + ankle * 0.39,
            knee * 0.28 + ankle * 0.72,
            ankle,
        ]
        pieces.append(
            tube(leg, [0.059, 0.074, 0.071, 0.059, 0.061, 0.046, 0.04], PANTS, M.FABRIC, n=20, steps=26)
        )
        pieces.append(
            tube(
                [ankle, ankle * 0.48 + knee * 0.52, ankle * 0.37 + knee * 0.63],
                [0.052, 0.071, 0.072],
                BOOT,
                M.LEATHER,
                n=21,
                steps=14,
            )
        )
        pieces.append(
            hoop((0, 0, -0.129), 0.073, 0.012, "b45630", M.LEATHER, n=29).moved(pose.matrix("knee" + s))
        )
    return merge(pieces)
