# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Tailoring and rigid fittings around Mira's articulated skeleton."""

from functools import lru_cache

import numpy as np

from fableframe import merge
from fableframe.biped import FINGERS, SIDES
from fableframe.geometry import Material as M
from fableframe.geometry import (
    ball,
    gem,
    hoop,
    rgb,
    rings,
    spline,
    surface,
    transform,
    tube,
    xyz,
)
from fableframe.groom import frames

from .performance import RIG, satchel_frame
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
    skirt = 0.924 * smooth(-z / 0.104) * (1 - 0.075 * pinned)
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
    # A continuous fold around the neck. Warp both the height and the
    # cross-section so that the raised layers roll towards the pin.
    a = np.linspace(-np.pi, np.pi, 115)
    v = np.linspace(0, 1, 63)[:, None]
    twist = 0.35 * np.sin(1.59 + a + v * 3.1)
    fold = v * 3.74 + 0.105 * np.sin(a + v * 1.52) + twist * 0.24
    puff = 0.009 * np.sin(2 * np.pi * fold) - 0.002 * np.cos(4 * np.pi * fold - 0.67)
    drop = np.sin(np.pi * v) ** 0.47
    radius = 0.132 + 0.015 * drop - 0.047 * v + puff * drop
    y_radius = 0.111 + 0.031 * drop - 0.039 * v + puff * drop
    z = (
        -0.024
        + 0.113 * v
        + 0.019 * np.sin(a + v * 2)
        - 0.018 * np.cos(a + 0.13)
        + 0.007 * np.sin(2 * a - v)
    )
    x = radius * np.sin(a)
    y = 0.01 - y_radius * np.cos(a)
    dye = rgb("ae211d") + (rgb("fa5d25") - rgb("ae211d")) * v[..., None]
    weave = ((0.85 + 0.22 * np.sin(fold * 2 * np.pi)) * (1 + 0.07 * np.sin(11 * a)))[..., None]
    dye = dye * weave
    pieces = [surface(xyz(x, y, z), dye, M.FABRIC, closed=True)]
    for j in (53, 56):
        points = xyz(x[j], y[j], z[j])
        pieces.append(tube(points, 0.0023, "f6a046", M.FABRIC, n=6))

    pieces.extend(
        [
            ball(
                (0.059, -0.107, 0.007), (0.052, 0.046, 0.04), "cb3527", M.FABRIC, n=27, rot=(-5, 20, 7)
            ),
            ball((0.061, -0.148, 0.006), (0.036, 0.012, 0.036), GOLD, M.METAL, n=24),
            hoop((0.061, -0.157, 0.006), 0.025, 0.003, "ffdd88", M.METAL, rot=(90, 0, 0), n=28),
            gem((0.061, -0.166, 0.006), (0.023, 0.011, 0.023), "149e9e"),
        ]
    )
    return merge(pieces)


def scarf(t, pose):
    parts = [collar()]
    # The scarf is pinned at the nape, the free end lags a travelling wave.
    for j in range(2):
        u = np.linspace(0, 1, 29)[:, None]
        v = np.linspace(-1, 1, 7)
        phase = 5.1 * t - 4.7 * u + j * 1.14
        x = -0.063 - u * (0.321 + 0.062 * j) + 0.057 * u * np.sin(phase)
        y = 0.075 + u * (0.24 - 0.084 * j) + 0.055 * u * np.cos(phase + 2)
        z = 0.004 + 0.115 * np.sin(4 * u) - u * (0.184 + 0.13 * j) + u * 0.037 * np.sin(phase)
        z += 0.023 * (1 - abs(u - 0.72))
        p = xyz(x + v * 0.013, y + v * 0.012, z + 0.046 * v * (1 - 0.20 * u) + 0.007 * np.cos(v * 5.7))
        parts.append(surface(p, "e04021" if j == 0 else CAPE, M.FABRIC))
        parts.extend(tube(edge, 0.0038, GOLD, M.FABRIC, n=6) for edge in (p[:, 0], p[:, -1]))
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
def arm(side):
    # Sew the sleeve onto a sloping shoulder yoke, in bind coordinates.
    # The arm can pivot without lifting the entire seam off the coat.
    profile = [
        (-0.287, 0.046, 0.048),
        (-0.26, 0.051, 0.049),
        (-0.209, 0.055, 0.054),
        (-0.157, 0.054, 0.056),
        (-0.104, 0.058, 0.058),
        (-0.063, 0.065, 0.064),
        (-0.023, 0.069, 0.069),
        (0.011, 0.064, 0.065),
        (0.029, 0.049, 0.051),
        (0.038, 0.031, 0.039),
        (0.04, 0.003, 0.003),
    ]
    z, rx, ry = spline(profile, 51).T[:, :, None]
    a = np.linspace(-np.pi, np.pi, 69)
    weight = np.clip((z + 0.087) / 0.137, 0, 1)
    fold = 0.0038 * np.sin(76 * z + np.sin(2 * a) * 1.2) * np.exp(-(((z + 0.231) / 0.036) ** 2))
    wrinkle = 0.0018 * np.sin(4 * a + 11 * z) + fold
    dx = (rx + wrinkle) * np.sin(a)
    x = dx - side * 0.046 * weight**2
    y = -(ry + wrinkle) * np.cos(a)
    height = z - side * dx * weight * 0.44
    mesh = merge(
        [
            surface(xyz(x, y, height), COAT, M.FABRIC, closed=True),
            hoop((0, 0, -0.106), 0.06, 0.005, GOLD, M.FABRIC),
            hoop((0, 0, -0.118), 0.059, 0.0024, "81e1bd", M.FABRIC),
        ]
    )
    x, _, z = mesh.vertices[:, :3].T
    # Upper portion follows the clavicle. Below the trim follow the humerus.
    w = np.clip((z + 0.082 - side * x * 0.347) / 0.124, 0, 1)
    w = w * w * (3 - 2 * w)
    name = "shoulder." + ("R" if side < 0 else "L")
    return RIG.skin(
        mesh.place(RIG.bind[RIG.index[name]]),
        {name: 1 - w, ("clavicle.R" if side < 0 else "clavicle.L"): w},
    )


@lru_cache(maxsize=1)
def sleeve():
    return merge(
        [
            ball((0, 0, -0.224), (0.043, 0.043, 0.036), CUFF, M.FABRIC, n=24),
            loft(
                [
                    (-0.239, 0.041, 0.039),
                    (-0.201, 0.047, 0.044),
                    (-0.145, 0.046, 0.046),
                    (-0.069, 0.054, 0.055),
                    (-0.012, 0.051, 0.052),
                    (0.014, 0.048, 0.05),
                    (0.046, 0.032, 0.032),
                    (0.055, 0.002, 0.002),
                ],
                COAT,
            ),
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
        portrait(pose, acting.face, t),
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
                arm(side).deform(pose),
                sleeve().moved(pose.matrix("elbow" + s)),
                ball(pose.point("elbow" + s), (0.049, 0.049, 0.049), COAT, M.FABRIC, n=22),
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
