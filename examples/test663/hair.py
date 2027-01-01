# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Brin's waved chestnut crop and King Mallow's curling beard."""

from functools import lru_cache
from math import cos, pi, sin

import numpy as np

from fableframe.geometry import Material as M
from fableframe.geometry import merge, rgb, surface, xyz
from fableframe.groom import lock

from .actors import BRIN, KING, KNIGHT, MALLOW
from .brin import shape
from .wardrobe import gradient


class Groom:
    def __init__(self, king=False):
        self.king = king
        self.groups = {}
        self.seed = 586 if king else 127
        self.rng = np.random.default_rng(self.seed)

    def wave(
        self, joint, path, width, *, normal=(0, -1, 0.2), twist=None, tint=None, density=1.0, flat=0.68
    ):
        self.seed += 1
        if tint is None:
            palette = (
                ["2e1837", "371d47", "402254", "512455", "3f1b49"]
                if self.king
                else ["4a201c", "65281c", "4b1f1b", "58231d", "74301e", "57211b"]
            )
            tint = self.rng.choice(palette)
        if twist is None:
            twist = self.rng.uniform(-1.24, 1.24)
        if self.king and joint.startswith("beard"):
            path = np.array(path, dtype=float)
            path[:, 2] -= np.minimum(path[:, 2] + 0.69, 0) * 0.179
            width *= 0.936
        part = lock(
            path,
            width,
            tint,
            seed=self.seed,
            normal=normal,
            twist=twist,
            flat=flat,
            steps=21 + round(10 * density),
            strands=round(18 * density),
            clumps=round(2 + 4 * density),
        )
        self.groups.setdefault(joint, []).append(part)

    def bind(self):
        skeleton, body = (KING, MALLOW) if self.king else (KNIGHT, BRIN)
        head = skeleton.bind[skeleton.index["head"]]
        skins = []
        for name, group in self.groups.items():
            root, sep, side = name.partition(".")
            tip = root + "Tip" + sep + side
            mesh = merge(group).place(head, scale=body.head_radius)
            distance = mesh.vertices[:, 10]
            end = gradient(distance, 0.426, 0.937)
            anchor = 1 - gradient(distance, 0.023, 0.562)
            end *= 1 - anchor
            parent = "jaw" if name.startswith("beard") else "head"
            skins.append(
                skeleton.skin(mesh, {parent: anchor, name: np.maximum(0, 1 - anchor - end), tip: end})
            )
        return skins


def scalp():
    """A fitted hairline behind the curls, with exposed ears and a low nape."""
    theta = np.linspace(-np.pi, np.pi, 128)
    u = np.linspace(0, 1, 39)[:, None]
    z0 = np.interp(
        abs(theta),
        [0, 0.61, 0.858, 1.128, 1.43, 1.78, 2.104, np.pi],
        [0.577, 0.493, 0.338, -0.088, -0.003, -0.012, -0.477, -0.731],
    )
    z0 += 0.032 * np.cos(8 * theta) + 0.017 * np.sin(29 * theta)
    z = z0 + (1.142 - z0) * np.sin(0.5 * pi * u)
    width, depth, off = shape(z)
    amplitude = 1.018 + 0.12 * np.sin(u * 2.15) + 0.018 * np.sin(17 * theta + 5 * u)
    x = width * amplitude * np.sin(theta)
    y = off - depth * amplitude * np.cos(theta)
    z = z + 0.089 * u
    c = rgb("37161a") * (0.81 + 0.24 * np.cos(theta * 29 + 6 * u))[..., None]
    return surface(xyz(x, y, z), c, M.HAIR, closed=True)


@lru_cache
def crop():
    g = Groom()
    rng = g.rng
    # Short curls at the neck. Each fans from a real spot on the scalp
    # rather than terminating on the entire circumference at one height.
    for j in range(13):
        a = 1.834 + j * (2 * pi - 3.668) / 12
        h = rng.uniform(-0.73, -0.558) + 0.143 * abs(cos(a - pi / 2))
        f = np.array([sin(a), -cos(a), 0])
        b = np.array([cos(a), sin(a), 0])
        drift = rng.uniform(-0.19, 0.175)
        guide = [
            f * r + b * s + [0, 0.05, z]
            for r, s, z in [
                (0.668, 0, 0.39),
                (0.914, -0.073, 0.063),
                (0.89, 0.014, -0.285),
                (0.836, drift, h + 0.127),
                (0.876, drift + 0.086, h),
            ]
        ]
        g.wave("nape", guide, rng.uniform(0.102, 0.161), normal=f, density=0.17, tint="421b1a")
    # Uneven, swept-back waves over the ear. The front pair breaks into
    # short sideburns and the upper pair loops out past the silhouette.
    for side, sign in [(-1, ".R"), (1, ".L")]:

        def temple(curve, width, **kw):
            g.wave(
                "temple" + sign,
                np.asarray(curve) * [side, 1, 1],
                width,
                normal=(side, -0.55, 0.18),
                **kw,
            )

        temple(
            [
                (0.581, -0.287, 0.63),
                (0.773, -0.496, 0.471),
                (0.819, -0.437, 0.254),
                (0.835, -0.373, 0.042),
                (0.886, -0.284, -0.072),
                (0.83, -0.31, -0.176),
            ],
            0.113,
            tint="4b1e19",
            density=0.81,
            flat=0.61,
        )
        temple(
            [
                (0.591, -0.39, 0.766),
                (0.726, -0.581, 0.508),
                (0.823, -0.511, 0.323),
                (0.879, -0.472, 0.117),
                (0.822, -0.418, -0.024),
            ],
            0.116,
            density=0.73,
        )
        for k in range(5):
            y = 0.612 - k * 0.181
            h = 0.533 + 0.146 * cos(k * 1.564 + side * 0.4)
            x = 0.837 + 0.154 * sin(k * 0.666)
            temple(
                [
                    (0.41, y - 0.205, 0.868),
                    (0.741, y - 0.074, h + 0.167),
                    (0.921, y, h),
                    (x, y + 0.146, h - 0.289),
                    (x - 0.03, y + 0.19, h - 0.49),
                    (x + 0.063, y + 0.327, h - 0.539),
                ],
                rng.uniform(0.148, 0.212),
                density=0.409,
                tint=rng.choice(["49201a", "491e1a", "64291e"]),
            )
        temple(
            [
                (0.491, -0.313, 0.73),
                (0.802, -0.491, 0.649),
                (0.954, -0.252, 0.573),
                (1.021, -0.131, 0.338),
                (0.997, -0.273, 0.185),
                (0.947, -0.209, 0.033),
                (1.016, -0.078, 0.009),
            ],
            0.14,
            twist=1.22 * side,
            density=0.797,
        )
        temple(
            [
                (0.621, -0.358, 0.831),
                (0.791, -0.49, 0.674),
                (0.881, -0.397, 0.505),
                (0.948, -0.287, 0.437),
                (1.098, -0.203, 0.473),
                (1.133, -0.291, 0.602),
            ],
            0.173,
            twist=-0.63 * side,
            density=0.93,
        )
        temple(
            [
                (0.617, -0.39, 0.768),
                (0.812, -0.648, 0.512),
                (0.902, -0.572, 0.33),
                (0.997, -0.401, 0.261),
                (1.094, -0.417, 0.276),
            ],
            0.123,
            density=0.81,
        )
    # Back and crown. Soft offset peaks and curls break up the outer contour.
    for j in range(12):
        a = (j / 11 - 0.5) * 2.77
        d = np.array([sin(a), cos(a), 0])
        b = np.array([cos(a), -sin(a), 0])
        h = rng.uniform(1.05, 1.251) - abs(a) * 0.14
        turn = rng.uniform(-0.327, 0.314)
        path = [
            r * d + x * b + [0, 0, z]
            for x, r, z in [
                (-0.079, 0.057, 0.978),
                (0.062, 0.364, h),
                (0.026, 0.772, h - 0.237),
                (turn, 0.954, h - 0.536),
                (turn + 0.047, 0.987, h - 0.656),
                (turn + 0.217, 1.074, h - 0.678),
            ]
        ]
        g.wave("crest", path, rng.uniform(0.131, 0.218), density=0.352, normal=(*d[:2], 1))
    # Hand-combed forehead: an open center curl and a kick over the right brow.
    g.wave(
        "fringe",
        [
            (0.02, -0.476, 0.772),
            (0.103, -0.702, 0.822),
            (0.239, -0.878, 0.631),
            (0.314, -0.923, 0.496),
            (0.415, -0.854, 0.422),
            (0.527, -0.813, 0.487),
        ],
        0.138,
        tint="54241c",
        twist=0.914,
        density=0.77,
    )
    g.wave(
        "fringe",
        [
            (0.307, -0.433, 0.886),
            (0.206, -0.756, 0.915),
            (0.113, -0.948, 0.721),
            (0.004, -1.013, 0.502),
            (-0.163, -1.016, 0.428),
            (-0.317, -0.947, 0.481),
            (-0.339, -0.858, 0.624),
        ],
        0.147,
        tint="6b2b1d",
        twist=1.6,
        density=1.52,
    )
    g.wave(
        "fringe",
        [
            (0.25, -0.472, 1.013),
            (0.108, -0.815, 0.934),
            (-0.111, -0.97, 0.777),
            (-0.317, -0.933, 0.566),
            (-0.523, -0.861, 0.492),
            (-0.606, -0.784, 0.558),
            (-0.592, -0.761, 0.67),
        ],
        0.158,
        tint="50201c",
        twist=-1.24,
        density=1.25,
    )
    g.wave(
        "fringe",
        [
            (0.33, -0.434, 1.032),
            (0.089, -0.759, 1.08),
            (-0.121, -0.968, 0.946),
            (-0.29, -1.043, 0.796),
            (-0.449, -0.939, 0.741),
            (-0.693, -0.813, 0.56),
            (-0.739, -0.697, 0.297),
        ],
        0.172,
        tint="642417",
        twist=0.61,
        density=1.66,
    )
    g.wave(
        "fringe",
        [
            (0.248, -0.457, 0.935),
            (0.31, -0.659, 1.049),
            (0.509, -0.886, 0.908),
            (0.52, -0.934, 0.717),
            (0.465, -0.951, 0.536),
            (0.536, -0.879, 0.388),
            (0.649, -0.806, 0.437),
        ],
        0.143,
        tint="4a1b18",
        twist=-1.57,
        density=1.38,
    )
    g.wave(
        "fringe",
        [
            (0.218, -0.512, 1.082),
            (0.425, -0.775, 1.03),
            (0.601, -0.805, 0.852),
            (0.699, -0.836, 0.646),
            (0.841, -0.688, 0.506),
            (0.974, -0.613, 0.538),
            (1.01, -0.471, 0.688),
        ],
        0.158,
        tint="72321e",
        twist=1.12,
        density=1.17,
    )
    g.wave(
        "fringe",
        [
            (0.204, -0.451, 1.01),
            (-0.05, -0.651, 1.136),
            (-0.381, -0.832, 0.98),
            (-0.58, -0.909, 0.765),
            (-0.771, -0.663, 0.714),
            (-1.005, -0.584, 0.568),
            (-1.014, -0.484, 0.402),
        ],
        0.164,
        twist=1.414,
        density=1.1,
    )
    g.wave(
        "fringe",
        [
            (-0.17, -0.321, 1.13),
            (-0.443, -0.613, 1.089),
            (-0.674, -0.649, 0.983),
            (-0.786, -0.677, 0.792),
            (-0.974, -0.659, 0.69),
            (-1.122, -0.519, 0.737),
            (-1.118, -0.448, 0.866),
        ],
        0.177,
        twist=-1.033,
        density=1.16,
    )
    for j in range(7):
        x = -0.751 + 0.233 * j
        direction = -1 if j < 4 else 1
        h = 1.291 - 0.523 * x * x + rng.uniform(-0.06, 0.091)
        g.wave(
            "crest",
            [
                (x * 0.57, 0.267, 0.854),
                (x * 0.823, 0.089, h - 0.147),
                (x, -0.215, h),
                (x + 0.125 * direction, -0.396, h - 0.038),
                (x + 0.219 * direction, -0.496, h - 0.183),
                (x + 0.379 * direction, -0.427, h - 0.136),
            ],
            rng.uniform(0.175, 0.237),
            normal=(0, -0.54, 1),
            density=0.762,
            twist=0.97 * direction,
        )
    g.wave(
        "crest",
        [
            (0.297, 0.113, 1.03),
            (0.139, -0.223, 1.274),
            (-0.062, -0.336, 1.396),
            (-0.268, -0.429, 1.351),
            (-0.424, -0.506, 1.22),
            (-0.534, -0.468, 1.203),
        ],
        0.11,
        normal=(0, -0.47, 0.9),
        tint="642d1c",
        twist=1.103,
        density=1.26,
    )
    g.wave(
        "crest",
        [
            (0.127, -0.133, 1.148),
            (-0.029, -0.452, 1.294),
            (-0.279, -0.667, 1.215),
            (-0.511, -0.784, 1.067),
            (-0.752, -0.807, 0.995),
            (-0.883, -0.717, 1.061),
        ],
        0.148,
        normal=(0, -0.642, 0.82),
        tint="68281a",
        twist=-1.066,
        density=1.137,
    )
    return scalp(), g.bind()


@lru_cache
def beard():
    """Sideburns roll away from the cheeks. The goatee follows the moving jaw."""
    g = Groom(True)
    for k, suffix in [(-1, ".R"), (1, ".L")]:

        def curl(path, width, sideburn=False, **options):
            name = "whisker" if sideburn else "beard"
            g.wave(
                name + suffix, np.asarray(path) * [k, 1, 1], width, normal=(0.67 * k, -1, 0), **options
            )

        # Each curl has a different rhythm. Let the ear and earring read in silhouette.
        curl(
            [
                (0.716, -0.377, 0.327),
                (0.809, -0.465, 0.186),
                (0.853, -0.526, 0.018),
                (0.973, -0.467, -0.096),
                (1.068, -0.371, -0.062),
                (1.079, -0.292, 0.017),
            ],
            0.143,
            True,
            twist=1.49 * k,
            density=0.88,
            tint="442051",
        )
        curl(
            [
                (0.725, -0.383, 0.162),
                (0.811, -0.57, 0.026),
                (0.856, -0.599, -0.121),
                (1.003, -0.499, -0.212),
                (1.054, -0.442, -0.293),
                (1.006, -0.416, -0.395),
            ],
            0.146,
            True,
            twist=-0.83 * k,
            density=0.97,
            tint="542659",
        )
        curl(
            [
                (0.769, -0.398, -0.016),
                (0.894, -0.456, -0.143),
                (0.991, -0.42, -0.299),
                (1.036, -0.338, -0.433),
                (1.195, -0.202, -0.463),
                (1.23, -0.216, -0.357),
            ],
            0.164,
            True,
            twist=0.962 * k,
            density=0.81,
        )
        curl(
            [
                (0.75, -0.53, -0.196),
                (0.805, -0.64, -0.32),
                (0.959, -0.593, -0.411),
                (1.128, -0.418, -0.519),
                (1.145, -0.321, -0.642),
                (1.037, -0.387, -0.713),
            ],
            0.172,
            True,
            density=0.84,
        )
        curl(
            [
                (0.704, -0.526, -0.264),
                (0.824, -0.592, -0.412),
                (0.852, -0.499, -0.578),
                (1.021, -0.384, -0.69),
                (1.181, -0.33, -0.651),
            ],
            0.204,
            True,
            twist=1.3 * k,
            density=0.61,
        )
        curl(
            [
                (0.661, -0.579, -0.403),
                (0.696, -0.704, -0.53),
                (0.821, -0.603, -0.664),
                (0.899, -0.437, -0.761),
                (1.048, -0.346, -0.793),
                (1.113, -0.405, -0.881),
            ],
            0.206,
            density=0.564,
        )
        curl(
            [
                (0.527, -0.667, -0.482),
                (0.587, -0.757, -0.606),
                (0.768, -0.697, -0.734),
                (0.834, -0.572, -0.863),
                (0.936, -0.449, -0.942),
                (0.986, -0.407, -0.912),
            ],
            0.174,
            density=0.88,
            twist=-1.145 * k,
        )
        curl(
            [
                (0.477, -0.593, -0.584),
                (0.509, -0.753, -0.743),
                (0.663, -0.682, -0.838),
                (0.785, -0.631, -0.884),
                (0.832, -0.52, -0.989),
                (0.747, -0.39, -1.094),
            ],
            0.217,
            density=0.756,
            twist=0.948 * k,
        )
        curl(
            [
                (0.442, -0.702, -0.615),
                (0.492, -0.834, -0.749),
                (0.628, -0.776, -0.81),
                (0.691, -0.68, -0.923),
                (0.627, -0.666, -1.01),
                (0.533, -0.712, -1.033),
            ],
            0.125,
            density=1.06,
            twist=-1.232 * k,
            tint="62275e",
        )
        curl(
            [
                (0.311, -0.658, -0.662),
                (0.417, -0.808, -0.79),
                (0.442, -0.821, -0.927),
                (0.521, -0.728, -1.085),
                (0.681, -0.624, -1.157),
                (0.75, -0.523, -1.123),
            ],
            0.193,
            density=0.85,
        )
        curl(
            [
                (0.233, -0.702, -0.697),
                (0.301, -0.859, -0.857),
                (0.253, -0.824, -1.005),
                (0.357, -0.754, -1.134),
                (0.526, -0.686, -1.178),
                (0.581, -0.637, -1.262),
            ],
            0.166,
            density=0.849,
            twist=1.312 * k,
        )
        curl(
            [
                (0.097, -0.736, -0.752),
                (0.141, -0.822, -0.904),
                (0.212, -0.893, -1.01),
                (0.19, -0.839, -1.141),
                (0.237, -0.775, -1.233),
                (0.31, -0.753, -1.215),
            ],
            0.167,
            density=0.697,
            twist=0.712 * k,
        )
    g.wave(
        "beard",
        [
            (0.002, -0.689, -0.712),
            (0.027, -0.841, -0.918),
            (-0.038, -0.835, -1.129),
            (0.083, -0.64, -1.308),
            (0.004, -0.51, -1.409),
        ],
        0.197,
        twist=-1.34,
        density=0.77,
    )
    g.wave(
        "beard",
        [
            (-0.13, -0.783, -0.76),
            (-0.076, -0.891, -0.862),
            (0.031, -0.976, -0.922),
            (0.084, -0.969, -1.023),
            (0.032, -0.946, -1.18),
            (-0.054, -0.834, -1.254),
            (-0.091, -0.733, -1.231),
        ],
        0.132,
        density=1.12,
        twist=0.943,
        tint="62265b",
    )
    g.wave(
        "beard",
        [
            (0.174, -0.759, -0.755),
            (0.131, -0.904, -0.858),
            (0.042, -0.907, -0.951),
            (-0.038, -0.945, -1.075),
            (-0.007, -0.858, -1.195),
            (0.093, -0.772, -1.233),
        ],
        0.111,
        density=0.896,
        twist=1.304,
        tint="491852",
    )
    return g.bind()
