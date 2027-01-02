# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Facial controls and inset surfaces in head space. A unit is one head radius."""

from dataclasses import dataclass
from functools import lru_cache
from math import atan2, degrees

import numpy as np

from fableframe.geometry import Material as M
from fableframe.geometry import fair_corners, rgb, surface, tube, tubes, xyz


def bump(x, z, cx, cz, width, height):
    return np.exp(-(((x - cx) / width) ** 2 + ((z - cz) / height) ** 2))


def blend(a, b, t):
    return a + (b - a) * np.asarray(t)[..., None]


def ramp(lo, hi, t):
    u = np.clip((t - lo) / (hi - lo), 0, 1)
    return u * u * (3 - 2 * u)


class FacePose:
    """Read the actual parent-space joint transforms, including manual overrides."""

    def __init__(self, actor):
        self.king = actor.king
        self.pose = actor.pose
        self.opening = np.clip(self.angle("jaw") / (10.5 if actor.king else 8.6), 0, 1)
        self.mood = np.clip(0.5 + (self.angle("cheek", 1) + self.angle("cheek", -1)) / 24, 0, 1)

    def axes(self, bone, side=0):
        name = bone + (".R" if side < 0 else ".L" if side > 0 else "")
        return self.pose.local[self.pose.skeleton.index[name], :3, :3]

    def angle(self, bone, side=0):
        m = self.axes(bone, side)
        return degrees(atan2(m[2, 1], m[2, 2]))

    def pair(self, bone, u):
        """Blend the two independent drives smoothly across the centerline."""
        a, b = self.angle(bone, -1), self.angle(bone, 1)
        return a + (b - a) * ramp(-0.36, 0.36, u)


@dataclass
class Rim:
    """The actual perimeter of a patch removed from the skull grid."""

    points: np.ndarray
    normals: np.ndarray
    color: np.ndarray
    u: np.ndarray
    v: np.ndarray

    def close(self, x, z, depth, color, sculpt, amount=None, *, vertical=None):
        """Ease into the skull and share its exact boundary normals."""
        if amount is None:
            amount = np.linspace(0, 1, 13)[:, None]
        s = amount
        ex, ey, ez = self.points.T
        xx = x + (ex - x) * s
        zz = z + (ez - z) * s
        if vertical is not None:
            zz = fair_corners(xx, zz, s, vertical)
        base = sculpt(xx, zz)
        yy = base + (depth - base[0]) * (1 - ramp(0, 1, s))
        yy[-1] = -ey
        p = xyz(xx, -yy, zz)
        colors = blend(color, self.color, ramp(0.04, 0.9, s))
        patch = surface(p, colors, M.SKIN, closed=True)
        end = patch.vertices[-len(x) :]
        if (end[:, 3:6] * self.normals).sum() < 0:
            patch.vertices[:, 3:6] *= -1
        end[:, 3:6] = self.normals
        return patch


def open_features(mesh, theta, z, regions):
    """Cut rectangular windows along whole grid edges for the lids and lips.

    Each loop has a 2D circular parameterization to build new concentric rings
    from the outer skin down to the corner of the eye or inside of the lip.
    """
    loops = []
    rows, cols = len(z), len(theta)
    grid = mesh.vertices.reshape(rows, cols, -1)
    keep = np.ones((rows - 1, cols - 1), bool)
    for left, right, bottom, top in regions:
        x0, x1 = (np.abs(theta - t).argmin() for t in (left, right))
        y0, y1 = (np.abs(z - t).argmin() for t in (bottom, top))
        keep[y0:y1, x0:x1] = False
        perimeter = np.concatenate(
            (
                grid[y0, x0:x1],
                grid[y0:y1, x1],
                grid[y1, x1:x0:-1],
                grid[y1:y0:-1, x0],
                grid[y0, x0 : x0 + 1],
            )
        )
        a = perimeter[:, :3].astype(float)
        # Uniform angular steps along each half of a side avoid skinny
        # triangles near the lacrimal caruncle and corners of the mouth.
        nx, ny = x1 - x0, y1 - y0
        steps = np.repeat([np.pi / (2 * nx), np.pi / (2 * ny)] * 2, [nx, ny, nx, ny])
        phi = np.r_[0, np.cumsum(steps)] - 3 * np.pi / 4
        loops.append(Rim(a, perimeter[:, 3:6], perimeter[:, 6:9], np.cos(phi), np.sin(phi)))
    mesh.faces = mesh.faces.reshape(rows - 1, cols - 1, 2, 3)[keep].reshape(-1, 3)
    return loops


def orbital(side, rig, rim, sculpt):
    """Rounded cornea, sliding lids with a fold, lower waterline and tapered lashes."""
    monster = rig.king
    eye = rig.axes("eye", side)
    look = eye @ np.array([0, -1.0, 0])
    upper = np.clip(-rig.angle("lidTop", side) / 57, 0, 1)
    lower = np.clip(rig.angle("lidBottom", side) / 27, 0, 1)
    tension = rig.angle("cheek", side) / 12
    cx, cz, width = (0.381, -0.002, 0.25) if monster else (0.362, -0.053, 0.218)
    center = side * cx
    lift = 0.045 * rig.mood if monster else 0
    slant = 0.076 - 0.075 * rig.mood if monster else 0.022
    height = (0.162 + 0.033 * tension) if monster else (0.12 + 0.05 * tension)
    drop = (0.126 - 0.024 * tension) if monster else (0.084 + 0.043 * tension)
    follow = look[2] * (0.165 if monster else 0.179)

    def margins(u, arc):
        mid = cz + lift + slant * u
        seam = mid + (-0.066 + 0.42 * follow) * arc
        top = mid + (height * (1 - 0.195 * u) + follow) * arc
        bottom = mid - (drop - 0.405 * follow) * arc
        a = top + (seam - top) * upper
        b = bottom + (seam - bottom) * lower
        return np.maximum(a, b), b

    def cornea(x, z):
        dx = side * x - cx
        dz = z - cz - lift
        if monster:
            return 0.938 - 0.408 * dx - 1.458 * dx**2 - 1.54 * dz**2
        return 0.923 - 0.436 * dx - 1.59 * dx**2 - 1.76 * dz**2

    u, v = side * rim.u, rim.v
    arc = abs(v) ** 1.22
    a, b = margins(u, arc)
    x = side * (cx + u * width)
    top = v >= 0
    z = np.where(top, a, b)
    d = cornea(x, z)
    parts = []
    if upper < 0.99999 or lower < 0.99999:
        s = np.linspace(0, 1, 24)[:, None]
        mid = sum(margins(0, 1)) * 0.5
        xx = center + (x - center) * s
        zz = mid + (z - mid) * s
        dd = cornea(xx, zz)
        # The iris and pupil travel together on a curved surface. Project
        # through the eye joint's own axes to foreshorten a sidelong look.
        pivot = cornea(center, cz + lift) - (0.315 if monster else 0.258)
        local = xyz(xx - center, pivot - dd, zz - cz - lift - (0.014 if monster else 0.018)) @ eye
        radius = 0.164 if monster else 0.126
        uv = local[:, :, (0, 2)] / radius
        color = rgb("d97a15" if monster else "1d7478")
        parts.append(surface(xyz(xx, -dd, zz), color, M.EYE, uv=uv, closed=True))
    # Eyelid skin rolls out over the globe, then settles into the orbital fold.
    sign = np.where(top, 1.0, -1.0)
    mag = 0.78 + 0.22 * arc
    aperture = 0.024 + 0.003 * monster
    advance = aperture * u
    travel = sign * arc * np.where(top, 0.063 + 0.127 * upper, 0.039 + 0.009 * lower)
    x1 = x + side * advance
    z1 = z + travel
    end_depth = sculpt(x1, z1) + np.where(top, 0.003, 0.008) * mag
    t = np.linspace(0, 1, 12)[:, None]
    xx = x + (x1 - x) * t
    zz = z + (z1 - z) * t
    roll = (0.019 + 0.004 * arc) * np.sin(np.pi * t**0.624)
    dep = d + 0.002 + (end_depth - d - 0.002) * t**1.67 + roll
    # The upper lid is warmer; the lower has a soft pink waterline.
    lid = rgb("9546ad" if monster else "dd8468")
    light = rgb("bc569e" if monster else "f7ae89")
    crease = rgb("632d88" if monster else "bf725c")
    tone = blend(lid, light, np.where(top, 0.09, 0.75))
    colors = blend(crease, tone, ramp(0, 0.35, t) * (1 - np.where(top, 0.77, 0.26) * ramp(0.85, 1, t)))
    parts.append(surface(xyz(xx, -dep, zz), colors, M.SKIN, closed=True))
    parts.append(rim.close(x1, z1, end_depth, colors[-1], sculpt))
    if not monster:
        # Keep the exposed waterline narrower towards the tear ducts.
        parts.append(
            tube(xyz(x1, -end_depth - 0.0007, z1), 0.0002 + 0.0029 * arc * top, "ae5a4b", M.SKIN, n=5)
        )

    k = np.linspace(-0.99999, 0.99999, 77)
    arc = np.maximum(0, 1 - k * k) ** 0.61
    xt = side * (cx + k * width)
    hi, lo = margins(k, arc)
    thick = (0.002 + arc * (0.012 + 0.006 * k)) * (1.4 if monster else 1)
    lash = xyz(xt, -cornea(xt, hi) - 0.006, hi + 0.002)
    parts.append(tube(lash, thick, "291231" if monster else "301420", n=9))
    if lower < 0.988:
        parts.append(
            tube(
                xyz(xt, -cornea(xt, lo) - 0.006, lo - 0.002),
                0.001 + arc * 0.0039,
                "67235a" if monster else "bf6e60",
                M.SKIN,
                n=7,
            )
        )
    if not monster:
        rng = np.random.default_rng(900 + side)
        lashes = []
        for i in range(27, 76, 2):
            q = lash[i]
            length = (0.012 + 0.024 * (i / 76) ** 3) * rng.uniform(0.83, 1.31)
            tip = q + np.array(
                [side * (k[i] + 0.22) * length, -0.69 * length, (0.79 - 1.23 * upper) * length]
            )
            mid = q * 0.5 + tip * 0.5 + [0, -0.013, -0.009]
            lashes.append([q, mid, tip])
        parts.append(tubes(lashes, [0.0038, 0.0027, 0.0002], "37161d", n=4, steps=6))
    return parts


def mouth(rig, rim, sculpt):
    """Connect the lip roll to an actual recessed mouth, tongue and curved dental arch."""
    king = rig.king
    jaw = rig.opening
    smile = rig.mood if king else 0
    drive = rig.axes("lipTop")[1, 0] - rig.axes("lipBottom")[1, 0]
    seal = np.clip(drive / (2 * np.sin(np.deg2rad(13))), 0, 1)
    pucker = jaw * (1 - smile) + 0.36 * seal
    width = (
        (0.373 + 0.135 * smile - 0.122 * pucker)
        if king
        else (0.232 - 0.068 * pucker + 0.027 * rig.mood)
    )
    center = (-0.449 + 0.021 * smile) if king else -0.593
    opening = 0.004 + (1 - seal) * (0.077 * smile + (0.19 if king else 0.151) * jaw)
    radius = 0.048 if king else 0.043

    def margins(u, arc):
        corner = rig.pair("lipCorner", u)
        bend = 0.005 * corner + 0.009 if king else 0.0042 * corner - 0.009
        line = center + bend * u * u + u * (0.004 if king else 0.009) - 0.027 * pucker
        up = rig.angle("lipTop") / 6 * (1 - abs(u)) + rig.pair("lipUpper", u) / 6 * abs(u)
        down = rig.angle("lipBottom") / 7 * (1 - abs(u)) + rig.pair("lipLower", u) / 7 * abs(u)
        cupid = 0 if king else 0.0054 * np.exp(-(((abs(u) - 0.321) / 0.218) ** 2))
        return (
            line + (0.012 * up * (1 - seal) + 0.196 * opening + cupid) * arc,
            line + (0.017 * down * (1 - seal) - 0.804 * opening) * arc,
        )

    def lip_depth(x, z):
        return (
            sculpt(x, z)
            + (0.021 + 0.017 * pucker) * np.maximum(0, 1 - (x / width) ** 2)
            - 0.009 * (x / width) ** 4
        )

    u, v = rim.u, rim.v
    x = width * u
    hi, lo = margins(u, abs(v) ** 1.31)
    upper = v >= 0
    z = np.where(upper, hi, lo)
    depth = lip_depth(x, z)
    xmin = x + u * radius * 0.56
    zmin = z + v * radius * np.where(upper, 0.86 + 0.13 * np.sin(2.42 * np.pi * abs(u)), 1.28)
    edge = sculpt(xmin, zmin)
    s = np.linspace(0, 1, 15)[:, None]
    xx = x + (xmin - x) * s
    zz = z + (zmin - z) * s
    bevel = np.where(upper, 0.024, 0.027) * (0.31 + 0.69 * v**2)
    dd = depth + (edge - depth) * s + bevel * np.sin(np.pi * s**0.77)
    border = rgb("8d479f" if king else "e49675")
    base = blend(
        rgb("682675" if king else "a34842"), rgb("a74694" if king else "d86c5d"), (~upper) * 1.0
    )
    inner = rgb("471438" if king else "692332")
    color = blend(blend(inner, base, ramp(0, 0.27, s)), border, ramp(0.54, 1, s))
    parts = [
        surface(xyz(xx, -dd, zz), color, M.SKIN, closed=True),
        rim.close(xmin, zmin, edge, border, sculpt),
    ]

    # The cavity recedes behind both lip edges. Teeth and tongue extend in
    # front of this bowl and are occluded by the lips as the jaw closes.
    t = np.linspace(0, 1, 18)[:, None]
    xx = x * t
    zz = center - 0.39 * opening + t * (z - center + 0.39 * opening)
    back = lip_depth(0, center - 0.39 * opening)
    dd = back + (depth - back) * t**2 - (0.234 if king else 0.149) * np.sqrt(1 - t * t)
    shade = blend(rgb("200e1e"), rgb("621628" if not king else "4e1234"), t**6)
    parts.append(surface(xyz(xx, -dd, zz), shade, closed=True))
    arc = np.linspace(-0.98, 0.98, 109)
    x = width * arc
    hi, lo = margins(arc, (1 - arc * arc) ** 0.655)
    d = lip_depth(x, hi)
    # A scalloped enamel edge separates the incisors without black bars.
    grooves = (0.5 + 0.5 * np.cos(arc * (8 if king else 6) * np.pi)) ** 5
    bottom = (
        hi
        - (0.02 + 0.039 * smile + 0.013 * jaw) * np.sqrt(1 - arc**2)
        + grooves * 0.0025
        + 0.065 * (1 - ramp(0.046, 0.27, jaw + smile) * (1 - seal))
    )
    h = np.linspace(0, 1, 8)[:, None]
    zz = hi + 0.057 + (bottom - hi - 0.057) * h
    dd = d - 0.028 - 0.003 * grooves - 0.009 * (2 * h - 1) ** 4
    enamel = blend(rgb("9d6661"), rgb("fff2d6"), (0.95 - 0.084 * grooves) * ramp(0.42, 0.93, h))
    parts.append(surface(xyz(x, -dd, zz), enamel))

    tongue = rig.angle("tongue") / -10
    tip = rig.angle("tongueTip") / -15
    arch = (0.018 + 0.035 * tongue + 0.013 * tip + 0.012 * max(0, tip - tongue)) * (1 - seal)
    xx = x * 0.759
    _, tongue_base = margins(xx / width, (1 - (xx / width) ** 2) ** 0.655)
    zz = tongue_base - 0.046 + h * (0.046 + arch * (1 - arc**2)) - 0.007 * np.exp(-((arc / 0.153) ** 2))
    dd = lip_depth(xx, tongue_base) - 0.048 + 0.016 * np.sin(h * np.pi) - 0.051 * arc**2
    tint = blend(rgb("9a3045"), rgb("f96d7b"), h * 0.97)
    parts.append(surface(xyz(xx, -dd, zz), tint, M.SKIN))
    if king:
        for side in (-1, 1):
            u = np.array([side * 0.69])
            z = margins(u, (1 - u * u) ** 0.655)[0][0]
            x = width * u[0]
            d = lip_depth(x, z)
            parts.append(
                tube(
                    [
                        (x, -d + 0.029, z + 0.018),
                        (x, -d - 0.014, z - 0.027),
                        (x * 0.953, -d - 0.042, z - 0.089),
                        (x * 0.893, -d - 0.053, z - 0.145),
                    ],
                    [0.043, 0.054, 0.035, 0.0032],
                    "ffedc8",
                    steps=19,
                    n=18,
                )
            )
    return parts


@lru_cache(maxsize=2)
def brow_directions(side):
    """Fixed root, tip and slope for the forty hairs on one eyebrow."""
    rng = np.random.default_rng(42 + side)
    roots = np.arange(2, 42)
    tips, signs, slopes = [], [], []
    for i in roots:
        sign = rng.choice([-1, 1])
        signs.append(sign)
        tips.append(min(i + int(rng.integers(3, 8)), 44))
        slopes.append(sign * rng.uniform(0.85, 1.31))
    return roots, np.asarray(tips), np.asarray(signs), np.asarray(slopes)


def brow(side, rig, sculpt):
    """Independent root, arch and tail drives with a soft tapered silhouette."""
    king = rig.king
    lift = np.array([rig.angle(name, side) for name in ("browInner", "brow", "browOuter")])
    u = np.linspace(-1, 1, 45)
    cx = 0.381 if king else 0.369
    x = side * (cx + (0.305 if king else 0.269) * u)
    shape = ((1 - u) ** 2 * lift[0] + 2 * (1 - u * u) * lift[1] + (1 + u) ** 2 * lift[2]) * 0.25
    high = 0.169 + 0.057 * (1 - u * u) - 0.007 * u + 0.008 * np.sin(4 * u - 0.75)
    if king:
        high = 0.236 + 0.068 * (1 - u * u) + 0.05 * u + 0.082 * rig.mood
    z = high + shape * (0.0082 if king else 0.0067)
    profile = (0.046 if king else 0.035) * (1 - 0.55 * u) * np.maximum(0.001, 1 - u * u) ** 0.43
    if king:
        profile *= 1.51
    d = sculpt(x, z) + 0.014
    dark = rgb("341540" if king else "421922")
    light = rgb("672e5e" if king else "6c2922")
    v = np.linspace(-1, 1, 13)[:, None]
    zz = z + profile * v
    dd = sculpt(x, zz) - 0.002 + (0.053 if king else 0.017) * np.maximum(0, 1 - v * v) ** 0.47
    dd += (d - sculpt(x, z)) * (1 - v * v)
    colors = blend(dark, light, ramp(0.42, 1, v) * 0.55 + 0.04 * np.cos(27 * v + 11 * u))
    # Hair V follows the arch from root to the temple.
    uv = np.stack(np.broadcast_arrays(v * 0.39 + 0.5, (u + 1) * 0.5), axis=-1)
    parts = [surface(xyz(x, -dd, zz), colors, M.HAIR, uv=uv)]
    i, j, sign, h = brow_directions(side)
    yy = z[j] + h * profile[j]
    mid = (i + j) // 2
    roots = xyz(x[i], -d[i], z[i] + profile[i] * 0.32 * sign)
    arches = xyz(x[mid], -d[mid] - 0.016, z[mid] + profile[mid] * h * 0.727)
    tips = xyz(x[j], -sculpt(x[j], yy) - 0.006, yy)
    paths = np.stack([roots, arches, tips], axis=1)
    tint = np.where((i % 2)[:, None], dark, light)
    parts.append(tubes(paths, [0.0045, 0.0031, 0.00013], tint, M.HAIR, steps=6, n=4))
    return parts
