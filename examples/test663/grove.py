# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""The orchard beyond the court. All foliage grows in world coordinates."""

from functools import lru_cache
from math import cos, sin, tau

import numpy as np

from fableframe import Mesh
from fableframe.geometry import Material as M
from fableframe.geometry import merge, normalize, rgb, spline, surface, tube, xyz
from fableframe.groom import fibers


def leaves(start, tip, color, rng):
    """Fold a blade along its midrib and vary the tilt around its twig."""
    count = len(start)
    direction = tip - start
    size = np.linalg.norm(direction, axis=1, keepdims=True)
    along = normalize(direction)
    upward = rng.normal(size=start.shape) * [0.53, 0.61, 0.41] + [0, -0.17, 0.732]
    across = normalize(np.cross(along, upward))
    normal = np.cross(across, along)
    radius = size * rng.uniform(0.216, 0.414, (count, 1))
    lift = normal * size * rng.uniform(0.04, 0.31, (count, 1))
    middle = start + direction * rng.uniform(0.351, 0.614, (count, 1))
    center = middle + lift
    right, left = middle + radius * across + lift * 0.62, middle - radius * across + lift * 0.62
    point = tip - lift * 0.176
    vert = np.empty((count, 5, 12), np.float32)
    vert[:, :, :3] = np.stack([start, right, point, left, center], axis=1)
    vert[:, :, 3:6] = np.stack(
        [
            normal - along * 0.35,
            normal + across * 0.47,
            normal + along * 0.48,
            normal - across * 0.47,
            normal,
        ],
        axis=1,
    )
    vert[:, :, 6:9] = color[:, None, :] * np.array([0.54, 0.87, 1.43, 0.93, 1.13])[None, :, None]
    vert[:, :, 9:11] = np.array([[0.5, 0], [1, 0.44], [0.5, 1], [0, 0.44], [0.5, 0.44]])
    vert[:, :, 11] = M.LEAF
    faces = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]], np.int32)
    idx = faces + 5 * np.arange(count, dtype=np.int32)[:, None, None]
    return Mesh(vert.reshape(-1, 12), idx.reshape(-1, 3))


def branching(rng, origin, height, spread, color):
    """Bent trunk, forks and terminal branches. Return crown attachment points."""
    root = np.array(origin)
    lean = rng.uniform(-0.135, 0.135, 2)
    u = np.array([0, 0.034, 0.146, 0.31, 0.52, 0.708, 0.89, 1])
    path = root + height * xyz(
        lean[0] * u + 0.034 * np.sin(u * 9), lean[1] * u + 0.024 * np.sin(u * 6), u
    )
    radius = height * np.array([0.083, 0.065, 0.045, 0.039, 0.034, 0.025, 0.018, 0.009])
    parts = [tube(path, radius, "493135", M.LEATHER, n=11, steps=23)]
    tips = []
    for i in range(8):
        angle = i * 2.399963 + rng.uniform(-0.21, 0.21)
        towards = np.array([sin(angle), cos(angle), 0])
        base = path[3 + i // 2]
        tip = path[-1] + towards * spread * rng.uniform(0.52, 1.087)
        tip[2] += spread * (-0.73 + 0.137 * i + rng.uniform(-0.23, 0.23))
        shoulder = 0.52 * base + 0.48 * tip + towards * 0.38 * spread - [0, 0, 0.17 * spread]
        arch = 0.3 * base + 0.7 * tip + towards * 0.22 * spread
        parts.append(
            tube(
                [base, shoulder, arch, tip],
                height * np.array([0.034, 0.022, 0.015, 0.006]),
                "563638",
                M.LEATHER,
                n=9,
                steps=14,
            )
        )
        for sign in (-1, 1):
            joint = spline([shoulder, arch, tip], 5)[1 if sign < 0 else 3]
            end = joint + spread * np.array(
                [sign * 0.379 * cos(angle), -sign * 0.361 * sin(angle), 0.364]
            )
            mid = 0.52 * joint + 0.48 * end + towards * 0.16 * spread
            parts.append(
                tube([joint, mid, end], [0.059, 0.028, 0.009], "503035", M.LEATHER, n=5, steps=7)
            )
            tips.append((end, spread * rng.uniform(0.276, 0.433), color))
        tips.append((tip, spread * rng.uniform(0.431, 0.593), color))
    tips.append((path[-1], spread * 0.65, color))
    return merge(parts), tips


def understory(at, radius, hue, rng):
    """A shaded mass of leaves inside a crown, below the individual sprays."""
    u = np.linspace(-np.pi, np.pi, 19)
    v = np.linspace(-1.571, 1.571, 11)[:, None]
    x, y, z = np.moveaxis(xyz(np.cos(v) * np.sin(u), -np.cos(v) * np.cos(u), np.sin(v)), 2, 0)
    phi = rng.uniform(0, tau)
    n = 0.141 * np.cos(5 * x + phi + 6 * z) * np.cos(8 * y - 5 * z + phi) + 0.108 * np.sin(
        7 * x + 4 * y
    )
    n += 0.124 * np.sin(12 * y + 9 * x) * np.sin(z * 12 - 13 * x)
    local = xyz((1 + n) * x, (1 + n) * y, (1 + n) * z)
    color = hue * (0.147 + 0.216 * (z + 1) + 0.326 * rng.random(z.shape))[..., None]
    return surface(at + local * radius * np.array([0.648, 0.676, 0.562]), color, M.LEAF, closed=True)


def canopy(tips, rng, branches=16, pairs=5):
    """Splay twigs from the limb ends, then put opposite or alternate leaves on each."""
    origins, radii, hues = zip(*tips, strict=True)
    radii = np.asarray(radii)[:, None]
    hues = np.stack(hues) * rng.uniform(0.689, 1.133, (len(tips), 1))
    layers = [understory(at, r, c, rng) for at, r, c in zip(origins, radii, hues, strict=True)]
    count = len(tips) * branches
    scale = radii.repeat(branches, axis=0)
    start = np.repeat(origins, branches, axis=0)
    direction = normalize(np.add(rng.normal(size=(count, 3)), [0, -0.215, 0.165]))
    delta = direction * rng.uniform(0.814, 1.29, (count, 1)) * scale
    delta[:, 2] *= 0.84
    end = start + delta
    path = np.stack([start + delta * 0.14, start + delta * 0.59 - [0, 0, 0.087] * scale, end], axis=1)
    layers.append(
        fibers(path, scale * np.array([0.015, 0.009, 0.0018]), "56382c", sides=3, material=M.LEATHER)
    )
    lateral = normalize(np.cross(direction, rng.normal(size=(count, 3))))
    around = np.cross(lateral, direction)
    blade_bases = []
    blade_tips = []
    colors = []
    base = hues.repeat(branches, axis=0)
    for k in range(pairs * 2 + 1):
        angle = 0.733 * (k // 2) + (k % 2) * np.pi
        along = 0.547 + 0.445 * (k // 2) / pairs + rng.uniform(-0.036, 0.036, (count, 1))
        blade = start + delta * along - [0, 0, 0.077] * scale * (1 - along)
        across = lateral * cos(angle) + around * sin(angle)
        normal = normalize(
            0.741 * direction + across + [0, 0, 0.537] + rng.normal(size=(count, 3)) * 0.276
        )
        length = rng.uniform(0.117, 0.284, (count, 1)) * np.minimum(1.05, scale)
        blades = blade + normal * length
        lightness = (
            0.177 + 0.473 * along + np.maximum(0, (blades[:, 2:] - start[:, 2:]) / scale) * 0.693
        )
        hue = base * lightness * rng.uniform(0.727, 1.296, (count, 1))
        hue += rgb("e9cf46") * (
            np.maximum(0, normal[:, 2:] + 0.53) * rng.random((count, 1)) ** 8 * 0.67
        )
        blade_bases.append(blade)
        blade_tips.append(blades)
        colors.append(hue)
    layers.append(
        leaves(np.concatenate(blade_bases), np.concatenate(blade_tips), np.concatenate(colors), rng)
    )
    return merge(layers)


def verge(rng):
    """Grass tufts between the low wall and the last row of paving stones."""
    patches = 359
    x = rng.uniform(-6.3, 6.3, (patches, 1))
    y = rng.uniform(2.818, 5.679, (patches, 1)) - 0.504 * np.sin(x * 1.991)
    centers = xyz(x, y, -0.021).reshape(-1, 3)
    roots = np.repeat(centers, 26, axis=0) + rng.normal(size=(patches * 26, 3)) * [0.091, 0.089, 0.009]
    count = len(roots)
    delta = normalize(rng.normal(size=(count, 3)) * [0.613, 0.616, 0.343] + [0, 0, 1])
    stretch = rng.uniform(0.181, 0.507, (count, 1))
    colors = rgb("669824") * rng.uniform(0.398, 1.665, (count, 1))
    colors += rgb("b1cc32") * rng.uniform(0, 0.82, (count, 1)) ** 4
    leaves_of_grass = leaves(roots, roots + delta * stretch, colors, rng)
    # Wildflowers grow on the taller stems. Each petal catches a different light.
    roots = centers[::2]
    tips = roots + rng.uniform(-1, 1, roots.shape) * [0.106, 0.13, 0.14] + [0, 0, 0.397]
    stems = fibers(np.stack((roots, tips), axis=1), [0.008, 0.003], "6e9a29", sides=3, material=M.LEAF)
    tint = np.array([rgb(rng.choice(["ffb34e", "ffe376", "fff8eb", "ff846a", "f58c5d"])) for _ in tips])
    heads = []
    for k in range(5):
        a = k * tau / 5
        offsets = xyz(0.061 * sin(a), 0.044 * cos(a), 0.017 + 0.034 * cos(a))
        heads.append(leaves(tips, tips + offsets, tint, rng))
    return merge([leaves_of_grass, stems, *heads])


@lru_cache
def orchard(seed):
    rng = np.random.default_rng(seed)
    parts = []
    tips = []
    # Terraced trees with a small opening to the sun above the center of the arena.
    for x, y, z, h, r, c in [
        (-8.74, 4.87, -0.57, 6.424, 2.63, "1e6740"),
        (-6.24, 6.76, -0.28, 5.81, 2.16, "427e30"),
        (-4.62, 10.51, -1, 7.89, 2.98, "326238"),
        (-2.87, 7.19, -0.49, 4.487, 2.104, "2b7237"),
        (-1.837, 10.091, -0.74, 3.719, 1.65, "37732f"),
        (-0.343, 8.503, -0.82, 3.017, 1.661, "356f31"),
        (0.747, 6.57, -1, 3.129, 1.618, "1d5e36"),
        (2.146, 8.369, -0.78, 4.553, 2.36, "406e29"),
        (3.968, 8.924, -0.76, 6.448, 2.02, "267645"),
        (6.726, 11.06, -1, 7.932, 2.231, "337336"),
        (7.36, 8.468, -1, 3.347, 1.99, "347942"),
        (9.34, 10.533, -0.61, 3.878, 2.38, "3e8627"),
    ]:
        tree, ends = branching(rng, (x, y, z), h, r, rgb(c))
        parts.append(tree)
        tips.extend(ends)
    parts.append(canopy(tips, rng, branches=23, pairs=7))
    shrubs = []
    for i in range(68):
        x = rng.uniform(-5.4, 5.4)
        y = rng.uniform(3.76, 6.479)
        h = rng.uniform(0.392, 1.290)
        radius = rng.uniform(0.345, 0.798)
        c = rng.choice(["1c613d", "30832d", "22734b", "458225", "729633", "245a38"])
        shrubs.append(([x, y, h], radius, rgb(c)))
    parts.append(canopy(shrubs, rng, branches=19, pairs=5))
    parts.append(verge(rng))
    mesh = merge(parts)
    verts = mesh.vertices
    x, y, z = verts[:, :3].T
    # Compute the traveling wave field at bind time. All points in a region
    # feel the same gust and slender leaf tips inherit slightly more motion.
    mask = 1 + 0.17 * (verts[:, 11] == M.LEAF) * verts[:, 10]
    strength = mask * (0.009 + 0.0043 * np.maximum(0, z)) * np.clip(3.81 * z, 0, 1)
    phase = 1.617 * x + 0.931 * y + 0.52 * z
    return mesh, strength * np.cos(phase), strength * np.sin(phase)


def foliage(seed, t):
    rest, a, b = orchard(seed)
    v = rest.vertices.copy()
    v[:, 0] += a * sin(1.47 * t) + b * cos(1.47 * t)
    v[:, 2] += a * (0.311 * cos(2.117 * t)) + b * (0.491 * sin(2.117 * t))
    return Mesh(v, rest.faces)
