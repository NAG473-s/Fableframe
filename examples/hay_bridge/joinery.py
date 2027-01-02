# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Small, reusable pieces of the mill, bridge, harness and farm carts."""

from functools import lru_cache

import numpy as np

from fableframe import Material as M
from fableframe import Mesh, merge
from fableframe.geometry import normalize, rgb, sphere_grid, surface, transform, xyz

BRASS = "e9a23c"
GOLD = "ffcf64"
MAHOGANY = "6a2f1e"
HIDE = "542532"
INK = "241624"
TEAMS = ("0d74d4", "e32433")
PALE = ("58e5ff", "ff9455")
DARK = ("094580", "98162a")


@lru_cache(maxsize=384)
def panel(size, tint, mat, radius):
    """Six UV charts with a common tangent fillet, in full lengths."""
    half = np.array(size) / 2
    r = min(radius, min(half) * 0.96)
    patches = []
    for axis in range(3):
        h, w = (axis + 1) % 3, (axis + 2) % 3

        def cuts(i):
            return [-half[i], -half[i] + r, half[i] - r, half[i]] if r else [-half[i], half[i]]

        u, v = np.meshgrid(cuts(h), cuts(w))
        for sign in (-1, 1):
            p = np.empty((*u.shape, 3))
            p[..., axis], p[..., h], p[..., w] = sign * half[axis], u * sign, v
            if r:
                inset = np.clip(p, -half + r, half - r)
                n = normalize(p - inset)
                p = inset + n * r
            else:
                n = np.eye(3)[axis] * sign
            patches.append(surface(p, tint, mat, normals=n))
    return merge(patches)


def block(at, size, tint, mat=M.MATTE, bevel=0.024, rot=(0, 0, 0)):
    return panel(tuple(size), tint, mat, bevel).place(at, rot)


def repeat(mesh, centers, scales, tints=None, rotations=None):
    """Batch small pieces of scenery without creating thousands of meshes."""
    count = len(centers)
    count_v = len(mesh.vertices)
    v = np.tile(mesh.vertices, (count, 1, 1))
    s = np.broadcast_to(np.asarray(scales, dtype=np.float32), (count, 3))[:, None, :]
    v[:, :, :3] *= s
    v[:, :, 3:6] /= s
    if rotations is not None:
        for i in [0, 3]:
            v[:, :, i : i + 3] = v[:, :, i : i + 3] @ np.asarray(rotations, dtype=np.float32).swapaxes(
                1, 2
            )
    v[:, :, :3] += np.asarray(centers)[:, None, :]
    if tints is not None:
        v[:, :, 6:9] *= np.asarray(tints)[:, None, :]
    starts = np.arange(count, dtype=np.int32)[:, None, None] * count_v
    return Mesh(v.reshape(-1, 12), (mesh.faces + starts).reshape(-1, 3))


@lru_cache(maxsize=32)
def orb(n, mat, power):
    p = sphere_grid(n)
    return surface(
        np.sign(p) * abs(p) ** power,
        "ffffff",
        mat,
        normals=normalize(np.sign(p) * abs(p) ** (2 - power)),
    )


def bunch(centers, scales, colors, mat=M.MATTE, n=8, power=1, rotations=None):
    return repeat(
        orb(n, mat, power),
        centers,
        scales,
        [rgb(c) if isinstance(c, str) else c for c in colors],
        rotations,
    )


def strand_color(codes):
    return np.array([rgb(c) for c in codes])


def spin(center, angles=(0, 0, 0), offset=(0, 0, 0)):
    """Rotate a mesh around an arbitrary pivot and translate its rest pose."""
    c = np.array(center, dtype=float)
    return transform(c + offset, angles) @ transform(-c)


def crest(at, outer, inner, tint=GOLD, mat=M.METAL, points=4, rot=(0, 0, 0)):
    """A faceted gold star. Local front is -Y."""
    angles = np.arange(2 * points + 1) * np.pi / points
    radius = np.where(np.arange(len(angles)) % 2, inner, outer)
    scale = np.array([[0.001], [0.92], [1], [0.95], [0.001]])
    y = np.array([-0.28, -0.076, 0, 0.076, 0.08])[:, None] * outer
    pos = xyz(np.sin(angles) * radius * scale, y, np.cos(angles) * radius * scale)
    return surface(pos, tint, mat, closed=True).place(at, rot)
