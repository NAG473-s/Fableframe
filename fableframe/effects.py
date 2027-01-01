# SPDX-License-Identifier: Apache-2.0
"""Depth-tested, additive geometry in scene-linear light."""

import numpy as np

from .geometry import Material, Mesh, merge, normalize, surface


def sheet(points, energy, faces):
    """Build batches of independent emissive surfaces with identical topology."""
    points = np.asarray(points)
    count, n, _ = points.shape
    if count == 0:
        return merge([])
    vertices = np.zeros((count, n, 12), np.float32)
    vertices[:, :, :3] = points
    vertices[:, :, 6:9] = energy
    vertices[:, :, 11] = Material.ENERGY
    tris = np.asarray(faces, np.int32)[None, :, :] + np.arange(count, dtype=np.int32)[:, None, None] * n
    return Mesh(vertices.reshape(-1, 12), tris.reshape(-1, 3))


def camera_axes(camera):
    direction = normalize(np.subtract(camera.target, camera.eye))
    axis = (0, 0, 1) if abs(direction[2]) < 0.9999 else (0, 1, 0)
    right = normalize(np.cross(direction, axis))
    up = np.cross(right, direction)
    a = np.deg2rad(camera.roll)
    return right * np.cos(a) - up * np.sin(a), up * np.cos(a) + right * np.sin(a)


def halos(camera, positions, radius, colors, *, sides=12, power=2, aspect=1, angle=0):
    """Luminous particles in a camera-facing plane with radial energy falloff.

    Each particle is occluded by solid surfaces. Its radius and orientation
    are specified in world units and radians, and its RGB may exceed one.
    """
    if sides < 3 or power < 0 or np.any(np.asarray(aspect) <= 0):
        raise ValueError("Invalid halo shape")
    points = np.asarray(positions, float).reshape(-1, 3)
    count = len(points)
    widths = np.broadcast_to(radius, (count,))
    if (widths < 0).any():
        raise ValueError("Negative particle radius")
    colors = np.broadcast_to(colors, (count, 3))
    right, up = camera_axes(camera)
    a = np.broadcast_to(angle, (count,))[:, None]
    u = right * np.cos(a) + up * np.sin(a)
    v = (up * np.cos(a) - right * np.sin(a)) * np.broadcast_to(aspect, (count,))[:, None]
    phi = np.arange(sides) * np.pi * 2 / sides
    unit = u[:, None] * np.cos(phi)[:, None] + v[:, None] * np.sin(phi)[:, None]
    # The outer rings carry light at very low intensity, for a soft boundary.
    rings = np.array([0.093, 0.281, 0.537, 0.793, 1.0]) if power > 1 else np.array([1.0])
    offsets = np.concatenate(
        [
            np.zeros((count, 1, 3)),
            (unit[:, None] * rings[None, :, None, None]).reshape(count, len(rings) * sides, 3),
        ],
        axis=1,
    )
    weights = np.r_[1, np.repeat((1 - rings) ** power, sides)]
    faces = []
    for j in range(sides):
        a, b = j + 1, 1 + (j + 1) % sides
        faces.append((0, a, b))
        for _ in range(len(rings) - 1):
            faces.extend(((a, a + sides, b), (a + sides, b + sides, b)))
            a, b = a + sides, b + sides
    return sheet(
        points[:, None, :] + offsets * widths[:, None, None],
        colors[:, None, :] * weights[None, :, None],
        faces,
    )


def streaks(camera, tail, head, widths, colors):
    """Hot tapered trails. The start and end retain their own camera depths."""
    p = np.asarray(tail, float).reshape(-1, 3)
    q = np.asarray(head, float).reshape(-1, 3)
    if p.shape != q.shape:
        raise ValueError("Each streak needs a start and end")
    width = np.broadcast_to(widths, (len(p),))[:, None]
    if (width < 0).any():
        raise ValueError("Negative streak radius")
    side = normalize(np.cross(q - p, camera.eye - q)) * width
    mid = p * 0.26 + q * 0.74
    pts = np.stack([p, mid + side, mid, mid - side, q + (q - p) * 0.08, q], axis=1)
    energy = (
        np.broadcast_to(colors, (len(p), 3))[:, None, :]
        * np.array([0.01, 0, 0.68, 0, 0, 1.37])[None, :, None]
    )
    return sheet(pts, energy, [(0, 1, 2), (0, 2, 3), (1, 5, 2), (2, 5, 3), (5, 1, 4), (3, 5, 4)])


def trail(left, right, color, energy=1, *, profile=(0, 0.26, 0.12, 0)):
    """Span a luminous ribbon between two animated paths, oldest point first."""
    a, b = np.asarray(left), np.asarray(right)
    if len(profile) < 2:
        raise ValueError("A trail needs at least two profile samples")
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 3 or len(a) < 2:
        raise ValueError("Use two equally long paths with at least two points")
    u = np.linspace(0, 1, len(profile))[:, None]
    p = a[:, None, :] + (b - a)[:, None, :] * u
    fade = np.linspace(0, 1, len(a)) ** 2.16
    tint = np.asarray(color) * np.array(profile)[:, None]
    gain = np.broadcast_to(energy, (len(a),)) * fade
    return surface(p, tint * gain[:, None, None], Material.ENERGY)


def flight(start, velocity, age, *, gravity=(0, 0, -9.81), drag=0):
    """Integrate motion under constant gravity and linear drag analytically."""
    if drag < 0:
        raise ValueError("Drag must be nonnegative")
    t = np.asarray(age)[..., None]
    if drag == 0:
        return np.asarray(start) + np.asarray(velocity) * t + np.asarray(gravity) * (0.5 * t * t)
    x = drag * t
    b = -np.expm1(-x) / drag
    # Avoid cancellation when evaluating the double integral near zero.
    c = np.where(np.abs(x) < 1e-4, t * t * (0.5 - x / 6 + x * x / 24), (t - b) / drag)
    return np.asarray(start) + np.asarray(velocity) * b + np.asarray(gravity) * c
