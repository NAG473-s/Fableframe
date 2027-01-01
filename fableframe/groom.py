# SPDX-License-Identifier: Apache-2.0
"""Curved hair and fur geometry. Guides and followers stay in object space."""

import numpy as np

from .geometry import Material, Mesh, merge, normalize, rgb, spline, surface, topology


def frames(paths, normal=(0, 0, 1)):
    """Transport a pair of unit vectors along each path with minimal twist.

    Paths have shape (strand, station, 3). The normal defines the initial
    thickness direction. Straight paths parallel to the normal get a stable
    alternate axis. No time-varying random offsets are involved.
    """
    p = np.asarray(paths, dtype=float)
    if p.ndim != 3 or p.shape[1] < 2 or p.shape[2] != 3 or not np.isfinite(p).all():
        raise ValueError("Expected finite 3D curves with at least two stations")
    tangent = normalize(np.gradient(p, axis=1))
    if (np.linalg.norm(tangent, axis=-1) < 0.999).any():
        raise ValueError("Guide curves need distinct stations")
    a = np.empty_like(p)
    last = np.broadcast_to(normal, (len(p), 3))
    for j in range(p.shape[1]):
        t = tangent[:, j]
        x = last - t * (last * t).sum(axis=1, keepdims=True)
        singular = np.linalg.norm(x, axis=1) < 1e-6
        if singular.any():
            d = t[singular]
            x[singular] = np.cross(d, np.eye(3)[np.abs(d).argmin(axis=1)])
        a[:, j] = last = normalize(x)
    return a, np.cross(tangent, a)


def fibers(paths, radii, colors, *, sides=4, normal=(0, 0, 1), material=Material.HAIR):
    """Sweep a batch of tapered, individually tinted fibers into one mesh.

    Radii broadcast to (strand, station), colors to (strand, station, RGB).
    Analytical radial normals remain smooth even on three-sided fine fibers.
    """
    if not isinstance(sides, int) or sides < 3:
        raise ValueError("Fibers require three or more sides")
    p = np.asarray(paths, dtype=float)
    a, b = frames(p, normal)
    count, steps, _ = p.shape
    r = np.broadcast_to(radii, (count, steps))
    if not np.isfinite(r).all() or (r < 0).any():
        raise ValueError("Radii must be finite and nonnegative")
    color = rgb(colors) if isinstance(colors, str) else np.asarray(colors)
    color = np.broadcast_to(color, (count, steps, 3))
    u = np.linspace(0, 1, sides + 1)
    angle = (np.pi * 2 * u)[:, None]
    n = a[:, :, None, :] * np.cos(angle) + b[:, :, None, :] * np.sin(angle)
    vertices = np.empty((count, steps, sides + 1, 12), np.float32)
    vertices[..., :3] = p[:, :, None, :] + n * r[:, :, None, None]
    vertices[..., 3:6] = n
    vertices[..., 6:9] = color[:, :, None, :]
    vertices[..., 9] = u
    vertices[..., 10] = np.linspace(0, 1, steps)[:, None]
    vertices[..., 11] = material
    index = np.arange(count, dtype=np.int32)[:, None, None] * (sides + 1) * steps
    tris = topology(steps, sides + 1)[None] + index
    return Mesh(vertices.reshape(-1, 12), tris.reshape(-1, 3))


def lock(
    path,
    width,
    color,
    *,
    seed=0,
    normal=(0, 0, 1),
    twist=0,
    flat=0.69,
    strands=24,
    steps=29,
    clumps=5,
    profile=(0.27, 0.80, 1, 0.85, 0.58, 0.256, 0.003),
):
    """Sculpt a twisted, tapered lock around a guide with finer child strands.

    The hair has a solid fluted core, finer subclumps and loose fibers.
    The second UV coordinate is distance along the guide in [0,1] and can
    serve as a weight to skin the tips independently from their roots.
    """
    if width <= 0 or flat <= 0 or min(strands, clumps) < 0 or steps < 6:
        raise ValueError("Invalid lock dimensions")
    rng = np.random.default_rng(seed)
    color = rgb(color) if isinstance(color, str) else np.asarray(color, float)
    path = spline(path, steps)
    a, b = frames(path[None], normal)
    u = np.linspace(0, 1, steps)[:, None]
    phase = rng.uniform(-np.pi, np.pi)
    spin = twist * u + 0.142 * np.sin(2 * np.pi * u + phase)
    a, b = a[0] * np.cos(spin) + b[0] * np.sin(spin), b[0] * np.cos(spin) - a[0] * np.sin(spin)
    radius = width * np.maximum(0.001, spline(profile, steps))[:, None]
    angle = np.linspace(-np.pi, np.pi, 25) + phase
    ridge = 1 + 0.088 * np.cos(6 * angle + 1.6 * u) + 0.038 * np.cos(11 * angle + np.sin(5 * u))
    outward = np.cos(angle)[:, None] * a[:, None] * flat + np.sin(angle)[:, None] * b[:, None]
    points = path[:, None] + outward * (radius * ridge)[..., None]
    shade = (0.56 + 0.61 * np.sqrt(u)) * (
        0.92 + 0.113 * np.cos(6 * angle + 1.6 * u) + 0.064 * np.cos(11 * angle)
    )
    pieces = [surface(points, color * shade[..., None], Material.HAIR, closed=True)]
    for count, fine in ((clumps, False), (strands, True)):
        if not count:
            continue

        def random(lo, hi):
            return rng.uniform(lo, hi, size=(count, 1, 1))

        t = u[None]
        phi = np.arange(count)[:, None, None] * (np.pi * 2 / count) + random(-0.32, 0.32) + phase
        phi = phi + random(-0.49, 0.49) * t + 0.12 * np.sin(random(4, 8) * t + random(0, 6))
        offset = flat * a * np.cos(phi) + b * np.sin(phi)
        lift = random(0.971, 1.103) if fine else random(0.758, 1.017)
        # Some fibers separate from their guide under tension at a bend.
        loose = (random(0.03, 0.38) if fine else random(0.025, 0.144)) * width
        sep = loose * np.sin(np.pi * t) ** 2
        drift = (b * random(-0.52, 0.52) + a * random(-0.45, 0.45)) * t**2 * width
        centers = path + offset * (radius * lift + sep) + drift
        if fine:
            thickness = (
                random(0.009, 0.021) * width * (0.87 + 0.28 * np.sin(np.pi * t)) * np.sqrt(1 - t**4)
            )
            color_scale = random(0.64, 1.82)
        else:
            thickness = random(0.116, 0.277) * radius * (0.81 + 0.21 * np.sin(np.pi * t))
            color_scale = random(0.66, 1.21)
        tint = color * color_scale * (0.59 + 0.69 * t)
        pieces.append(fibers(centers, thickness[:, :, 0], tint, sides=3 if fine else 7, normal=normal))
    return merge(pieces)
