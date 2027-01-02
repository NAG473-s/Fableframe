# SPDX-License-Identifier: Apache-2.0
"""Parametric surfaces, swept shapes and rigid transforms. Z up, front faces -Y."""

from enum import IntEnum
from functools import lru_cache

import numpy as np


class Material(IntEnum):
    MATTE = 0
    SKIN = 1
    METAL = 2
    HAIR = 3
    EYE = 4
    FABRIC = 5
    GLOW = 6
    UNLIT = 7
    GEM = 8
    LEATHER = 9
    STONE = 10
    LEAF = 11
    ENERGY = 12
    WATER = 13
    STRAW = 14
    CORNEA = 15
    COMPLEXION = 16  # UV holds GGX roughness and backlight transmission.


@lru_cache(maxsize=512)
def rgb(code):
    """sRGB hex to linear light."""
    a = np.array(list(bytes.fromhex(code.lstrip("#"))), np.float32) / 255
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def normalize(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-10)


def _rotation(rot):
    x, y, z = np.deg2rad(rot)
    a, b, c = np.cos([x, y, z])
    d, e, f = np.sin([x, y, z])
    return np.array(
        [
            [b * c, c * d * e - a * f, a * c * e + d * f],
            [b * f, a * c + d * e * f, a * e * f - c * d],
            [-e, b * d, a * b],
        ]
    )


def transform(at=(0, 0, 0), rot=(0, 0, 0), scale=1):
    """Local scale, Euler rotation in degrees, then translation."""
    m = np.eye(4, dtype=np.float32)
    m[:3, :3] = _rotation(rot) * scale
    m[:3, 3] = at
    return m


class Mesh:
    def __init__(self, vertices, faces):
        self.vertices = vertices
        self.faces = faces

    def moved(self, matrix):
        v = self.vertices.copy()
        rotation = matrix[:3, :3]
        v[:, :3] = self.vertices[:, :3] @ rotation.T + matrix[:3, 3]
        v[:, 3:6] = self.vertices[:, 3:6] @ np.linalg.inv(rotation)
        return Mesh(v, self.faces)

    def place(self, at=(0, 0, 0), rot=(0, 0, 0), scale=1):
        return self.moved(transform(at, rot, scale))

    def deformed(self, mapping, *, step=1e-5, mask=None, chunk_size=None):
        """Apply a smooth pointwise 3D map and transport the shading normals.

        The function receives an N x 3 array and returns an array of the
        same shape. Use a central difference step small compared to the
        details of the deformation, in model units. A boolean vertex mask
        limits the operation to one part of a larger mesh. For large
        pointwise maps, chunk_size bounds the number of selected vertices
        in each call. By default all selected points are passed together.
        """
        if not (np.isscalar(step) and np.isfinite(step) and step > 0):
            raise ValueError("A positive finite step is required")

        if chunk_size is not None and (type(chunk_size) is not int or chunk_size < 1):
            raise ValueError("The chunk size must be a positive integer")
        if mask is not None:
            mask = np.asarray(mask)
            if mask.shape != (len(self.vertices),) or mask.dtype != np.bool_:
                raise ValueError("Expected one boolean per vertex")
        v = self.vertices.copy()
        size = chunk_size or max(1, len(v))
        # Work on consecutive ranges. A masked block can be empty, and
        # only selected rows should be read or sent to the mapping.
        for start in range(0, len(v), size):
            block = v[start : start + size]
            selected = slice(None)
            if mask is not None:
                subset = mask[start : start + size]
                if not subset.any():
                    continue
                if not subset.all():
                    selected = subset
            p = block[selected, :3].astype(float)
            self._map_block(block, selected, p, mapping, step)
        return Mesh(v, self.faces)

    @staticmethod
    def _map_block(v, mask, p, mapping, step):
        def evaluate(points):
            values = np.asarray(mapping(points), dtype=float)
            if values.shape != p.shape or not np.isfinite(values).all():
                raise ValueError("The deformation must return one finite 3D point per input")
            return values

        # Each column of the local Jacobian is a deformed coordinate
        # direction. Apply the inverse transpose by the cofactor formula
        # so analytic strand normals survive even on very thin triangles.
        x, y, z = ((evaluate(p + d) - evaluate(p - d)) / (2 * step) for d in step * np.eye(3))
        a, b, c = np.cross(y, z), np.cross(z, x), np.cross(x, y)
        det = np.sum(a * x, axis=1)
        # Compare with the column lengths to allow uniform scaling.
        scale = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1) * np.linalg.norm(z, axis=1)
        if not np.isfinite(det).all() or np.any(abs(det) <= 1e-10 * scale):
            raise ValueError("A singular deformation cannot transport normals")
        nx, ny, nz = v[mask, 3:6].astype(float).T[:, :, None]
        normals = nx * a + ny * b + nz * c
        lengths = np.linalg.norm(normals, axis=1, keepdims=True)
        normals /= np.where(lengths > 0, lengths, 1)
        v[mask, 3:6] = normals * np.sign(det[:, None])
        v[mask, :3] = evaluate(p)

    def instances(self, at, rot=(0, 0, 0), scale=1, *, colors=None):
        """Expand many placements of a mesh in order, preserving normals and UVs.

        Use N x 3 translations and shared or per-copy XYZ rotations and scales.
        An N x 1 scale gives one size per copy. Optional linear RGB rows replace
        the original vertex colors. The result is a single editable mesh.
        """
        at = np.asarray(at)
        if at.ndim != 2 or at.shape[1] != 3:
            raise ValueError("Expected N x 3 translations")
        count = len(at)
        rot = np.broadcast_to(np.asarray(rot), at.shape)
        extent = np.broadcast_to(np.asarray(scale), at.shape)
        if not count or not len(self.vertices):
            return merge([])
        if count * len(self.vertices) > np.iinfo(np.int32).max:
            raise ValueError("Too many vertices for a mesh")
        if not all(np.isfinite(a).all() for a in (at, rot, extent)) or np.any(extent == 0):
            raise ValueError("Expected finite placements with nonzero scales")
        if colors is not None:
            colors = np.broadcast_to(rgb(colors) if isinstance(colors, str) else colors, at.shape)
            if not np.isfinite(colors).all():
                raise ValueError("Expected finite RGB colors")

        # Same Euler order, rounding and inverse-transpose as moved(transform(...)).
        axes = _rotation(rot.T).transpose(2, 0, 1)
        factor = scale if np.ndim(scale) == 0 else extent[:, None, :]
        with np.errstate(over="ignore"):
            axes = np.ascontiguousarray(axes * factor, dtype=np.float32)
            origins = at.astype(np.float32, copy=False)
        if not (np.isfinite(axes).all() and np.isfinite(origins).all()):
            raise ValueError("Placement exceeds mesh precision")
        try:
            inverse = np.linalg.inv(axes)
        except np.linalg.LinAlgError as error:
            raise ValueError("Singular placement") from error
        if not np.isfinite(inverse).all():
            raise ValueError("Scale exceeds mesh precision")

        n = len(self.vertices)
        vertices = np.empty((count, n, 12), np.float32)
        vertices[..., 6:] = self.vertices[:, 6:]
        if colors is not None:
            vertices[..., 6:9] = colors[:, None, :]
        # Bound temporary matrix products when an entire forest is expanded.
        chunk = max(1, 65536 // n)
        for i in range(0, count, chunk):
            block = slice(i, i + chunk)
            positions = self.vertices[:, :3] @ axes[block].swapaxes(-1, -2)
            positions += origins[block, None, :]
            vertices[block, :, :3] = positions
            vertices[block, :, 3:6] = self.vertices[:, 3:6] @ inverse[block]
        offsets = np.arange(count, dtype=np.int32)[:, None, None] * n
        faces = self.faces + offsets
        return Mesh(vertices.reshape(-1, 12), faces.reshape(-1, 3))


def merge(parts):
    parts = list(parts)
    lengths = [len(p.vertices) for p in parts]
    v = np.empty((sum(lengths), 12), np.float32)
    f = np.empty((sum(len(p.faces) for p in parts), 3), np.int32)
    i = j = 0
    for p, n in zip(parts, lengths):
        v[i : i + n] = p.vertices
        np.add(p.faces, i, out=f[j : j + len(p.faces)])
        i += n
        j += len(p.faces)
    return Mesh(v, f)


@lru_cache(maxsize=512)
def topology(rows, cols):
    a = (np.arange(rows - 1)[:, None] * cols + np.arange(cols - 1)).ravel()
    return (
        np.stack([a, a + 1, a + cols, a + cols, a + 1, a + cols + 1], axis=1)
        .reshape(-1, 3)
        .astype(np.int32)
    )


def surface(points, color, mat=0, uv=None, normals=None, closed=False):
    """Create a mesh from an ordered rows x columns grid of 3D points."""
    p = np.asarray(points, dtype=np.float32)
    nr, nc, _ = p.shape
    return Mesh(_vertices(p, color, mat, uv, normals, closed), topology(nr, nc))


def _vertices(p, color, mat, uv, normals, closed):
    # Leading dimensions are independent patches. Never smooth across a seam.
    nr, nc, _ = p.shape[-3:]
    if normals is None:
        dy, dx = np.gradient(p, axis=(-3, -2))
        if closed:
            dx[..., 0, :] = dx[..., -1, :] = p[..., 1, :] - p[..., -2, :]
        normals = normalize(np.cross(dx, dy))
    v = np.empty((*p.shape[:-1], 12), np.float32)
    v[..., :3], v[..., 3:6] = p, normals
    v[..., 6:9] = rgb(color) if isinstance(color, str) else color
    if uv is None:
        v[..., 9] = np.linspace(0, 1, nc)
        v[..., 10] = np.linspace(0, 1, nr)[:, None]
    else:
        v[..., 9:11] = uv
    v[..., 11] = mat
    return v.reshape(-1, 12)


def fair_corners(x, z, s, vertical):
    """Ease the corners of a horizontal inset where radial lines would cross.

    The first row is the inner contour. Walk it counterclockwise in XZ
    and repeat its first point at the end. Rows advance outwards by s
    (a column from zero to one). vertical is the sine of the perimeter
    angle, zero at the corners, positive above. Return new heights only.
    """
    dx = x[-1, :-1] - x[0, :-1]
    dz = z[-1, :-1] - z[0, :-1]
    tx, tz = np.diff(x[0]), np.diff(z[0])
    cross = dx * tz - dz * tx
    # Sine of the angle between a ray and the next edge. Ease into
    # the correction before that edge becomes parallel to the ray.
    scale = np.hypot(cross, dx * tx + dz * tz)
    sine = cross / np.maximum(scale, np.finfo(float).tiny)
    weight = np.clip((0.16 - sine.min()) / 0.32, 0, 1)
    if not weight:
        return z

    # Bias the starting tangent towards an ellipse. Keep both contours,
    # the outer derivative and the top and bottom of the inset fixed.
    target = 0.5 * np.ptp(z[-1]) * vertical
    offset = (target - (z[-1] - z[0])) * (1 - vertical**2) ** 2
    # Carry enough curvature into the first two bands to keep the second
    # diagonal clear when one corner is pulled tight against the cheek.
    strength = 0.6 * weight**2 * (3 - 2 * weight)
    return z + strength * s * (1 - s) ** 2 * offset


def xyz(x, y, z):
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


def rings(profile, color, mat=0, n=48, arc=(-180, 180), power=1):
    """Loft elliptical sections (z, radius x, radius y[, y offset])."""
    cols = np.asarray(profile, dtype=np.float32).T[:, :, None]
    z, rx, ry = cols[:3]
    off = cols[3] if len(cols) > 3 else 0
    a = np.deg2rad(np.linspace(*arc, n + 1))
    u, v = np.sin(a), -np.cos(a)
    if power != 1:
        u, v = [np.sign(i) * abs(i) ** power for i in (u, v)]
    return surface(xyz(u * rx, off + v * ry, z), color, mat, closed=arc[1] - arc[0] == 360)


@lru_cache(maxsize=32)
def sphere_grid(n):
    v = np.linspace(-np.pi / 2, np.pi / 2, max(4, n // 2) + 1)[:, None]
    u = np.linspace(-np.pi, np.pi, n + 1)
    return xyz(np.cos(v) * np.sin(u), -np.cos(v) * np.cos(u), np.sin(v)).astype(np.float32)


def ball(center, radius, color, mat=0, n=24, rot=None, power=1):
    grid = sphere_grid(n)
    if power != 1:
        grid = np.sign(grid) * np.abs(grid) ** power
    p = grid * radius
    normals = normalize(np.sign(grid) * np.abs(grid) ** (2 / power - 1) / radius)
    if rot is not None:
        m = transform(rot=rot)[:3, :3].T
        p, normals = p @ m, normals @ m
    return surface(p + center, color, mat, normals=normals)


def spline(points, steps):
    """Catmull-Rom interpolation through positions or arbitrary control values."""
    p = np.asarray(points)
    s = np.linspace(0, len(p) - 1, steps)
    i = np.minimum(s.astype(int), len(p) - 2)
    u = (s - i).reshape((-1,) + (1,) * (p.ndim - 1))
    a, b, c, d = p[np.maximum(i - 1, 0)], p[i], p[i + 1], p[np.minimum(i + 2, len(p) - 1)]
    return b + 0.5 * u * (c - a + u * (2 * a - 5 * b + 4 * c - d + u * (3 * (b - c) + d - a)))


def bend(points, direction, *, span=0.018, clearance=0.006):
    """Wrap a straight limb around a hinge at the origin.

    Model the limb along -Z with the parent above the hinge. Pass the
    direction of the posed child in the parent's frame. The endpoints
    outside the bend follow the two bones rigidly, with no axial twist.
    Both positive lengths are in model units.
    """
    p = np.asarray(points, dtype=float)
    d = np.asarray(direction, dtype=float)
    if p.shape[-1:] != (3,) or not np.isfinite(p).all():
        raise ValueError("Expected finite 3D points")
    for length in (span, clearance):
        if not (np.isscalar(length) and np.isfinite(length) and length > 0):
            raise ValueError("Bend span and clearance must be positive finite lengths")
    if d.shape != (3,) or not np.isfinite(d).all() or not np.any(d):
        raise ValueError("Expected a finite nonzero child direction")
    d = d / np.max(np.abs(d))
    d /= np.linalg.norm(d)
    sine = np.hypot(d[0], d[1])
    if sine < 1e-10:
        if d[2] > 0:
            raise ValueError("A half turn has no unique bend plane")
        return p.copy()

    # Each longitudinal line follows a straight, a circular fillet and
    # another straight. The inside needs a larger setback to keep a
    # positive arc radius. The outside stretches over the joint instead.
    down = np.array([0.0, 0.0, -1.0])
    inward = np.array([d[0] / sine, d[1] / sine, 0.0])
    angle = np.arctan2(sine, -d[2])
    half = np.tan(angle * 0.5)
    h = (p @ inward)[..., None]
    z = p[..., 2:3]
    fillet = clearance + 0.5 * (h + np.hypot(h, clearance))
    setback = span + half * fillet
    radius = setback / half - h
    phase = angle * np.clip(0.5 - z / (2 * setback), 0.0, 1.0)
    # 2 sin²(x / 2) remains accurate for a nearly straight elbow.
    across = radius * (2 * np.sin(phase * 0.5) ** 2)
    along = radius * np.sin(phase) - np.maximum(z, setback)
    return p + inward * across + down * (along + z) + d * np.maximum(0, -z - setback)


def tube(path, radius, color, mat=0, n=12, steps=None, up=(0, 0, 1), flat=1):
    """Variable-width sweep using parallel transport along a centerline."""
    p = np.asarray(path, float)
    r = np.broadcast_to(np.asarray(radius), (len(p),))
    if steps:
        p = spline(p, steps)
        r = np.maximum(0.00001, spline(r, steps))
    t = normalize(np.gradient(p, axis=0))
    if abs(t[0] @ up) > 0.97:
        up = np.eye(3)[np.argmin(np.abs(t[0]))]
    a = np.empty_like(p)
    last = np.cross(t[0], up)
    for i, axis in enumerate(t):
        last = last - axis * (last @ axis)
        last /= max(1e-12, float(last @ last) ** 0.5)
        a[i] = last
    b = np.cross(t, a)
    angle = np.linspace(0, np.pi * 2, n + 1)[None, :, None]
    offset = np.cos(angle) * a[:, None, :] + np.sin(angle) * b[:, None, :] * flat
    return surface(p[:, None, :] + r[:, None, None] * offset, color, mat, closed=True)


def tubes(paths, radii, colors, mat=0, n=12, steps=None, up=(0, 0, 1), flat=1):
    """Sweep identically subdivided paths together in input order.

    Paths have shape (curve, point, 3). Supply radii per control point or
    per path and point, and one shared color or a linear RGB row per curve.
    """
    if n < 3 or (steps is not None and steps < 2):
        raise ValueError("A sweep needs at least three sides and two stations")
    p = np.asarray(paths, float)
    if p.ndim != 3 or not len(p) or p.shape[1] < 2 or p.shape[2] != 3:
        raise ValueError("Expected a sequence of 3D paths")
    r = np.broadcast_to(np.asarray(radii), p.shape[:2])
    if steps:
        p = spline(p.swapaxes(0, 1), steps).swapaxes(0, 1)
        r = np.maximum(0.00001, spline(r.T, steps)).T
    t = normalize(np.gradient(p, axis=1))
    count, rows, _ = p.shape
    a = np.empty_like(p)
    u = np.broadcast_to(np.asarray(up, float), (count, 3)).copy()
    singular = abs((t[:, 0] * u).sum(-1)) > 0.97
    u[singular] = np.eye(3)[np.argmin(np.abs(t[singular, 0]), axis=-1)]
    last = np.cross(t[:, 0], u)
    for i in range(rows):
        axis = t[:, i]
        last = last - axis * (last * axis).sum(-1, keepdims=True)
        last /= np.maximum(1e-12, np.linalg.norm(last, axis=-1, keepdims=True))
        a[:, i] = last
    b = np.cross(t, a)
    angle = np.linspace(0, np.pi * 2, n + 1)[:, None]
    offset = np.cos(angle) * a[:, :, None, :] + np.sin(angle) * b[:, :, None, :] * flat
    points = (p[:, :, None, :] + r[:, :, None, None] * offset).astype(np.float32)
    color = rgb(colors) if isinstance(colors, str) else np.asarray(colors)
    tint = np.broadcast_to(color, (count, 3))[:, None, None, :]
    vertices = _vertices(points, tint, mat, None, None, True)
    offsets = np.arange(count, dtype=np.int32)[:, None, None] * rows * (n + 1)
    faces = topology(rows, n + 1) + offsets
    return Mesh(vertices, faces.reshape(-1, 3))


def hoop(center, radii, width, color, mat=0, rot=(0, 0, 0), n=48, sides=10):
    rx, ry = np.broadcast_to(radii, (2,))
    a = np.linspace(0, np.pi * 2, n + 1)
    b = np.linspace(0, np.pi * 2, sides + 1)[:, None]
    p = xyz(
        (rx + width * np.cos(b)) * np.sin(a), -(ry + width * np.cos(b)) * np.cos(a), width * np.sin(b)
    )
    normals = xyz(np.cos(b) * np.sin(a), -np.cos(b) * np.cos(a), np.sin(b))
    m = transform(rot=rot)[:3, :3].T
    return surface(p @ m + center, color, mat, normals=normals @ m)


def gem(at, size, color, mat=Material.GEM, n=6):
    return rings(
        [(-1, 0.001, 0.001), (-0.28, 0.94, 0.94), (0.0, 1, 1), (0.62, 0.67, 0.67), (1, 0.001, 0.001)],
        color,
        mat,
        n=n,
    ).place(at, scale=size)
