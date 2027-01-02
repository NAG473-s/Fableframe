# SPDX-License-Identifier: Apache-2.0
"""Find shared surfaces and attach points to moving triangles."""

from dataclasses import dataclass
from math import hypot, inf

import numpy as np

from .geometry import Mesh


@dataclass(frozen=True)
class SurfacePin:
    """A material point on a triangle, stored in the mesh's vertex order."""

    triangle: tuple[int, int, int]
    weights: tuple[float, float, float]

    @classmethod
    def cast(cls, mesh: Mesh, origin, direction, *, reach=inf):
        """Find the nearest surface along a ray. Return None on a miss.

        Origin, direction and reach use mesh space. Direction need not be a
        unit vector. Both sides of a triangle can be hit, including its edges.
        Intended for binding props and contact poses on selected meshes.
        """
        start, axis = np.asarray(origin, float), np.asarray(direction, float)
        if start.shape != (3,) or axis.shape != (3,):
            raise ValueError("Expected a three-dimensional origin and direction")
        length = hypot(*axis)
        if not np.isfinite(start).all() or not (0 < length < inf):
            raise ValueError("Expected a finite origin and a finite nonzero direction")
        if not reach >= 0:
            raise ValueError("Reach must be nonnegative")
        # Shear along the dominant axis so the ray goes through the origin
        # of the other two coordinates. Shared edges then use the exact same
        # products in opposite order on both triangles, even on a diagonal.
        k = int(np.argmax(abs(axis)))
        i, j = (k + 1) % 3, (k + 2) % 3
        points = mesh.vertices[:, :3] - start
        t = points[:, k] / (axis[k] / length)
        x = points[:, i] - points[:, k] * (axis[i] / axis[k])
        y = points[:, j] - points[:, k] * (axis[j] / axis[k])
        a, b, c = mesh.faces.T
        u = x[b] * y[c] - y[b] * x[c]
        v = x[c] * y[a] - y[c] * x[a]
        w = x[a] * y[b] - y[a] * x[b]
        inside = ((u >= 0) & (v >= 0) & (w >= 0)) | ((u <= 0) & (v <= 0) & (w <= 0))
        area = u + v + w
        indices = np.flatnonzero(inside & (area != 0))
        if not len(indices):
            return None
        weights = np.stack((u[indices], v[indices], w[indices]), axis=1) / area[indices, None]
        depths = np.sum(weights * t[mesh.faces[indices]], axis=1)
        valid = np.flatnonzero((depths >= 0) & (depths <= reach))
        if not len(valid):
            return None
        hit = valid[np.argmin(depths[valid])]
        return cls(tuple(map(int, mesh.faces[indices[hit]])), tuple(map(float, weights[hit])))

    @classmethod
    def cast_many(cls, mesh: Mesh, origins, direction, *, reach=inf):
        """Bind one ray per origin, in order. A miss returns None in that slot.

        Pass N x 3 points and either a common direction or N x 3 directions.
        One hierarchy serves the whole group. A short reach in scene units
        avoids building bounds for remote triangles.
        """
        from .renderer import _load

        starts = np.require(origins, dtype=np.float64, requirements=["C", "A"])
        axes = np.asarray(direction, dtype=np.float64)
        if starts.ndim != 2 or starts.shape[1] != 3 or len(starts) > np.iinfo(np.int32).max:
            raise ValueError("Expected N x 3 origins")
        if axes.shape not in ((3,), starts.shape):
            raise ValueError("Expected one 3D direction or one per origin")
        if not np.isfinite(starts).all() or not np.isfinite(axes).all():
            raise ValueError("Rays need finite origins and directions")
        if not np.isscalar(reach) or not float(reach) >= 0:
            raise ValueError("Reach must be nonnegative")
        if np.any(~np.any(axes, axis=-1)):
            raise ValueError("Directions must be nonzero")
        axes = np.require(np.broadcast_to(axes, starts.shape), requirements=["C", "A"])
        vertices, faces = _packed(mesh)
        n = len(starts)
        if not n or not len(faces):
            return (None,) * n
        indices = np.full(n, -1, np.int32)
        weights = np.empty((n, 3), np.float64)
        status = _load().surface_pins(
            vertices.ctypes.data,
            faces.ctypes.data,
            len(faces),
            starts.ctypes.data,
            axes.ctypes.data,
            float(reach),
            n,
            indices.ctypes.data,
            weights.ctypes.data,
        )
        if status < 0:
            raise RuntimeError("Cannot build surface pin hierarchy")
        return tuple(
            cls(tuple(map(int, faces[index])), tuple(map(float, w))) if index >= 0 else None
            for index, w in zip(indices.tolist(), weights, strict=True)
        )

    def point(self, mesh: Mesh):
        """Follow the original triangle on any deformation with the same vertex order."""
        return self.weights @ mesh.vertices[list(self.triangle), :3]


def _packed(mesh):
    vertices, faces = mesh.vertices, mesh.faces
    if (
        vertices.ndim != 2
        or vertices.shape[1] < 3
        or vertices.dtype.kind not in "fiu"
        or faces.ndim != 2
        or faces.shape[1] != 3
        or faces.dtype.kind not in "iu"
    ):
        raise ValueError("Expected 3D vertices and triangular integer indices")
    if len(faces) > np.iinfo(np.int32).max // 3 or len(vertices) > np.iinfo(np.int32).max:
        raise ValueError("Mesh exceeds the contact index range")
    if len(faces) and (faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError("Face index outside mesh")
    points = np.require(vertices[:, :3], dtype=np.float64, requirements=["C", "A"])
    if not np.isfinite(points).all():
        raise ValueError("Contact needs finite vertex positions")
    return points, np.require(faces, dtype=np.int32, requirements=["C", "A"])


def surface_contact(first: Mesh, second: Mesh):
    """Return one point shared by the two triangle surfaces, or None.

    Both meshes must be in the same coordinate system. Touching edges and
    coplanar faces count. Degenerate triangles are skipped. A mesh entirely
    inside another can have no shared surface. This samples one pose only.
    """
    from .renderer import _load

    a, fa = _packed(first)
    b, fb = _packed(second)
    if not len(fa) or not len(fb):
        return None
    hit = np.empty(3, dtype=np.float64)
    found = _load().surface_contact(
        a.ctypes.data, fa.ctypes.data, len(fa), b.ctypes.data, fb.ctypes.data, len(fb), hit.ctypes.data
    )
    if found < 0:
        raise RuntimeError("Cannot build contact hierarchy")
    return hit if found else None
