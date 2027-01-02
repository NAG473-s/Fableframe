# SPDX-License-Identifier: Apache-2.0
"""Plant a point on a mesh and keep it there through skinning or a change of pose."""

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

    def point(self, mesh: Mesh):
        """Follow the original triangle on any deformation with the same vertex order."""
        return self.weights @ mesh.vertices[list(self.triangle), :3]
