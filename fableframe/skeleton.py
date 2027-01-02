# SPDX-License-Identifier: Apache-2.0
"""Named joint hierarchies, two-link IK and linear blend skinning.

Bind coordinates are in metres, Z up, looking along -Y. A joint's local axes
match the model axes in the bind pose. Posing changes joint rotations, leaving
bone lengths and source geometry intact. The optional root motion is in world
space. Solvers accept world-space goals.
"""

from copy import copy
from dataclasses import dataclass
from math import atan2, cos, degrees, isfinite, radians, sin, sqrt

import numpy as np

from .geometry import Mesh, ball, merge, normalize, transform, tube


def unit(vector):
    length = np.linalg.norm(vector)
    if not np.isfinite(length) or length < 1e-8:
        raise ValueError("Expected a nonzero finite vector")
    return vector / length


def basis(up, front=(0, -1, 0)):
    """Orthonormal axes with local Z along up and local -Y facing front."""
    z = unit(np.asarray(up, float))
    x = np.cross(front, z) * -1
    if x @ x < 1e-12:
        x = np.cross(z, np.eye(3)[np.argmin(abs(z))])
    x = unit(x)
    return np.column_stack((x, np.cross(z, x), z))


def align(source, destination):
    """Shortest rotation, including the antiparallel case."""
    a, b = unit(np.asarray(source, float)), unit(np.asarray(destination, float))
    c = a @ b
    if c < -0.99999999:
        axis = unit(np.cross(a, np.eye(3)[np.argmin(abs(a))]))
        return 2 * np.outer(axis, axis) - np.eye(3)
    x, y, z = np.cross(a, b)
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + cross + (cross @ cross) / (1 + c)


def _blend_rotation(start, end, weight):
    """Travel a fraction of the shortest arc between two local frames."""
    # The antisymmetric part is proportional to the rotation axis times sin(theta).
    delta = end @ start.T
    skew = delta - delta.T
    axis = 0.5 * np.array([skew[2, 1], skew[0, 2], skew[1, 0]])
    sine = np.linalg.norm(axis)
    cosine = 0.5 * (np.trace(delta) - 1)
    if cosine < -0.99999:
        # Near a half turn use the symmetric part, which still determines the
        # axis up to sign. Resolve an exact tie by its largest component.
        outer = 0.5 * (delta + delta.T) - cosine * np.eye(3)
        stable = unit(outer[np.argmax(np.diag(outer))])
        axis = -stable if sine > 1e-12 and stable @ axis < 0 else stable
    elif sine < 1e-12:
        return start
    else:
        axis /= sine
    angle = weight * atan2(sine, cosine)
    x, y, z = axis
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return (np.eye(3) + sin(angle) * cross + (1 - cos(angle)) * (cross @ cross)) @ start


def _check_weight(weight):
    if not isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError("Joint weight must be between zero and one")


@dataclass(frozen=True)
class Joint:
    """A parent must precede its children. The position is absolute in the bind pose."""

    name: str
    parent: str | None
    position: tuple[float, float, float]


class Skeleton:
    def __init__(self, joints):
        self.joints = tuple(joints)
        if not self.joints or self.joints[0].parent is not None:
            raise ValueError("A skeleton needs a root")
        self.index = {}
        self.parents = []
        self.children = [[] for _ in self.joints]
        for i, j in enumerate(self.joints):
            if not j.name or j.name in self.index:
                raise ValueError(f"Missing or duplicate joint name {j.name!r}")
            if i and j.parent not in self.index:
                raise ValueError(f"Missing parent for {j.name}")
            p = self.index.get(j.parent, -1)
            if p >= 0:
                self.children[p].append(i)
            self.parents.append(p)
            self.index[j.name] = i
        self.bind = np.array([j.position for j in self.joints], dtype=float)
        if self.bind.shape != (len(self.joints), 3) or not np.isfinite(self.bind).all():
            raise ValueError("Every joint needs a finite 3D position")
        self.offset = self.bind.copy()
        self.offset[1:] -= self.bind[self.parents[1:]]
        self.bind.flags.writeable = self.offset.flags.writeable = False

    def pose(self, at=(0, 0, 0), rot=(0, 0, 0)):
        return Pose(self, at, rot)

    def skin(self, mesh, weights):
        return Skin(self, mesh, weights)


class Pose:
    """One editable instance of a skeleton. Children follow changes to their parents."""

    def __init__(self, skeleton, at, rot):
        self.skeleton = skeleton
        self.local = np.repeat(np.eye(4)[None], len(skeleton.joints), axis=0)
        self.local[:, :3, 3] = skeleton.offset
        self.local[0] = transform(at, rot) @ self.local[0]
        self.world = self.local.copy()
        self._update(0)

    def _update(self, i):
        p = self.skeleton.parents[i]
        self.world[i] = self.world[p] @ self.local[i] if p >= 0 else self.local[i]
        for child in self.skeleton.children[i]:
            self._update(child)

    def matrix(self, joint):
        """Map geometry authored around a joint's local origin into world space."""
        return self.world[self.skeleton.index[joint]].copy()

    def point(self, joint, offset=None):
        m = self.world[self.skeleton.index[joint]]
        if offset is not None:
            return m[:3, 3] + m[:3, :3] @ offset
        return m[:3, 3].copy()

    def retarget(self, skeleton, *, travel=1.0):
        """Transfer this performance to another bind pose by joint name.

        Shared joints inherit world rotations, even across a different
        number of spine segments. New joints keep their local rest frame.
        Scale the root's displacement from rest separately from the bones.
        Solve contacts on the new pose after the transfer.
        """
        if not isinstance(skeleton, Skeleton):
            raise TypeError("Expected a target skeleton")
        if not (np.isscalar(travel) and isfinite(travel) and travel >= 0):
            raise ValueError("Root travel must be a finite nonnegative scale")
        source = self.skeleton
        if skeleton.joints[0].name != source.joints[0].name:
            raise ValueError("The rigs must share a root name")
        result = skeleton.pose()
        result.local[0, :3, 3] += (self.world[0, :3, 3] - source.bind[0]) * travel
        for i, joint in enumerate(skeleton.joints):
            j = source.index.get(joint.name)
            p = skeleton.parents[i]
            if j is not None:
                # A matching parent allows the local channel to pass through
                # exactly, including intentional small eye and finger turns.
                if joint.parent == source.joints[j].parent:
                    rotation = self.local[j, :3, :3]
                else:
                    rotation = result.world[p, :3, :3].T @ self.world[j, :3, :3]
                result.local[i, :3, :3] = rotation
            result.world[i] = result.world[p] @ result.local[i] if p >= 0 else result.local[i]
        return result

    def translate_root(self, delta):
        """Shift the whole pose by a world-space displacement."""
        offset = np.asarray(delta, float)
        if offset.shape != (3,) or not np.isfinite(offset).all():
            raise ValueError("Expected a finite three-dimensional displacement")
        self.local[0, :3, 3] += offset
        self.world[:, :3, 3] += offset
        return self

    def turn(self, joint, rot):
        """Set a parent-relative Euler rotation in degrees."""
        i = self.skeleton.index[joint]
        self.local[i, :3, :3] = transform(rot=rot)[:3, :3]
        self._update(i)
        return self

    def turn_many(self, rotations):
        """Apply local poses to any number of joints, then traverse the tree once."""
        indexed = [
            (self.skeleton.index[name], transform(rot=r)[:3, :3]) for name, r in rotations.items()
        ]
        for i, rot in indexed:
            self.local[i, :3, :3] = rot
        self._update(0)
        return self

    def orient(self, joint, axes, *, weight=1):
        """Rotate a joint towards world axes along the shortest arc."""
        _check_weight(weight)
        i = self.skeleton.index[joint]
        p = self.skeleton.parents[i]
        axes = np.asarray(axes, float)
        if axes.shape != (3, 3) or not np.isfinite(axes).all():
            raise ValueError("Expected three finite world axes")
        if weight == 0:
            return self
        local = self.world[p, :3, :3].T @ axes if p >= 0 else axes
        if weight < 1:
            if np.linalg.det(axes) <= 0 or np.max(abs(axes.T @ axes - np.eye(3))) > 1e-5:
                raise ValueError("Blending requires a proper rotation")
            local = _blend_rotation(self.local[i, :3, :3], local, weight)
        self.local[i, :3, :3] = local
        self._update(i)
        return self

    def reach(self, start, middle, end, target, pole, *, weight=1):
        """Aim a limb at a target, bending toward a pole. Return the attained endpoint.

        For an unreachable goal the nearest feasible point is used, never a
        stretched limb. A pole on the aim axis gets a stable perpendicular.
        Partial weight blends both local rotations from the current pose.
        The hand follows an arc and reaches the solved point at full weight.
        """
        _check_weight(weight)
        sk = self.skeleton
        a, b, c = (sk.index[j] for j in (start, middle, end))
        if sk.parents[c] != b or sk.parents[b] != a:
            raise ValueError("IK requires a direct parent, child and grandchild")
        l1, l2 = np.linalg.norm(sk.offset[[b, c]], axis=1)
        if min(l1, l2) < 1e-7:
            raise ValueError("IK bones must have positive lengths")
        if weight == 0:
            return self.point(end)
        target, pole = np.asarray(target, float), np.asarray(pole, float)
        if target.shape != (3,) or pole.shape != (3,) or not np.isfinite((target, pole)).all():
            raise ValueError("The goal and pole must be finite world positions")
        origin = self.world[a, :3, 3].copy()
        delta = target - origin
        length = np.linalg.norm(delta)
        direction = unit(delta) if length > 1e-8 else unit(self.point(middle) - origin)
        bend = pole - origin
        bend -= direction * (direction @ bend)
        if bend @ bend < 1e-10:
            fallback = np.eye(3)[np.argmin(abs(direction))]
            bend = fallback - direction * (direction @ fallback)
        bend = unit(bend)
        d = np.clip(length, abs(l1 - l2) + 1e-8, l1 + l2)
        along = (l1 * l1 - l2 * l2 + d * d) / (2 * d)
        elbow = direction * along + bend * sqrt(max(0, l1 * l1 - along * along))
        # Swing the upper link from its resting orientation in the parent frame.
        parent = sk.parents[a]
        base = np.eye(3) if parent < 0 else self.world[parent, :3, :3]
        upper = align(base @ sk.offset[b], elbow) @ base
        lower = align(upper @ sk.offset[c], direction * d - elbow) @ upper
        first, second = base.T @ upper, upper.T @ lower
        if weight < 1:
            first = _blend_rotation(self.local[a, :3, :3], first, weight)
            second = _blend_rotation(self.local[b, :3, :3], second, weight)
        self.local[a, :3, :3] = first
        self.local[b, :3, :3] = second
        self._update(a)
        return self.point(end)

    def reach_offset(self, start, middle, end, target, pole, offset, *, axes=None, weight=1):
        """Guide a point on the last joint or its rigid prop to a world target.

        Express the offset in the end joint's local frame. By default the
        joint keeps its world orientation. Supply three world axes to turn
        the prop as the limb reaches. Return the actual contact point, even
        if the requested position is out of reach.
        """
        _check_weight(weight)
        frame = self.matrix(end)[:3, :3]
        goal, offset = np.asarray(target, float), np.asarray(offset, float)
        if goal.shape != (3,) or offset.shape != (3,) or not np.isfinite((goal, offset)).all():
            raise ValueError("Expected finite contact and offset vectors")
        desired = frame if axes is None else np.asarray(axes, float)
        if (
            desired.shape != (3, 3)
            or not np.isfinite(desired).all()
            or np.max(abs(desired.T @ desired - np.eye(3))) > 1e-5
            or np.linalg.det(desired) <= 0
        ):
            raise ValueError("Contact axes must be a proper rotation")
        # Work backwards from the contact to the required wrist or ankle.
        # Rotate the end joint in world space so the hand does not swing
        # through a resting prop as the elbow changes direction.
        self.reach(start, middle, end, goal - desired @ offset, pole, weight=weight)
        if weight:
            orientation = desired if weight == 1 else _blend_rotation(frame, desired, weight)
            self.orient(end, orientation)
        return self.point(end, offset)

    def axial_twist(self, joint, *, reference=0):
        """Read the local rotation around +Z after removing the swing.

        Return degrees within half a turn of reference. Choose a reference
        near the middle of the intended motion to avoid a wrap at +/-180.
        An exact reversal of Z has no unique twist.
        """
        if not isfinite(reference):
            raise ValueError("Twist reference must be finite")
        axes = self.local[self.skeleton.index[joint], :3, :3]
        if np.linalg.det(axes) <= 0 or np.max(abs(axes.T @ axes - np.eye(3))) > 1e-5:
            raise ValueError("Twist requires a proper rotation")
        # For a shortest swing S followed by a local Z roll, R = S @ Rz.
        # The planar skew and trace of R are sin and cos of the roll
        # multiplied by 1 + Rzz. Tilting the palm alone adds no twist.
        sine = axes[1, 0] - axes[0, 1]
        cosine = axes[0, 0] + axes[1, 1]
        if abs(sine) + abs(cosine) < 1e-8:
            raise ValueError("A half turn of the limb has no unique twist")
        angle = degrees(atan2(sine, cosine))
        return angle + 360 * round((reference - angle) / 360)

    def swivel(self, start, middle, end, degrees):
        """Swing an elbow or knee about the line between two fixed joints.

        Positive angles follow the right-hand rule from start to end.
        The end joint retains its world orientation, so a held prop or
        planted sole stays put. This is a relative edit to the current pose.
        Nonzero swings need a rigid chain with distinct start and end points.
        """
        sk = self.skeleton
        a, b, c = (sk.index[j] for j in (start, middle, end))
        if sk.parents[c] != b or sk.parents[b] != a:
            raise ValueError("Swivel requires a direct parent, child and grandchild")
        if not isfinite(degrees):
            raise ValueError("Swivel angle must be finite")
        if degrees % 360 == 0:
            return self

        # Work in the parent frame. The start and middle frames rotate
        # together so the middle joint's local angle does not change.
        for joint in (a, b):
            axes = self.world[joint, :3, :3]
            if np.linalg.det(axes) <= 0 or np.max(abs(axes.T @ axes - np.eye(3))) > 1e-5:
                raise ValueError("Swivel requires a rigid limb")
        upper = self.local[a, :3, :3]
        lower = upper @ self.local[b, :3, :3]
        x, y, z = unit(upper @ sk.offset[b] + lower @ sk.offset[c])
        axis = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        angle = radians(degrees % 360)
        swing = np.eye(3) + sin(angle) * axis + (1 - cos(angle)) * (axis @ axis)
        # Undo the rotation in the distal bone's own coordinate system.
        grip = np.linalg.solve(swing @ lower, lower @ self.local[c, :3, :3])
        self.local[c, :3, :3] = grip
        self.local[a, :3, :3] = swing @ upper
        self._update(a)
        return self

    def deform_matrix(self, joint):
        """Map a rigid part authored in bind coordinates to the current pose."""
        m = self.matrix(joint)
        m[:3, 3] -= m[:3, :3] @ self.skeleton.bind[self.skeleton.index[joint]]
        return m

    def debug_mesh(self, width=0.012, color="ffc450", joints="25daca"):
        """Draw bone segments and joint centers for pose and contact inspection."""
        parts = []
        for i, p in enumerate(self.skeleton.parents):
            a = self.world[i, :3, 3]
            parts.append(ball(a, width * 1.5, joints, n=10))
            if p < 0:
                continue
            b = self.world[p, :3, 3]
            if np.linalg.norm(b - a) > 1e-6:
                parts.append(
                    tube([b, b * 0.79 + a * 0.21, a], [width / 3, width, width / 3], color, n=6)
                )
        return merge(parts)


class Skin:
    """Cached per-joint weights stored as dense runs or sparse vertex indices."""

    def __init__(self, skeleton, mesh, weights):
        self.skeleton = skeleton
        self.mesh = mesh
        n = len(mesh.vertices)
        self.influences = []
        totals = np.zeros(n, np.float32)
        for joint, values in weights.items():
            if joint not in skeleton.index:
                raise ValueError(f"Unknown joint {joint}")
            w = np.broadcast_to(np.asarray(values, np.float32), (n,))
            if not np.isfinite(w).all() or np.any(w < 0):
                raise ValueError("Weights must be finite and nonnegative")
            active = np.flatnonzero(w)
            if len(active) and 2 * len(active) >= active[-1] - active[0] + 1:
                # A continuous span keeps frequently influenced vertices in order
                # and avoids gathering and scattering a separate array every pose.
                span = slice(active[0], active[-1] + 1)
                self.influences.append((joint, span, w[span, None].copy()))
            else:
                self.influences.append((joint, active, w[active, None]))
            totals += w
        if np.any(totals <= 0):
            raise ValueError("Every vertex needs at least one influence")
        for _, indices, w in self.influences:
            w /= totals[indices, None]

    def refit(self, skeleton, *, scale=1.0):
        """Fit a skin once to a rig with different joint positions.

        Scale the offset of each rest vertex about each of its anchors
        and blend their new positions using the original weights. Both
        rigs use the same model axes. The fit keeps colors, UVs, topology
        and artist normals and does not model changes in muscle volume.
        """
        if not isinstance(skeleton, Skeleton):
            raise TypeError("Expected a target skeleton")
        if not (np.isscalar(scale) and isfinite(scale) and scale > 0):
            raise ValueError("Skin scale must be finite and positive")
        delta = np.zeros((len(self.mesh.vertices), 3), float)
        # Reuse the compact spans from the original binding. Expanding
        # every joint to a full vertex array can dwarf a strand groom.
        result = copy(self)
        result.skeleton = skeleton
        result.influences = []
        for name, indices, w in self.influences:
            if name not in skeleton.index:
                raise ValueError(f"Missing skin joint {name}")
            old = self.skeleton.bind[self.skeleton.index[name]]
            new = skeleton.bind[skeleton.index[name]]
            delta[indices] += w * (new - scale * old)
            result.influences.append((name, copy(indices), w.copy()))
        v = self.mesh.vertices.copy()
        with np.errstate(over="ignore"):
            v[:, :3] = v[:, :3].astype(float) * scale + delta
        if not np.isfinite(v[:, :3]).all():
            raise ValueError("Skin fit exceeds mesh precision")
        result.mesh = Mesh(v, self.mesh.faces)
        return result

    def deform(self, pose):
        if pose.skeleton is not self.skeleton:
            raise ValueError("Pose belongs to another skeleton")
        v = self.mesh.vertices.copy()
        v[:, :6] = 0
        for name, indices, w in self.influences:
            mat = pose.deform_matrix(name).astype(np.float32)
            source = self.mesh.vertices[indices, :6]
            target = source.reshape(-1, 3) @ mat[:3, :3].T
            target[::2] += mat[:3, 3]
            v[indices, :6] += target.reshape(-1, 6) * w
        v[:, 3:6] = normalize(v[:, 3:6])
        return Mesh(v, self.mesh.faces)
