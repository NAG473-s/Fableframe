# SPDX-License-Identifier: Apache-2.0
"""Distance-driven walking with ground contacts and two-bone leg IK."""

from dataclasses import dataclass
from math import cos, floor, isfinite, pi, radians, sin, sqrt, tau

import numpy as np

from .animation import ease
from .biped import SIDES


@dataclass(frozen=True)
class Foot:
    """One boot in world coordinates. Pitch and yaw use degrees."""

    ankle: tuple[float, float, float]
    pitch: float
    yaw: float
    contact: str | None

    @property
    def axes(self):
        a, b = radians(self.pitch), radians(self.yaw)
        c, s, u, v = cos(a), sin(a), cos(b), sin(b)
        return np.array([[u, -v * c, v * s], [v, u * c, -u * s], [0, s, c]])

    def point(self, offset):
        """Map an ankle-local point such as a sole marker to the world."""
        return self.axes @ offset + self.ankle


class Sole:
    """Roll a rigid shoe over a level floor without sliding.

    Model the boot in ankle space, with the toe facing -Y. The lower hull
    of its YZ projection determines which tread point supports each pitch.
    Width is irrelevant on level ground with no sideways tilt.
    """

    def __init__(self, mesh):
        points = np.asarray(mesh.vertices, dtype=float)
        if (
            points.ndim != 2
            or points.shape[1] < 3
            or not len(points)
            or not np.isfinite(points[:, :3]).all()
        ):
            raise ValueError("A sole needs finite 3D points in ankle space")
        # For equal Y positions, only the lowest Z can carry the load.
        order = np.lexsort((points[:, 2], points[:, 1]))
        profile = []
        for i in order:
            y, z = points[i, 1:3]
            if profile and y == profile[-1][0]:
                continue
            while len(profile) >= 2:
                u, v = profile[-2]
                a, b = profile[-1]
                if (a - u) * (z - b) > (b - v) * (y - a):
                    break
                profile.pop()
            profile.append((y, z))
        if len(profile) < 2 or min(z for _, z in profile) >= 0:
            raise ValueError("A sole must extend below the ankle and have a length")

        # As pitch increases the support walks from the heel towards the toe.
        # The ankle's horizontal derivative per radian equals the rotated
        # height of the current pivot, so the pivot itself has zero velocity.
        self.profile = np.array(profile[::-1])
        dy, dz = np.diff(self.profile, axis=0).T
        self.breaks = np.arctan2(dz, -dy)
        self.travel = np.r_[0, np.cumsum(dy * np.cos(self.breaks) - dz * np.sin(self.breaks))]
        self.rest = self._offset(0)[0]

    def _offset(self, angle):
        i = np.searchsorted(self.breaks, angle)
        y, z = self.profile[i]
        a, b = cos(angle), sin(angle)
        return self.travel[i] - y * a + z * b, -y * b - z * a

    def at(self, mark, *, pitch=0, yaw=0, lift=0):
        """Return a Foot rolling about a floor mark, optionally lifted into the air.

        The mark is the point below the ankle with a flat sole. Pitch and
        yaw use degrees. The lift is clearance above the floor in metres.
        """
        mark = np.asarray(mark, dtype=float)
        if (
            mark.shape != (3,)
            or not np.isfinite(mark).all()
            or not -90 < pitch < 90
            or not isfinite(yaw)
            or not isfinite(lift)
            or lift < 0
        ):
            raise ValueError(
                "Expected a finite mark, pitch within a quarter turn, yaw and nonnegative lift"
            )
        offset, height = self._offset(radians(pitch))
        dy = offset - self.rest
        a = radians(yaw)
        where = np.add(mark, (-sin(a) * dy, cos(a) * dy, height + lift))
        contact = None if lift else "toe" if pitch > 0 else "heel" if pitch < 0 else "flat"
        return Foot(tuple(where), pitch, yaw, contact)


class Walk:
    """Sample a walk on a level path, including double support and a rolling sole.

    The body faces -Y at zero heading. One step is half a cycle. Distance
    controls both root translation and phase so a speed curve can start,
    stop or reverse without accumulating drift.
    """

    def __init__(self, skeleton, *, step=None, lift=None, stance=0.60, heel=11, toe=24):
        self.body = skeleton
        dimensions = {}
        for _, name in SIDES:
            hip, knee, ankle, back, tip = (
                skeleton.bind[skeleton.index[joint + "." + name]]
                for joint in ("hip", "knee", "ankle", "heel", "tip")
            )
            length = np.linalg.norm(hip - knee) + np.linalg.norm(ankle - knee)
            if not (length > 0 and ankle[2] > 0 and tip[1] < ankle[1] < back[1]):
                raise ValueError("Expected upright legs, a raised ankle and a foot pointing along -Y")
            dimensions[name] = (ankle, back[1] - ankle[1], tip[1] - ankle[1], length)
        self.dimensions = dimensions
        self.length = min(d[3] for d in dimensions.values())
        self.step = self.length * 0.61 if step is None else step
        self.lift = self.length * 0.087 if lift is None else lift
        if (
            not all(map(isfinite, (self.step, self.lift, stance, heel, toe)))
            or not 0 < self.step <= self.length * 0.86
            or not 0 <= self.lift <= self.length * 0.35
            or not 0.5 <= stance <= 0.7
            or not 0 <= heel <= 30
            or not 0 <= toe <= 48
        ):
            raise ValueError("Step, lift, stance or foot angles exceed the walking range")
        self.stance, self.heel, self.toe = stance, heel, toe

    def _foot(self, name, phase, plant):
        start, back, tip, _ = self.dimensions[name]
        offset = 0 if name == "R" else 0.5
        cycle = floor(phase + offset)
        u = phase + offset - cycle
        anchor = (cycle - offset + self.stance / 2) * (2 * self.step)
        height = 0
        if u < self.stance:
            contact = "flat"
            tilt = 0
            if u < 0.10:
                tilt = -self.heel * (1 - ease(u, 0, 0.10))
            if u > self.stance - 0.16:
                tilt = self.toe * ease(u, self.stance - 0.16, self.stance)
            tilt *= 1 - plant
            if tilt != 0:
                contact = "toe" if tilt > 0 else "heel"
        else:
            if plant:
                raise ValueError("Settle the soles only while both feet are in contact")
            contact = None
            v = (u - self.stance) / (1 - self.stance)
            height = self.lift * sin(pi * v) ** 2
            anchor += 2 * self.step * ease(v, 0, 1)
            tilt = self.toe * (1 - ease(v, 0, 0.58)) - self.heel * ease(v, 0.58, 1)
        # Keeping the pivot on the ground pins the toe on push-off and
        # heel on landing, including the ankle's horizontal displacement.
        pivot = tip if tilt >= 0 else back
        roll = radians(tilt)
        y = start[1] - anchor + pivot * (1 - cos(roll)) - start[2] * sin(roll)
        z = height + start[2] * cos(roll) - pivot * sin(roll)
        return Foot((start[0], y, z), tilt, 0, contact)

    @staticmethod
    def _world(origin, heading):
        origin = np.asarray(origin, dtype=float)
        if origin.shape != (3,) or not np.isfinite(origin).all() or not isfinite(heading):
            raise ValueError("Expected a finite origin and heading")
        a = radians(heading)
        axes = np.array([[cos(a), -sin(a), 0], [sin(a), cos(a), 0], [0, 0, 1]])
        return origin, axes

    def feet(self, distance, *, origin=(0, 0, 0), heading=0, plant=0):
        """Read the feet. Animate plant from zero to one to settle a stop in double support."""
        if not 0 <= plant <= 1:
            raise ValueError("Plant must be between zero and one")
        if not isfinite(distance):
            raise ValueError("Travel must be finite")
        phase = distance / (2 * self.step)
        base, axes = self._world(origin, heading)
        result = {}
        for _, name in SIDES:
            foot = self._foot(name, phase, plant)
            result[name] = Foot(tuple(base + axes @ foot.ankle), foot.pitch, heading, foot.contact)
        return result

    def at(
        self,
        distance,
        *,
        origin=(0, 0, 0),
        heading=0,
        crouch=0,
        swing=1,
        balance=(0, 0),
        plant=0,
    ):
        """Solve a pose with optional weight transfer and a planted stop.

        Balance offsets the hips in metres (actor's left, forward). Solve
        both legs after the shift. Crouch uses metres, swing scales arm motion.
        """
        balance = np.asarray(balance, dtype=float)
        if balance.shape != (2,) or not np.isfinite(balance).all():
            raise ValueError("Balance needs two finite offsets in metres")
        if not 0 <= crouch <= 0.35 * self.length or not 0 <= swing <= 2:
            raise ValueError("Use a moderate crouch and arm swing between 0 and 2")
        feet = self.feet(distance, origin=origin, heading=heading, plant=plant)
        base, axes = self._world(origin, heading)
        phase = (distance / (2 * self.step)) % 1
        lateral = -cos(tau * (phase - self.stance / 2))
        stride = cos(tau * (phase - 0.04))
        bob = cos(2 * tau * (phase - 0.04))
        shift = base + axes @ (self.length * 0.035 * lateral + balance[0], -distance - balance[1], 0)
        pose = self.body.pose(shift, (0, 0, heading))
        angles = {
            "pelvis": (0, -2.4 * lateral, 6 * stride),
            "spine": (4, 2.8 * lateral, -4 * stride),
            "chest": (1.4, 1.7 * lateral, -8 * stride),
            "head": (-4.2 + 0.8 * bob, -1.3 * lateral, 4.8 * stride),
        }
        for side, name in SIDES:
            forward = side * stride
            angles["shoulder." + name] = (4 - 20 * swing * forward, -side * 7, 0)
            angles["elbow." + name] = (-16 - swing * (8 + 7 * forward), 0, 0)
        pose.turn_many(angles)

        return self._solve(pose, feet, axes, self.length * (0.036 + 0.022 * bob), crouch)

    def place(self, pose, feet, *, heading=0, crouch=0):
        """Set hand-animated foot targets on an existing pose, before hand IK.

        Use a mapping of R and L to Foot. Heading sets the knee direction,
        in degrees. The root lowers as needed to let both legs reach. The
        optional extra crouch is in metres. Modify the pose and return it.
        """
        if pose.skeleton is not self.body or set(feet) != {"R", "L"}:
            raise ValueError("Both feet and a pose on this skeleton are required")
        if not 0 <= crouch <= 0.35 * self.length or not isfinite(heading):
            raise ValueError("Use a moderate crouch and a finite heading")
        for foot in feet.values():
            if (
                not isinstance(foot, Foot)
                or np.shape(foot.ankle) != (3,)
                or not np.isfinite(foot.ankle).all()
                or not isfinite(foot.pitch)
                or not isfinite(foot.yaw)
            ):
                raise ValueError("Use finite ankle positions and orientations")
        _, axes = self._world((0, 0, 0), heading)
        return self._solve(pose, feet, axes, 0, crouch)

    def _solve(self, pose, feet, axes, drop, crouch):
        # Lower the root before solving either leg. A smooth minimum
        # blends the two reach constraints as the supporting foot changes.
        for _, name in SIDES:
            dx, dy, dz = pose.point("hip." + name) - feet[name].ankle
            length = self.dimensions[name][3] * 0.998
            reach = length * length - dx * dx - dy * dy
            if reach <= 0:
                raise ValueError("Step is beyond the reach of this rig")
            minimum = dz - sqrt(reach)
            width = self.length * 0.018
            blend = max(0, width - abs(drop - minimum))
            drop = max(minimum, drop) + blend * blend / (4 * width)
        for _, name in SIDES:
            hip_height = pose.point("hip." + name)[2] - drop - crouch
            if hip_height <= feet[name].ankle[2]:
                raise ValueError("Keep the feet below the hips")
        pose.translate_root((0, 0, -drop - crouch))
        for side, name in SIDES:
            foot = feet[name]
            hip = "hip." + name
            pole = pose.point(hip) + axes @ (side * 0.085, -1, 0)
            ankle = "ankle." + name
            reached = pose.reach(hip, "knee." + name, ankle, foot.ankle, pole)
            if np.linalg.norm(reached - foot.ankle) > 1e-5:
                raise ValueError("A foot cannot reach its mark with these proportions")
            pose.orient(ankle, foot.axes)
        return pose
