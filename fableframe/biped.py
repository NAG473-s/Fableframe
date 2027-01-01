"""Parametric biped armature. Left is the actor's left, positive model X."""

from dataclasses import dataclass
from math import sin

import numpy as np

from .skeleton import Joint, Skeleton

SIDES = ((-1, "R"), (1, "L"))
FINGERS = ("index", "middle", "ring", "little")


@dataclass(frozen=True)
class Anatomy:
    """Neutral human dimensions in metres. Joint heights are measured from the floor."""

    hip: float = 0.94
    knee: float = 0.49
    ankle: float = 0.09
    hip_width: float = 0.20
    foot: float = 0.21
    shoulder: float = 1.48
    shoulder_width: float = 0.40
    upper_arm: float = 0.307
    forearm: float = 0.262
    palm: float = 0.10
    neck: float = 1.56
    head: float = 1.675
    head_radius: float = 0.117
    eye_spacing: float = 0.064

    def joints(self):
        def joint(name, parent, x, y, z):
            return Joint(name, parent, (x, y, z))

        r = self.head_radius
        spine = self.shoulder - self.hip
        yield joint("root", None, 0, 0, 0)
        yield joint("pelvis", "root", 0, 0, self.hip)
        yield joint("spine", "pelvis", 0, 0.016, self.hip + 0.28 * spine)
        yield joint("chest", "spine", 0, 0.018, self.hip + 0.60 * spine)
        yield joint("neck", "chest", 0, 0.0, self.neck)
        yield joint("head", "neck", 0, -0.22 * r, self.head)
        yield joint("jaw", "head", 0, -0.33 * r, self.head - 0.21 * r)
        for side, sign in SIDES:

            def add(name, parent, x, y, z):
                suffix = "." + sign
                parent = parent if parent in ("head", "chest", "pelvis") else parent + suffix
                return joint(name + suffix, parent, side * x, y, z)

            yield add("eye", "head", self.eye_spacing / 2, -0.90 * r, self.head - 0.05 * r)
            # Shoulder girdle, upper arm and forearm.
            arm_x = self.shoulder_width / 2
            elbow_z = self.shoulder - self.upper_arm
            wrist_z = elbow_z - self.forearm
            yield add("clavicle", "chest", arm_x * 0.22, 0.01, self.shoulder - 0.027)
            yield add("shoulder", "clavicle", arm_x, 0, self.shoulder)
            yield add("elbow", "shoulder", arm_x, 0, elbow_z)
            yield add("wrist", "elbow", arm_x, 0, wrist_z)
            # Neutral palms face forward with the fingertips pointing down.
            p = self.palm
            yield add("palm", "wrist", arm_x, 0, wrist_z - 0.50 * p)
            for i, digit in enumerate(FINGERS):
                reach = (0.82, 0.89, 0.81, 0.65)[i] * p
                x = arm_x - (i - 1.5) * 0.235 * p
                z = wrist_z - p * (1.0 - 0.029 * (i - 1) ** 2)
                yield add(digit + "1", "palm", x, 0, z)
                yield add(digit + "2", digit + "1", x, 0, z - 0.45 * reach)
                yield add(digit + "3", digit + "2", x, 0, z - 0.76 * reach)
                yield add(digit + "Tip", digit + "3", x, 0, z - reach)
            for i, extent in enumerate((0.3, 0.60, 0.84, 1.085)):
                name = "thumb" + ("Tip" if i == 3 else str(i + 1))
                parent = "thumb" + str(i) if i else "palm"
                yield add(name, parent, arm_x + 0.378 * p, -0.124 * p, wrist_z - extent * p)
            # Hip to heel, ball of the foot and toe.
            x = self.hip_width / 2
            yield add("hip", "pelvis", x, 0, self.hip)
            yield add("knee", "hip", x, -0.025, self.knee)
            yield add("ankle", "knee", x, 0, self.ankle)
            yield add("toe", "ankle", x, -0.72 * self.foot, self.ankle * 0.37)
            yield add("tip", "toe", x, -self.foot, self.ankle * 0.32)

    def skeleton(self, extra=()):
        return Skeleton((*self.joints(), *extra))


def human_skeleton(height=1.80):
    """Build a neutral human rig, uniformly scaled to a requested standing height."""
    if not np.isfinite(height) or height <= 0:
        raise ValueError("Height must be finite and positive")
    return Skeleton(
        Joint(j.name, j.parent, tuple(np.multiply(j.position, height / 1.8)))
        for j in Anatomy().joints()
    )


def fingers(pose, sign, curl, spread=0, time=0):
    """Close each finger progressively. Curl 0 is relaxed, 1 wraps a grip."""
    suffix = "." + sign
    side = 1 if sign == "L" else -1
    for i, digit in enumerate(FINGERS):
        flex = curl + (0.035 * i + 0.033 * sin(time * 9.0 + i)) * (1 - curl)
        angle = side * (i - 1.46) * (3 + 10 * spread) * (1 - curl)
        pose.turn(digit + "1" + suffix, (-3 - 69 * flex, angle, 0))
        pose.turn(digit + "2" + suffix, (-3 - 89 * flex, 0, 0))
        pose.turn(digit + "3" + suffix, (-1 - 51 * flex, 0, 0))
    pose.turn("thumb1" + suffix, (-15 - 50 * curl, -side * (43 + 10 * spread - 45 * curl), 0))
    pose.turn("thumb2" + suffix, (-4 + 15 * curl, side * (5 + 48 * curl), -side * 4))
    pose.turn("thumb3" + suffix, (-6 + 20 * curl, side * (6 + 12 * curl), 0))
    return pose
