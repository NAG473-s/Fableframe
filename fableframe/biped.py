# SPDX-License-Identifier: Apache-2.0
"""Parametric biped armature. Left is the actor's left, positive model X."""

from dataclasses import dataclass
from math import pi, sin

import numpy as np

from .skeleton import Joint, Skeleton

SIDES = ((-1, "R"), (1, "L"))
FINGERS = ("index", "middle", "ring", "little")
TOES = ("great", "second", "third", "fourth", "fifth")
LUMBAR = tuple(f"L{i}" for i in range(5, 0, -1))
THORACIC = tuple(f"T{i}" for i in range(12, 0, -1))
CERVICAL = tuple(f"C{i}" for i in range(7, 0, -1))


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
        # Five lumbar, twelve thoracic and seven cervical joints around a
        # neutral S curve. Named control frames sit between the major regions.
        parent = "pelvis"
        for chain, bottom, top in (
            (LUMBAR, 0, 0.28),
            (("spine", *THORACIC[:5]), 0.28, 0.60),
            (("chest", *THORACIC[5:]), 0.60, 1.02),
        ):
            for i, name in enumerate(chain):
                u = bottom + (top - bottom) * (i + 1) / (len(chain) + 1)
                if name in ("spine", "chest"):
                    u = bottom
                y = 0.046 * spine * sin(2 * pi * (u - 0.42))
                yield joint(name, parent, 0, y, self.hip + u * spine)
                parent = name
        yield joint("neck", parent, 0, 0, self.neck)
        parent = "neck"
        for i, name in enumerate(CERVICAL):
            u = (i + 1) / 8
            yield joint(name, parent, 0, -0.22 * r * u, self.neck + (self.head - self.neck) * u)
            parent = name
        yield joint("head", parent, 0, -0.22 * r, self.head)
        yield joint("jaw", "head", 0, -0.33 * r, self.head - 0.21 * r)
        for name, parent, y, z in (
            ("chin", "jaw", -0.78, -0.91),
            ("tongue", "jaw", -0.82, -0.57),
            ("tongueTip", "tongue", -0.98, -0.54),
            ("lipTop", "head", -0.906, -0.54),
            ("lipBottom", "jaw", -0.90, -0.67),
            ("nose", "head", -1.11, -0.308),
        ):
            yield joint(name, parent, 0, (y - 0.22) * r, self.head + z * r)
        for side, sign in SIDES:

            def add(name, parent, x, y, z):
                suffix = "." + sign
                parent = (
                    parent if parent in ("head", "chest", "pelvis", "T1", "jaw") else parent + suffix
                )
                return joint(name + suffix, parent, side * x, y, z)

            yield add("eye", "head", self.eye_spacing / 2, -0.90 * r, self.head - 0.05 * r)
            for name, x, y, z in (
                ("browInner", 0.15, -0.93, 0.181),
                ("brow", 0.385, -0.877, 0.252),
                ("browOuter", 0.61, -0.673, 0.199),
                ("lidTop", 0.37, -0.812, 0.065),
                ("lidBottom", 0.37, -0.818, -0.152),
                ("cheek", 0.505, -0.827, -0.32),
                ("nostril", 0.091, -1.047, -0.39),
                ("lipCorner", 0.27, -0.798, -0.576),
                ("lipUpper", 0.127, -0.878, -0.546),
                ("lipLower", 0.131, -0.873, -0.653),
            ):
                yield add(
                    name,
                    "jaw" if name == "lipLower" else "head",
                    x * r,
                    (y - 0.22) * r,
                    self.head + z * r,
                )
            # Shoulder girdle, upper arm and forearm.
            arm_x = self.shoulder_width / 2
            elbow_z = self.shoulder - self.upper_arm
            wrist_z = elbow_z - self.forearm
            yield add("clavicle", "T1", arm_x * 0.22, 0.01, self.shoulder - 0.027)
            yield add("scapula", "clavicle", 0.78 * arm_x, 0.18 * spine, self.shoulder - 0.15 * spine)
            yield add("shoulder", "clavicle", arm_x, 0, self.shoulder)
            yield add("upperTwist", "shoulder", arm_x, 0, self.shoulder - 0.56 * self.upper_arm)
            yield add("elbow", "shoulder", arm_x, 0, elbow_z)
            yield add("foreTwist", "elbow", arm_x, 0, elbow_z - 0.59 * self.forearm)
            yield add("wrist", "elbow", arm_x, 0, wrist_z)
            # Neutral palms face forward with the fingertips pointing down.
            p = self.palm
            yield add("carpus", "wrist", arm_x, 0, wrist_z - 0.21 * p)
            yield add("palm", "carpus", arm_x, 0, wrist_z - 0.39 * p)
            for i, digit in enumerate(FINGERS):
                reach = (0.82, 0.89, 0.81, 0.65)[i] * p
                x = arm_x - (i - 1.5) * 0.235 * p
                z = wrist_z - p * (1.0 - 0.029 * (i - 1) ** 2)
                yield add(digit + "Base", "palm", arm_x * 0.20 + x * 0.80, 0, wrist_z - 0.53 * p)
                yield add(digit + "1", digit + "Base", x, 0, z)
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
            yield add("thighTwist", "hip", x, -0.012, (self.knee + self.hip) * 0.5)
            yield add("knee", "hip", x, -0.025, self.knee)
            yield add("patella", "knee", x, -0.025 - self.ankle * 0.68, self.knee)
            yield add("ankle", "knee", x, 0, self.ankle)
            yield add("heel", "ankle", x, 0.247 * self.foot, self.ankle * 0.28)
            yield add("toe", "ankle", x, -0.65 * self.foot, self.ankle * 0.37)
            yield add("tip", "toe", x, -self.foot, self.ankle * 0.32)
            for i, toe in enumerate(TOES):
                reach = self.foot * (1.0 - 0.0105 * i * i)
                lateral = x + (i - 2) * 0.105 * self.foot
                parent = "toe"
                count = 2 if not i else 3
                for j in range(count + 1):
                    name = toe + ("Tip" if j == count else str(j + 1))
                    u = j / count
                    yield add(
                        name,
                        parent,
                        lateral,
                        -(0.71 * self.foot * (1 - u) + reach * u),
                        (0.32 - u * 0.08) * self.ankle,
                    )
                    parent = name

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


def fingers(pose, sign, curl, spread=0, time=0, *, curls=None):
    """Close each finger progressively. Curl 0 is relaxed, 1 wraps a grip.

    Supply a mapping of digit names to individual curls to isolate a gesture
    or delay the wrap of the outer fingers. Unspecified digits keep curl.
    """
    if curls is None:
        curls = {}
    if set(curls) - {*FINGERS, "thumb"} or not all(0 <= value <= 1 for value in curls.values()):
        raise ValueError("Individual curls need known digits and values between 0 and 1")
    suffix = "." + sign
    side = 1 if sign == "L" else -1
    grip = curl
    for i, digit in enumerate(FINGERS):
        curl = curls.get(digit, grip)
        flex = curl + (0.035 * i + 0.033 * sin(time * 9.0 + i)) * (1 - curl)
        angle = side * (i - 1.46) * (3 + 10 * spread) * (1 - curl)
        pose.turn(digit + "Base" + suffix, (-curl * 4 * (i / 3) ** 2, 0, (i - 1.5) * 2.5 * side * curl))
        pose.turn(digit + "1" + suffix, (-3 - 69 * flex, angle, 0))
        pose.turn(digit + "2" + suffix, (-3 - 89 * flex, 0, 0))
        pose.turn(digit + "3" + suffix, (-1 - 51 * flex, 0, 0))
    curl = curls.get("thumb", grip)
    pose.turn("thumb1" + suffix, (-15 - 50 * curl, -side * (43 + 10 * spread - 45 * curl), 0))
    pose.turn("thumb2" + suffix, (-4 + 15 * curl, side * (5 + 48 * curl), -side * 4))
    pose.turn("thumb3" + suffix, (-6 + 20 * curl, side * (6 + 12 * curl), 0))
    return pose
