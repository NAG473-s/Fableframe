# SPDX-License-Identifier: Apache-2.0
"""Reusable facial controls, timed speech poses and matching-topology blend shapes."""

from bisect import bisect_right
from dataclasses import astuple, dataclass
from math import atan2, cos, degrees, hypot, isfinite, sin

import numpy as np

from .animation import curve
from .biped import SIDES
from .geometry import Mesh, normalize


def _range(value, lower=0):
    if not lower <= value <= 1:
        raise ValueError(f"Expected a facial weight between {lower} and 1")


@dataclass(frozen=True)
class Mouth:
    """Independent jaw, lip rounding, width, closure and tongue channels."""

    opening: float = 0
    roundness: float = 0
    spread: float = 0
    seal: float = 0
    tongue: float = 0

    def __post_init__(self):
        for weight in astuple(self):
            _range(weight)


VISEMES = {
    "rest": Mouth(),
    "MBP": Mouth(seal=1),
    "FV": Mouth(0.13, 0.02, 0.18, 0.41),
    "TH": Mouth(0.26, 0, 0.15, 0, 0.95),
    "L": Mouth(0.33, 0, 0.16, 0, 1),
    "TDN": Mouth(0.16, 0.05, 0.15, 0, 0.81),
    "KG": Mouth(0.38, 0.06, 0.18),
    "SZ": Mouth(0.09, 0, 0.52),
    "SH": Mouth(0.14, 0.46),
    "R": Mouth(0.21, 0.41, 0, 0, 0.35),
    "AA": Mouth(0.94, 0.06, 0.24),
    "EH": Mouth(0.56, 0, 0.51),
    "EE": Mouth(0.26, 0, 0.94),
    "OH": Mouth(0.71, 0.81),
    "OO": Mouth(0.25, 0.99),
}


class VisemeTrack:
    """Interpolate mouth shapes through manually timed phonetic landmarks.

    A cue specifies its peak, in seconds. Place rest keys before and after
    a phrase, and two identical closed keys to hold a consonant.
    """

    def __init__(self, *keys):
        if not keys:
            raise ValueError("Provide at least one speech cue")
        poses = []
        for t, name in keys:
            if not isfinite(t) or (poses and t <= poses[-1][0]):
                raise ValueError("Use finite, strictly increasing cue times")
            mouth = VISEMES.get(name) if isinstance(name, str) else name
            if not isinstance(mouth, Mouth):
                raise ValueError(f"Unknown mouth shape {name!r}")
            poses.append((t, astuple(mouth)))
        self.keys = tuple(poses)

    def at(self, t):
        if not isfinite(t):
            raise ValueError("Expected finite speech time")
        return Mouth(*(min(1.0, max(0.0, w)) for w in curve(t, *self.keys)))


def _eye_turns(pose, target):
    focus = None if target is None else np.asarray(target, float)
    if focus is not None and (focus.shape != (3,) or not np.isfinite(focus).all()):
        raise ValueError("Expected a finite world-space gaze target")
    skull = pose.matrix("head")[:3, :3]
    rotations = {}
    for _, sign in SIDES:
        eye = "eye." + sign
        pitch = yaw = 0
        if focus is not None:
            x, y, z = skull.T @ (focus - pose.point(eye))
            if hypot(x, y, z) < 1e-8:
                raise ValueError("Gaze target coincides with an eye")
            pitch = min(23, max(-27, -degrees(atan2(z, hypot(x, y)))))
            if hypot(x, y) > 1e-8:
                yaw = min(35, max(-35, degrees(atan2(x, -y))))
        rotations[eye] = (pitch, 0, yaw)
    return rotations


def aim_eyes(pose, target):
    """Turn only the eyes toward a world point, preserving keyed lids and speech.

    Use this after neck and head turns on a performance with its own face
    controls. As with Expression.apply, a target of None looks straight ahead.
    """
    return pose.turn_many(_eye_turns(pose, target))


@dataclass(frozen=True)
class Expression:
    """A signed smile and brows, independent left and right lid closures."""

    smile: float = 0
    brows: float = 0
    asymmetry: float = 0
    blink_left: float = 0
    blink_right: float = 0
    mouth: Mouth = Mouth()
    smile_bias: float | None = None
    squint: float = 0
    furrow: float = 0
    flare: float = 0

    def __post_init__(self):
        for value in (self.smile, self.brows, self.asymmetry):
            _range(value, -1)
        if self.smile_bias is not None:
            _range(self.smile_bias, -1)
        for value in (self.blink_left, self.blink_right, self.squint, self.furrow, self.flare):
            _range(value)
        if not isinstance(self.mouth, Mouth):
            raise ValueError("Use a Mouth pose or a sampled viseme")

    @property
    def corners(self):
        """Keep older performances linked unless the mouth has its own timing."""
        return self.asymmetry if self.smile_bias is None else self.smile_bias

    def apply(self, pose, target=None):
        """Set local face joint rotations and optionally converge on a world target.

        The lids react to vertical eye movement. Limit each eye independently
        for close subjects and points outside the comfortable gaze range.
        """
        eyes = _eye_turns(pose, target)
        mouth = self.mouth
        opening = mouth.opening * (1 - mouth.seal)
        rotations = {
            "jaw": (12 * opening, 0, 0),
            "lipTop": (-12 * mouth.roundness + 7 * mouth.seal, 0, 0),
            "lipBottom": (18 * mouth.roundness - 15 * mouth.seal, 0, 0),
            "tongue": (-12 * mouth.tongue, 0, 0),
            "tongueTip": (-23 * mouth.tongue, 0, 0),
        }
        for side, sign in SIDES:
            suffix = "." + sign
            blink = self.blink_left if side > 0 else self.blink_right
            pitch, _, yaw = eyes["eye" + suffix]
            brow = min(1.0, max(-1.0, self.brows + side * self.asymmetry * 0.5))
            smile = min(1.0, max(-1.0, self.smile + side * self.corners * 0.2))
            tighten = self.squint * (1 - blink)
            rotations["eye" + suffix] = (pitch, 0, yaw)
            rotations["lidTop" + suffix] = (blink * 54 + pitch * (1 - blink) * 0.61 + 8 * tighten, 0, 0)
            rotations["lidBottom" + suffix] = (-blink * 18 - 6 * max(smile, 0) - 13 * tighten, 0, 0)
            rotations["brow" + suffix] = (-23 * brow + 6 * self.furrow, 5 * side * brow, 0)
            rotations["browInner" + suffix] = (
                -21 * brow + 15 * self.furrow,
                -12 * side * brow,
                -side * 11 * self.furrow,
            )
            rotations["browOuter" + suffix] = (-14 * brow, 7 * side * brow, 0)
            rotations["cheek" + suffix] = (-14 * smile - 7 * self.squint, side * 6 * smile, 0)
            rotations["nostril" + suffix] = (-4 * self.flare, side * 12 * self.flare, 0)
            rotations["lipCorner" + suffix] = (
                -23 * smile,
                side * 11 * smile,
                side * (19 * mouth.spread - 25 * mouth.roundness),
            )
            rotations["lipUpper" + suffix] = (
                -9 * opening + 7 * mouth.seal,
                0,
                -side * 11 * mouth.roundness,
            )
            rotations["lipLower" + suffix] = (
                8 * opening - 16 * mouth.seal,
                0,
                -side * 11 * mouth.roundness,
            )
        return pose.turn_many(rotations)


class GazeTrack:
    """Timed fixations on named, moving 3D targets.

    Each key gives the arrival time and target name. A third value overrides
    the duration of the incoming saccade in seconds. Endpoints are sampled
    live in the same space as the midpoint of the two eyes. Use that space
    for the returned point when calling Expression.apply.
    """

    def __init__(self, *keys, duration=0.085):
        if not keys:
            raise ValueError("Provide at least one gaze target")
        if not isfinite(duration) or duration <= 0:
            raise ValueError("Expected a positive saccade duration")
        cues = []
        for key in keys:
            if len(key) not in (2, 3):
                raise ValueError("A gaze cue needs time, target and optional duration")
            time, name = key[:2]
            length = key[2] if len(key) == 3 else duration
            if not isinstance(name, str) or not name or not isfinite(time):
                raise ValueError("Expected a finite gaze time and nonempty target name")
            if not isfinite(length) or length <= 0:
                raise ValueError("Expected a positive saccade duration")
            if cues and (time <= cues[-1][0] or length > time - cues[-1][0] + 1e-10):
                raise ValueError("Saccades must be ordered without overlap")
            cues.append((time, name, length))
        self.keys = tuple(cues)

    def at(self, t, origin, targets):
        """Return the common 3D fixation point for the current time."""
        if not isfinite(t):
            raise ValueError("Expected finite gaze time")
        origin = np.asarray(origin, dtype=float)
        if origin.shape != (3,) or not np.isfinite(origin).all():
            raise ValueError("Expected a finite midpoint of the eyes")

        def point(i):
            name = self.keys[i][1]
            if name not in targets:
                raise ValueError(f"Missing gaze target {name!r}")
            target = np.array(targets[name], dtype=float)
            if target.shape != (3,) or not np.isfinite(target).all():
                raise ValueError("Expected a finite gaze target")
            radius = np.linalg.norm(target - origin)
            if not isfinite(radius) or radius < 1e-8:
                raise ValueError("Gaze target must be distinct from the eye midpoint")
            return target, radius

        i = bisect_right(self.keys, t, key=lambda cue: cue[0])
        a, near = point(max(0, i - 1))
        if i == 0 or i == len(self.keys):
            return a
        time, _, duration = self.keys[i]
        if t <= time - duration:
            return a
        b, far = point(i)
        u = 1 - (time - t) / duration
        # A minimum-jerk profile starts and ends with zero angular
        # velocity and acceleration relative to the moving fixations.
        w = u**3 * (10 + u * (-15 + 6 * u))
        x, y = (a - origin) / near, (b - origin) / far
        dot = float(x @ y)
        tangent = y - x * dot
        sine = np.linalg.norm(tangent)
        if sine < 1e-9:
            if dot < 0:
                raise ValueError("Use an intermediate fixation for opposite targets")
            axis = x
        else:
            angle = atan2(sine, dot) * w
            axis = cos(angle) * x + sin(angle) / sine * tangent
        # Interpolate inverse distance so a long move from a near prop
        # to a distant partner does not snap the eyes out of convergence.
        return origin + axis / ((1 - w) / near + w / far)


class BlendShapes:
    """Precompute sparse position and normal deltas against a neutral mesh.

    All shapes share vertex order and faces. Colour, material and UVs come
    from the neutral mesh. Weights are additive and evaluated in fixed order.
    """

    def __init__(self, neutral, **shapes):
        if not shapes:
            raise ValueError("Provide at least one named shape")
        self.base = np.array(neutral.vertices, dtype=np.float32, copy=True)
        self.faces = np.array(neutral.faces, copy=True)
        if (
            self.base.ndim != 2
            or self.base.shape[1] != 12
            or self.faces.ndim != 2
            or self.faces.shape[1] != 3
            or not np.isfinite(self.base).all()
        ):
            raise ValueError("Expected a finite neutral mesh")
        self.deltas = {}
        for name, mesh in sorted(shapes.items()):
            if (
                not name
                or mesh.vertices.shape != self.base.shape
                or not np.array_equal(self.faces, mesh.faces)
            ):
                raise ValueError("Blend shapes must have names and matching topology")
            delta = np.asarray(mesh.vertices[:, :6], dtype=np.float32) - self.base[:, :6]
            if not np.isfinite(delta).all():
                raise ValueError("Shape deltas must be finite")
            active = np.flatnonzero(np.any(delta != 0, axis=1))
            if len(active) * 2 > len(delta):
                self.deltas[name] = (slice(None), delta)
            else:
                self.deltas[name] = (active, delta[active])

    def deform(self, **weights):
        if weights.keys() - self.deltas.keys():
            raise ValueError("Unknown blend shape")
        result = self.base.copy()
        changed = False
        for name, (indices, delta) in self.deltas.items():
            value = weights.get(name, 0)
            _range(value)
            if value:
                result[indices, :6] += value * delta
                changed = True
        if changed:
            normals = result[:, 3:6]
            flat = np.linalg.norm(normals, axis=1) < 1e-8
            normals[flat] = self.base[flat, 3:6]
            normals[:] = normalize(normals)
        return Mesh(result, self.faces.copy())
