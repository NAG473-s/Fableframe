# SPDX-License-Identifier: Apache-2.0
"""Camera blocking, focus pulls and projection on the renderer's 36 mm long gate."""

from dataclasses import replace
from math import cos, exp2, hypot, isfinite, log2, radians, sin

import numpy as np

from .animation import curve
from .effects import camera_axes
from .renderer import Camera


def _point(value):
    point = np.asarray(value, dtype=float)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError("Expected a finite world point")
    return point


def _gate(size):
    w, h = size
    if not (isfinite(w) and isfinite(h) and w > 0 and h > 0):
        raise ValueError("Expected positive image dimensions")
    return np.array([w, h], dtype=float)


def _depth(camera):
    direction = _point(camera.target) - _point(camera.eye)
    distance = hypot(*direction)
    if (
        distance < 1e-8
        or not all(map(isfinite, (distance, camera.lens, camera.fstop, camera.roll)))
        or min(camera.lens, camera.fstop) <= 0
    ):
        raise ValueError("The camera needs a distinct target, a positive lens and aperture")
    return direction / distance, distance


def _axes(camera):
    forward, _ = _depth(camera)
    right, up = camera_axes(camera)
    return np.stack((right, -up, forward))


def _points(points):
    values = np.asarray(points, dtype=float)
    if values.ndim == 0 or values.shape[-1] != 3 or not np.isfinite(values).all():
        raise ValueError("Expected finite coordinates with three components")
    return values


def project(camera, points, size):
    """Project world positions to continuous (pixel x, pixel y, depth in metres).

    Pixel (0, 0) is the centre of the first pixel. Off-screen points are
    valid. The perspective divide requires points in front of the camera.
    """
    gate = _gate(size)
    local = (_points(points) - camera.eye) @ _axes(camera).T
    if np.any(local[..., 2] <= 0):
        raise ValueError("Expected points in front of the camera")
    local[..., :2] *= gate.max() * camera.lens / 36 / local[..., 2:]
    local[..., :2] += (gate - 1) / 2
    return local


def unproject(camera, pixels, size):
    """Place a point or batch of (x, y, depth) on its camera ray."""
    gate = _gate(size)
    local = _points(pixels).copy()
    if np.any(local[..., 2] <= 0):
        raise ValueError("Depth must be positive")
    local[..., :2] -= (gate - 1) / 2
    local[..., :2] *= local[..., 2:] * 36 / (gate.max() * camera.lens)
    return camera.eye + local @ _axes(camera)


def pull_focus(camera, start, end=None, amount=0):
    """Return a camera focused between two world points or axial distances.

    The lens interpolates in dioptres, so a change in amount moves the
    circle of confusion steadily. Supply a single point for follow focus.
    """
    axis, _ = _depth(camera)

    def reciprocal(p):
        depth = float(p) if np.isscalar(p) else float((_point(p) - camera.eye) @ axis)
        if not isfinite(depth) or depth <= 0:
            raise ValueError("Focus must be in front of the camera")
        return 1 / depth

    if not 0 <= amount <= 1:
        raise ValueError("Use a focus fraction from 0 to 1")
    a = reciprocal(start)
    b = a if end is None else reciprocal(end)
    return replace(camera, focus=1 / ((1 - amount) * a + amount * b))


def orbit(
    subject,
    gate,
    azimuth=0,
    elevation=0,
    *,
    lens=50,
    fstop=2.8,
    roll=0,
    focus=None,
    screen=(0.5, 0.5),
    size=(1080, 1920),
):
    """Compose a subject at normalized screen coordinates measured from the top left.

    Gate is the visible length of the long image side in metres at the
    subject. Zero azimuth looks from negative Y, positive elevation looks
    down. Varying the lens with a fixed gate produces a dolly zoom.
    """
    x, y = screen
    if (
        not all(map(isfinite, (gate, azimuth, elevation, x, y)))
        or gate <= 0
        or not -90 <= elevation <= 90
    ):
        raise ValueError("Expected a positive gate, finite framing and elevation within 90 degrees")
    dimensions = _gate(size)
    a, e = radians(azimuth), radians(elevation)
    distance = gate * lens / 36
    axis = np.array([sin(a) * cos(e), -cos(a) * cos(e), sin(e)])
    center = _point(subject)
    camera = Camera(tuple(center + axis * distance), tuple(center), lens, distance, fstop, roll)
    basis = _axes(camera)
    offset = (np.array([x, y]) - 0.5) * dimensions * (gate / dimensions.max())
    target = center - offset @ basis[:2]
    camera = replace(camera, target=tuple(target), eye=tuple(target + axis * distance))
    return camera if focus is None else pull_focus(camera, focus)


class CameraTrack:
    """Smooth camera keys in seconds with continuous velocity at inner keys."""

    def __init__(self, *keys):
        if not keys:
            raise ValueError("Supply at least one (time, Camera) key")
        packed = []
        roll = None
        self.autofocus = True
        for t, camera in keys:
            if not isinstance(camera, Camera) or not isfinite(t) or (packed and t <= packed[-1][0]):
                raise ValueError("Camera keys require strictly increasing finite times")
            _, depth = _depth(camera)
            if camera.focus is not None:
                self.autofocus = False
                depth = camera.focus
            if not isfinite(depth) or depth <= 0:
                raise ValueError("Use positive focus distances")
            # Unwrap angles before fitting the curve to take the short way around.
            if roll is None:
                roll = camera.roll
            else:
                delta = (camera.roll - roll) % 360
                roll += delta if delta <= 180 else delta - 360
            values = (
                *camera.eye,
                *camera.target,
                log2(camera.lens),
                1 / depth,
                log2(camera.fstop),
                roll,
            )
            packed.append((t, values))
        self.keys = tuple(packed)

    def at(self, t):
        if not isfinite(t):
            raise ValueError("Expected a finite camera time")
        state = curve(t, *self.keys)
        lens, power, stop, roll = state[6:]
        focus = None if self.autofocus else 1 / power
        camera = Camera(state[:3], state[3:6], exp2(lens), focus, exp2(stop), roll)
        _depth(camera)
        return camera
