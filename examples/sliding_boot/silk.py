# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""A knotted scarf with two bias-cut ends trailing behind the moving shoulder."""

from functools import lru_cache

import numpy as np

from examples.test663.actors import BRIN
from fableframe import RibbonTrack, merge
from fableframe.geometry import Material as M
from fableframe.geometry import normalize, rgb, surface, tube, xyz
from fableframe.groom import frames


def knot(knight):
    """Match the two ends to the same knot sewn to the collar."""
    dz = knight.actor.body.shoulder - BRIN.shoulder
    return (knight.pose.deform_matrix("T2") @ [-0.119, 0.102, 1.113 + dz, 1])[:3]


def support(knight):
    p = knight.pose
    root = knot(knight)
    # The knot faces out over the back of the right shoulder. The entire
    # cloth is in actor space so gravity stays vertical as the chest turns.
    nape = p.matrix("T2")[:3, :3]
    guide = nape @ (-0.75, 0.69, 0.376)
    return np.r_[root, guide]


@lru_cache(maxsize=8)
def tails(action, second, duration):
    """Sample the actual knot trajectory, including anticipation and recovery."""
    rate = 24
    samples = np.arange(1 + round(rate * duration)) / rate
    keys = np.array([support(action(t, second)) for t in samples])
    # Upsample the body keys before integrating the much lighter fabric.
    clock = np.arange(1 + round(rate * duration * 5)) / (rate * 5)
    keys = np.stack([np.interp(clock, samples, row) for row in keys.T], axis=1)
    guides = keys[:, 3:]
    phase = 0.556 if second else 0
    gust = np.sin(3.91 * clock - phase) + 0.577 * np.sin(6.77 * clock + phase)
    wind = xyz(-4.044 - 1.387 * gust, 5.484 + 1.546 * gust, -9.81 + 1.03 * np.cos(4.861 * clock))
    return tuple(
        RibbonTrack(
            keys[:, :3],
            guides + np.array([0.783 * j, 0.398 * j, -0.536 * j]),
            acceleration=wind * (1 - 0.123 * j) + [2.95 * j, 1.836 * j, -3.27 * j],
            length=0.742 - 0.136 * j,
            rate=rate * 5,
            links=21 - 3 * j,
            drag=3.538 + 0.474 * j,
            bend=0.812 - 0.114 * j,
            iterations=18,
            settle=2.3,
        )
        for j in (0, 1)
    )


def strip(knight, t, track, j):
    path = track.at(t, origin=knot(knight))
    # Transport the fold axes without using the projected camera direction.
    a, b = frames(path[None], normal=(0, 0, 1))
    u = np.linspace(0, 1, len(path))[:, None]
    v = np.linspace(-1, 1, 23)[None]
    phase = t * 9.137 - 9.8 * u + 2.47 * j + 0.382 * knight.second
    roll = -0.137 + 0.319 * j + 0.663 * u * np.sin(phase * 0.684 + 1.89)
    wide = a[0] * np.cos(roll) + b[0] * np.sin(roll)
    deep = b[0] * np.cos(roll) - a[0] * np.sin(roll)
    width = (0.061 - 0.017 * j) * (1 - 0.61 * np.exp(-((u / 0.236) ** 2)) - 0.093 * u**4)
    pleat = (0.0071 + 0.0058 * (1 - u)) * (np.sin(5.71 * v + 0.59 * phase) - np.sin(0.59 * phase))
    bias = (0.056 - 0.018 * j) * u**7 * abs(v) ** 1.14
    tangent = normalize(np.gradient(path, axis=0))
    return (
        path[:, None]
        + wide[:, None] * (v * width)[..., None]
        + deep[:, None] * pleat[..., None]
        + tangent[:, None] * bias[..., None]
    )


def silk(knight, t, tracks):
    pieces = []
    for j, track in enumerate(tracks):
        cloth = strip(knight, t, track, j)
        u = np.linspace(0, 1, len(cloth))[:, None]
        v = np.linspace(-1, 1, cloth.shape[1])[None]
        color = (
            rgb("c11632" if j else "e12331") * (0.889 + 0.139 * np.cos(4.3 * v + 4.8 * u))[..., None]
        )
        color[:, [1, -2]] *= 0.502
        color[-2] *= 0.659
        pieces.append(surface(cloth, color, M.FABRIC))
        for seam in (cloth[:, 0], cloth[:, -1], cloth[-1]):
            pieces.append(tube(seam, 0.00134, "f19a49", M.FABRIC, n=5))
    return merge(pieces)
