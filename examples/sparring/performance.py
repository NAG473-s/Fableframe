# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""A sparring match for the new Brin and King Mallow, in story frames."""

from dataclasses import dataclass

import numpy as np

from examples.sliding_boot.players import Knight
from examples.test663.actors import Actor
from examples.test663.duel import A, B
from examples.test663.props import SWORD_TIP as EDGE
from examples.test663.props import point
from fableframe.animation import curve, ease
from fableframe.geometry import transform
from fableframe.skeleton import _blend_rotation as blend
from fableframe.skeleton import basis

from .acting import glance, hero, king
from .grip import grip, local

# The head and buckler meet at their centre studs. Leave 0.1 mm of clearance.
MAUL_FACE = (0, -0.3801, 0.78)
SHIELD_FACE = (0, -0.17543, 0)


@dataclass(frozen=True)
class Pair:
    brin: Knight
    mallow: Actor

    @property
    def shield(self):
        return point(A @ self.brin.actor.shield, np.multiply(SHIELD_FACE, 0.741))

    @property
    def edge(self):
        return point(A @ self.brin.actor.weapon, np.multiply(EDGE, 0.826))

    @property
    def hammer(self):
        return point(B @ self.mallow.weapon, MAUL_FACE)


def sword(f, actor):
    """The blade stays outside the elbow during the backswing."""
    xyz = curve(
        f,
        (127, (-0.74, -0.65, 1.04)),
        (138, (-0.74, -0.68, 0.93)),
        (149, (-0.80, -0.79, 0.89)),
        (156, (-1.06, -0.94, 0.72)),
        (165, (-1.165, -0.913, 0.716)),
        (171, (-1.096, -0.817, 0.693)),
        (175, (-0.77, -0.81, 0.73)),
        (180, (-0.427, -0.443, 1.124)),
        (183, (-0.521, -0.57, 1.04)),
        (188, (-0.685, -0.74, 1.06)),
        (197, (-0.84, -0.84, 0.898)),
        (205, (-0.766, -0.899, 0.475)),
        (210, (-0.779, -0.889, 0.456)),
        (218, (-0.951, -0.853, 0.849)),
        (224, (-0.912, -0.769, 1.043)),
        (232, (-0.782, -0.679, 1.023)),
        (245, (-0.761, -0.67, 1.064)),
        (255, (-0.832, -0.721, 0.93)),
        (267, (-0.86, -0.69, 0.869)),
        (276, (-0.84, -0.685, 0.896)),
    )
    shaft = curve(
        f,
        (127, (0.53, 0.02, 0.87)),
        (138, (0.91, 0.17, 0.412)),
        (149, (0.90, -0.03, 0.443)),
        (156, (0.913, -0.247, 0.328)),
        (165, (0.85, -0.46, -0.12)),
        (171, (0.822, -0.525, -0.201)),
        (175, (0.858, -0.322, -0.172)),
        (180, (0.728, 0.074, 0.714)),
        (184, (0.324, -0.066, 0.971)),
        (193, (0.42, -0.473, 0.931)),
        (199, (0.519, -0.63, 0.51)),
        (206, (0.871, -0.778, 0.012)),
        (211, (0.949, -0.731, 0.069)),
        (222, (0.739, -0.17, 0.71)),
        (230, (0.58, -0.14, 0.81)),
        (246, (0.61, -0.16, 0.75)),
        (263, (0.893, -0.131, 0.317)),
        (275, (0.847, -0.165, 0.39)),
    )
    pole = curve(
        f,
        (126, (-1.272, -0.91, 0.61)),
        (158, (-1.6, -0.94, 0.59)),
        (170, (-1.485, -0.802, 0.75)),
        (175, (-1.037, -0.801, 0.879)),
        (180, (-0.546, -0.667, 1.481)),
        (185, (-0.93, -0.929, 0.724)),
        (201, (-1.48, -0.876, 0.461)),
        (211, (-1.51, -0.935, 0.219)),
        (227, (-1.47, -0.937, 0.631)),
    )
    axes = A[:3, :3].T @ basis(shaft, (0, -1, 0))
    return grip(actor, "R", local(A, xyz), axes, local(A, pole))


def hammer(f, pair):
    """Bring the hammer down onto the shield, parry and swing wide."""
    block = ease(f, 149, 154) - ease(f, 157, 162)
    counter = ease(f, 174, 179) - ease(f, 180, 185)
    pos = curve(
        f,
        (126, (0.269, 0.439, 0.936)),
        (136, (0.427, 0.53, 1.391)),
        (142, (0.312, 0.907, 1.938)),
        (148, (0.281, 0.911, 2.071)),
        (151, (0.235, 0.383, 1.879)),
        (154, (0.25, -0.1, 1.13)),
        (157, (0.14, -0.17, 1.0)),
        (163, (0.258, -0.098, 1.188)),
        (166.25, (0.375, -0.012, 1.365)),
        (169, (0.31, 0.132, 1.543)),
        (174, (0.268, 0.36, 1.79)),
        (180, (0.304, 0.495, 1.929)),
        (185, (0.327, 0.677, 2.140)),
        (194, (0.713, 1.411, 1.668)),
        (199, (0.47, 1.31, 1.64)),
        (203, (-0.12, 0.516, 1.71)),
        (206, (-0.148, -0.361, 1.862)),
        (210, (0.309, -1.037, 1.702)),
        (215, (0.658, -1.223, 1.309)),
        (219, (0.746, -0.955, 1.216)),
        (225, (0.624, -0.293, 1.098)),
        (232, (0.218, 0.083, 1.045)),
        (245, (0.25, 0.19, 0.938)),
        (257, (0.298, 0.257, 0.808)),
        (274, (0.323, 0.279, 0.86)),
    )
    shaft = curve(
        f,
        (126, (-0.77, -0.33, -0.23)),
        (136, (-0.49, -0.277, 0.761)),
        (143, (-0.18, 0.36, 0.955)),
        (148, (-0.126, 0.519, 0.865)),
        (151, (-0.403, 0.416, 0.827)),
        (154, (-0.71, 0.04, 0.71)),
        (157, (-0.75, 0.04, 0.66)),
        (164, (-0.92, -0.125, 0.348)),
        (167, (-0.908, 0.019, -0.163)),
        (170, (-0.815, -0.552, -0.458)),
        (175, (-0.42, -0.972, -0.189)),
        (180, (-0.359, -0.949, 0.081)),
        (185, (-0.462, -0.653, 0.431)),
        (190, (-0.892, 0.27, 0.337)),
        (196, (-0.554, 0.803, 0.245)),
        (201, (-0.956, 0.544, 0.025)),
        (206, (-0.922, -0.371, 0.218)),
        (210, (-0.671, -0.816, 0.023)),
        (215, (-0.316, -0.881, -0.088)),
        (220, (-0.285, -0.956, -0.048)),
        (225, (-0.827, -0.533, 0.231)),
        (232, (-0.63, -0.55, 0.539)),
        (247, (-0.73, -0.638, 0.198)),
        (264, (-0.69, -0.608, 0.139)),
        (275, (-0.67, -0.64, 0.202)),
    )
    pole = curve(
        f,
        (126, (0.536, 1.16, 0.65)),
        (141, (0.056, 1.42, 1.457)),
        (149, (-0.073, 1.51, 1.479)),
        (154, (-0.187, 0.351, 1.284)),
        (159, (-0.157, 0.429, 1.103)),
        (166, (-0.32, 0.82, 0.747)),
        (172, (0.363, 0.419, 0.753)),
        (180, (-0.1, 0.391, 1.531)),
        (186, (0.132, 0.657, 1.53)),
        (196, (1.089, 1.725, 1.151)),
        (203, (0.586, 1.263, 1.03)),
        (206, (0.108, 0.391, 1.371)),
        (210, (-0.168, -0.48, 1.175)),
        (217, (0.783, -0.818, 0.505)),
        (228, (0.364, 0.56, 0.569)),
    )
    axes = basis(shaft, (-0.68, 0.04, -0.764))
    center = np.array(pos)
    if block:
        shield = A @ pair.brin.actor.shield
        aligned = shield[:3, :3] @ np.diag([-1, -1, 1])
        axes = blend(axes, aligned, block)
        center += (
            block * (pair.shield - axes @ MAUL_FACE - center)
            + block * axes[:, 1] * max(0, f - 157, 154 - f) * 0.041
        )
    if counter:
        parry = basis((-0.185, -0.958, -0.101), (0, 0, -1))
        axes = blend(axes, parry, counter)
        weight = counter**2
        center += weight * (pair.edge - axes @ MAUL_FACE - center) + counter * axes[:, 1] * min(
            0.289, abs(f - 180) * 0.097
        )
        center += (
            np.array((0.028 + 0.125 * ease(f, 180, 181.5), 0.113, 0.08))
            * counter
            * min(1.0, abs(f - 180) * 0.55)
        )
    return grip(
        pair.mallow,
        "R",
        local(B, center),
        B[:3, :3].T @ axes,
        local(B, pole),
        lock=block + counter,
        anchor=np.multiply(MAUL_FACE, (block + counter) ** 2),
    )


def stance(f, pair):
    a = pair.brin.actor
    m = pair.mallow
    block = ease(f, 147, 154) - ease(f, 157, 164)
    a.weapon = sword(f, a)
    # Turn the rim past the leather bracer as the elbow opens.
    tilt = curve(f, (129, 0), (136.5, -25), (144, 0), (203, 0), (208.6, -14), (214, 0))
    guard = a.shield[:3, :3] @ transform(rot=(0, 0, tilt))[:3, :3]
    a.shield = grip(a, "L", a.shield[:3, 3], guard, (0.68, 0.18, 0.44), lock=block)
    m.weapon = hammer(f, pair)
    # The free hand gathers into a fist before each blow and opens on the miss.
    bend, tilt, roll = curve(
        f,
        (126, (-4, 7, 26)),
        (144, (-17, -8, 61)),
        (155, (-22, 5, 21)),
        (162, (-7, 1, 7)),
        (176, (-11, 8, 51)),
        (184, (8, 5, 48)),
        (197, (-18, -5, 9)),
        (205, (-16, 7, 1)),
        (211, (14, -6, -18)),
        (225, (-7, 4, 36)),
        (232, (-9, -7, 31)),
        (245, (9, 3, 14)),
        (260, (-6, 2, 23)),
        (272, (-11, 1, 26)),
    )
    m.pose.turn("wrist.L", (bend, tilt, roll))
    # Spread the axial turn down the arm instead of leaving it all at the cuff.
    for actor, sign, reference in ((a, "R", 0), (a, "L", 0), (m, "R", -84), (m, "L", 0)):
        forearm = actor.pose.matrix("elbow." + sign)[:3, :3]
        palm = actor.pose.matrix("wrist." + sign)[:3, :3]
        local_frame = np.linalg.solve(forearm, palm)
        roll = np.degrees(
            np.arctan2(local_frame[1, 0] - local_frame[0, 1], local_frame[0, 0] + local_frame[1, 1])
        )
        roll += 360 * round((reference - roll) / 360)
        actor.pose.turn_many(
            {"foreTwist." + sign: (0, 0, 0.615 * roll), "upperTwist." + sign: (0, 0, 0.16 * roll)}
        )
    return pair


def partners(f):
    return glance(stance(f, Pair(hero(f), king(f))), f)
