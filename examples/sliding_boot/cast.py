# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Brin in cobalt, Tavi in red. Both use a copy of the human armature."""

from functools import lru_cache
from math import sin

import numpy as np

from examples.test663 import wardrobe as kit
from examples.test663.brin import expression
from examples.test663.cast import facial_skin, helmet, plume
from examples.test663.hair import crop
from examples.test663.props import shield, sword
from fableframe.biped import SIDES
from fableframe.geometry import Material as M
from fableframe.geometry import merge, rgb, transform

from .boots import boot


def enamel(mesh, second):
    """Match the heraldry across the guard, breastplate and helmet."""
    if second:
        v = mesh.vertices
        r, g, b = v[:, 6:9].T
        cold = (b > r * 1.1) & (b > g * 0.95) & (v[:, 11] != M.SKIN) & (g < 0.348)
        luma = v[cold, 6:9] @ np.array([0.213, 0.715, 0.072], np.float32)
        color = np.minimum(luma[:, None] * [2.26, 0.13, 0.26], 1.0)
        color += np.maximum(luma[:, None] - 0.41, 0) * [0.0, 1.3, 1.13]
        v[cold, 6:9] = color
        v[v[:, 11] == M.SKIN, 6:9] *= [0.545, 0.447, 0.441]
    return mesh


def legs(actor, second):
    parts = []
    p = actor.pose
    for _, sign in SIDES:
        parts.append(
            enamel(
                merge(
                    [
                        kit.sleeves(False, sign, False).deform(p),
                        kit.guards(False, False).moved(p.matrix("knee." + sign)),
                    ]
                ),
                second,
            )
        )
        parts.append(boot(actor, sign, second))
    return merge(parts)


def armor(actor, second):
    p = actor.pose
    parts = [
        kit.tunic(False).deform(p),
        kit.mantle(False).deform(p),
        kit.belt(False).moved(p.deform_matrix("pelvis")),
        kit.breastplate(False).moved(p.deform_matrix("chest")),
        kit.scarf().moved(p.deform_matrix("T2")),
        shield().place(scale=0.741).moved(actor.shield),
    ]
    for side, sign in SIDES:
        joint = p.matrix("shoulder." + sign)
        joint[:3, :3] = p.matrix("clavicle." + sign)[:3, :3]
        parts += [
            kit.sleeves(False, sign, True).deform(p),
            kit.shoulder(False, side).moved(joint),
            kit.guards(False, True).moved(
                p.matrix("foreTwist." + sign) @ transform((0, 0, 0.59 * actor.body.forearm))
            ),
            kit.hands(actor, side, sign),
        ]
    return merge(
        [enamel(merge(parts), second), sword().place(scale=(0.919, 0.937, 0.826)).moved(actor.weapon)]
    )


@lru_cache
def crimson():
    shell = helmet().place()
    v = shell.vertices
    v[v[:, 11] == M.HAIR, 6:9] *= [0.24, 0.32, 0.49]
    return enamel(shell, True)


def player(actor, second, t):
    parts = [legs(actor, second), armor(actor, second)]
    face = expression(actor)
    if second:
        # Wider, rounder cheeks, a squarer jaw and warm umber complexion.
        v = face.vertices
        x, _, z = v[:, :3].T
        x *= 1 + 0.074 * np.exp(-(((z + 0.421) / 0.315) ** 2))
        z += 0.032 * np.exp(-(((z + 0.91) / 0.31) ** 2))
        v[v[:, 11] == M.SKIN, 6:9] *= [0.607, 0.47, 0.461]
        v[v[:, 11] == M.HAIR, 6:9] *= [0.26, 0.31, 0.43]
        v[v[:, 11] == M.EYE, 6:9] = rgb("a15d21")
        parts += [
            crimson().moved(actor.head),
            plume().moved(
                actor.head
                @ transform(
                    (0, 0, 1.269),
                    (
                        4 * sin(7 * t) + 11 * actor.action.recoil,
                        3 * sin(t * 4),
                        -29 + 12 * actor.action.wind,
                    ),
                    0.86,
                )
            ),
        ]
    else:
        skull, hair = crop()
        parts.append(skull.moved(actor.head))
        parts.extend(chunk.deform(actor.pose) for chunk in hair)
    parts.append(facial_skin(actor, face))
    return merge(parts)
