# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Sample the whole duel before committing to a render. Run as a module."""

from functools import lru_cache

import numpy as np

from examples.sliding_boot.boots import base
from examples.sliding_boot.players import clothes, shoulder
from examples.sliding_boot.silk import strip, tails
from examples.test663.duel import BLOCK, COUNTER, A, B
from examples.test663.hair import beard
from examples.test663.props import shield, sword
from examples.test663.wardrobe import boot, guards, hands
from fableframe import merge, surface_contact
from fableframe.biped import SIDES
from fableframe.geometry import surface, transform

from . import DURATION, FPS, sword_take
from .acting import FIRST, LAST, look
from .footwork import targets
from .king import expression, practice_hammer
from .performance import partners


@lru_cache
def weapons():
    return sword().place(scale=(0.919, 0.937, 0.826)), shield().place(scale=0.741), practice_hammer()


def equipment(pair):
    knight = pair.brin.actor
    blade, disc, hammer = weapons()
    return (
        blade.moved(knight.weapon).moved(A),
        disc.moved(knight.shield).moved(A),
        hammer.moved(pair.mallow.weapon).moved(B),
    )


def require(f, condition, message):
    if not condition:
        raise ValueError(f"Story frame {f:g} - {message}")


def check_pose(f, pair):
    """Check grips, eye lines, planted soles and wrist angles in world space."""
    h, k = pair.brin.actor, pair.mallow
    for actor, sign, prop in ((h, "L", h.shield), (h, "R", h.weapon), (k, "R", k.weapon)):
        p = actor.pose
        wrist = p.matrix("wrist." + sign)
        grasp = p.point("wrist." + sign, np.array([0, -0.24, -0.772]) * actor.body.palm)
        require(f, np.linalg.norm(grasp - prop[:3, 3]) < 1e-6, "loose grip")
        along = 1 if sign == "L" else -1
        require(f, np.linalg.norm(along * wrist[:3, 0] - prop[:3, 2]) < 2e-5, "knuckles off shaft")
        require(
            f, wrist[:3, 2] @ p.matrix("elbow." + sign)[:3, 2] > np.cos(np.deg2rad(25)), "bent wrist"
        )

    for actor, stage, goal in zip((h, k), (A, B), look(pair, f), strict=True):
        p = actor.pose
        shape = boot(True)[0] if actor.king else base(False)
        soles = targets(f, actor)
        require(f, any(foot.contact for foot in soles.values()), "both feet airborne")
        for _, sign in SIDES:
            eye = stage @ p.matrix("eye." + sign)
            ray = goal - eye[:3, 3]
            require(f, np.linalg.norm(ray / np.linalg.norm(ray) + eye[:3, 1]) < 2e-5, "lost gaze")
            ankle = p.matrix("ankle." + sign)
            height = (shape.vertices[:, :3] @ ankle[2, :3]).min() + ankle[2, 3]
            distance = np.linalg.norm(ankle[:3, 3] - soles[sign].ankle)
            require(f, distance < 2e-6 and height >= -2e-6, "missed foot mark")
            if soles[sign].contact:
                require(f, abs(height) < 2e-6, "floating boot")
    if BLOCK <= f <= BLOCK + 3:
        require(f, np.linalg.norm(pair.hammer - pair.shield) < 3e-6, "lost shield contact")
    if f == COUNTER:
        require(f, np.linalg.norm(pair.hammer - pair.edge) < 3e-6, "missed the parry")


def check_surfaces(f, pair, *, full=True):
    """Check props at full resolution, including the pommel and shield rim."""
    blade, disc, hammer = equipment(pair)
    h, k = pair.brin.actor, pair.mallow
    p = h.pose
    arm = p.matrix("foreTwist.L") @ transform((0, 0, 0.59 * h.body.forearm))
    cuff = guards(False, True).moved(arm).moved(A)
    pairs = [
        ("sword and hammer", blade, hammer),
        ("shield and hammer", disc, hammer),
        ("blade and shield", blade, disc),
        ("shield and bracer", disc, cuff),
        ("shield and left shoulder", disc, shoulder(p, 1, "L").moved(A)),
        ("sword and right shoulder", blade, shoulder(p, -1, "R").moved(A)),
    ]
    if full:
        whiskers = merge([chunk.deform(k.pose) for chunk in beard()])
        pairs.extend(
            [
                ("hammer and beard", hammer, whiskers.moved(B)),
                ("hammer and face", hammer, expression(k).moved(B)),
            ]
        )
    for name, left, right in pairs:
        point = surface_contact(left, right)
        if point is not None:
            raise ValueError(f"Story frame {f:g} - {name} at {point}")


def check_scarf(f, pair):
    """Check finished pleats against armour and props after the cloth solve."""
    k = pair.brin
    p = k.pose
    tracks = tails(sword_take, False, DURATION, duel=True)
    age = (f - FIRST) / FPS
    sheet = [strip(k, age, track, j) for j, track in enumerate(tracks)]
    # The first two links are sewn together inside the knot.
    free = [surface(s[2:], "994444") for s in sheet]
    require(f, surface_contact(*free) is None, "tangled scarf")
    cloth = merge(free)
    belt, plate, collar, layers = clothes(False)
    pieces = [
        ("belt", belt.moved(p.deform_matrix("pelvis"))),
        ("breastplate", plate.moved(p.deform_matrix("chest"))),
        ("coat", layers[0].deform(p)),
        ("sleeves", merge([layer.deform(p) for layer in layers[2:]])),
    ]
    for side, sign in SIDES:
        cuff = p.matrix("foreTwist." + sign) @ transform((0, 0, 0.59 * k.actor.body.forearm))
        pieces.extend(
            [
                (sign + " shoulder", shoulder(p, side, sign)),
                (sign + " bracer", guards(False, True).moved(cuff)),
                (sign + " glove", hands(k.actor, side, sign)),
            ]
        )
    for name, part in pieces:
        require(f, surface_contact(cloth, part) is None, f"scarf caught on {name}")
    # Allow the roots to sit inside the folds of the collar.
    outside = merge([surface(s[4:], "994444") for s in sheet])
    collar = collar.moved(p.deform_matrix("T2"))
    require(f, surface_contact(outside, collar) is None, "scarf caught on collar")
    loose = cloth.moved(A)
    for name, prop in zip(("sword", "shield", "hammer"), equipment(pair), strict=True):
        require(f, surface_contact(loose, prop) is None, f"scarf caught on {name}")


def check(substeps=4):
    if type(substeps) is not int or substeps < 1:
        raise ValueError("Specify at least one sample per frame")
    for i in range((LAST - FIRST) * substeps + 1):
        f = FIRST + i / substeps
        pair = partners(f)
        check_pose(f, pair)
        check_surfaces(f, pair)
        check_scarf(f, pair)
    print(f"Checked {(LAST - FIRST) * substeps + 1} poses at {FPS * substeps} Hz")


if __name__ == "__main__":
    check()
