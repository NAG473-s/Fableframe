# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Brin and Tavi refitted for close acting. Keep the original tournament intact."""

from dataclasses import dataclass
from functools import lru_cache
from math import sin

import numpy as np

from examples.firefly import portrait as face
from examples.test663 import wardrobe as kit
from examples.test663.actors import BRIN, KNIGHT, Actor, grip_axes
from examples.test663.cast import plume
from examples.test663.hair import crop
from examples.test663.props import brooch, shield, sword
from fableframe import Anatomy, Expression, Joint, Mesh, Mouth, merge
from fableframe.biped import SIDES
from fableframe.geometry import Material as M
from fableframe.geometry import ball, rgb, surface, transform, tube, xyz
from fableframe.groom import lock

from .boots import boot
from .cast import crimson, enamel


@dataclass(frozen=True)
class Knight:
    """The performance, rest proportions and facial muscles of one player."""

    actor: Actor
    expression: Expression
    second: bool
    pupil: float = 0.085

    @property
    def pose(self):
        return self.actor.pose

    @property
    def eyes(self):
        return (self.pose.point("eye.R") + self.pose.point("eye.L")) * 0.5


def fitting(second):
    """Integer indices and team flags must share a single bind skeleton."""
    return _fitting(bool(second))


@lru_cache(maxsize=2)
def _fitting(second):
    """Reuse the original armour. Spread the extra height over both legs and the spine."""
    r = 0.144 if second else 0.137
    hip = 0.895 if second else 0.844
    shoulder = hip + (0.428 if second else 0.397)
    neck = shoulder + 0.082
    chest = shoulder - BRIN.shoulder
    body = Anatomy(
        hip=hip,
        knee=BRIN.knee + (hip - BRIN.hip) * 0.52,
        ankle=BRIN.ankle,
        hip_width=BRIN.hip_width,
        foot=BRIN.foot,
        shoulder=shoulder,
        shoulder_width=0.46 if second else 0.431,
        upper_arm=0.324 if second else 0.302,
        forearm=0.281 if second else 0.267,
        palm=0.106 if second else 0.101,
        neck=neck,
        head=neck + 1.17 * r,
        head_radius=r,
        eye_spacing=2 * face.EYES * r,
    )
    # Reposition the roots of the secondary rigs before refitting their skins.
    extra = []
    head = (0, -0.22 * r, body.head)
    for joint in KNIGHT.joints:
        if joint.name.startswith("scarf"):
            pos = np.add(joint.position, (0, 0, chest))
        elif joint.name.startswith(("fringe", "temple", "crest", "nape")):
            pos = head + (np.array(joint.position) - KNIGHT.bind[KNIGHT.index["head"]]) * (
                r * 0.929 / BRIN.head_radius
            )
        else:
            continue
        extra.append(Joint(joint.name, joint.parent, tuple(pos)))
    return body, body.skeleton(extra)


def fit_pose(source, second):
    """Keep the original boot contacts and transfer the hand rotation about each hilt."""
    body, skeleton = fitting(second)
    p = source.pose.retarget(skeleton)
    guides = {}
    for side, sign in SIDES:
        ankle = "ankle." + sign
        axes = p.matrix(ankle)[:3, :3]
        target = source.pose.point(ankle)
        p.reach(
            "hip." + sign, "knee." + sign, ankle, target, (target[0] + side * 0.35, -1.02, body.knee)
        )
        p.orient(ankle, axes)
        joint = "wrist." + sign
        wrist = p.matrix(joint)
        offset = wrist[:3, :3] @ np.array([0, -0.24, -0.772]) * body.palm
        hilt = transform(wrist[:3, 3] + offset)
        hilt[:3, :3] = wrist[:3, :3] @ grip_axes(side).T
        guides[sign] = hilt
    return Actor(p, body, source.action, guides["R"], guides["L"])


def player(source, second, *, expression=None, target=None, pupil=0.085):
    """Fit an existing action. An optional partner target is in actor space."""
    if source.king:
        raise ValueError("A knight needs a human performance")
    actor = fit_pose(source, second)
    a = source.action
    if expression is None:

        def lid(k):
            return np.clip(a.blink + 0.411 * a.squint[k] * (1 - a.blink), 0, 1)

        expression = Expression(
            smile=np.clip((a.mood - 0.5) * 1.77, -0.85, 1),
            brows=0.197 - np.clip(sum(a.squint) * 0.551, 0, 0.93),
            asymmetry=np.clip(a.pull * 0.67, -1, 1),
            blink_left=lid(1),
            blink_right=lid(0),
            mouth=Mouth(
                np.clip(a.speech, 0, 1), seal=np.clip(a.seal, 0, 1), tongue=np.clip(a.tongue, 0, 1)
            ),
        )
    if target is not None:
        expression.apply(actor.pose, target)
    return Knight(actor, expression, second, pupil)


def likeness(points, second):
    """Sculpt brow, orbit, nose, jaw and chin on the entire moving portrait."""
    x, y, z = points.T
    ax = abs(x)
    # Reach full influence behind the outer eyelid margin. Both sides of a
    # closing lid then receive the same deformation at the temporal corner.
    front = face.smooth((-y - 0.22) / 0.404)
    jaw = face.bump(x, z, 0, -0.657, 0.826, 0.275)
    orbital = face.bump(ax, z, face.EYES, -0.033, 0.209, 0.157) * front * face.smooth(ax / 0.116)
    bridge = face.bump(x, z, 0, -0.11, 0.159, 0.254) * front
    lips = face.bump(x, z, 0, -0.557, 0.338, 0.205) * front
    if second:
        x1 = x * (1.072 + 0.235 * jaw + 0.209 * bridge)
        y1 = y - 0.078 * jaw * front - 0.046 * bridge
        z1 = z - 0.022 * lips + 0.025 * bridge
        x1 -= (x - np.sign(x) * 0.309) * 0.192 * orbital
        z1 -= (z + 0.05) * 0.159 * orbital
        y1 += 0.039 * orbital
        # Broader lips and alae, with a flatter nasion and a full cheek.
        tip = face.bump(x, z, 0, -0.307, 0.179, 0.091) * front
        cheek = face.bump(ax, z, 0.469, -0.34, 0.14, 0.168) * front
        x1 *= 1 + 0.195 * lips + 0.216 * tip
        y1 += 0.029 * bridge - 0.018 * tip - 0.049 * cheek - 0.038 * lips
        z1 += (z + 0.561) * 0.163 * lips
    else:
        # A longer nasal bridge and a squarer, more projecting chin.
        cheek = face.bump(ax, z, 0.566, -0.371, 0.21, 0.206)
        chin = face.bump(x, z, 0, -0.832, 0.275, 0.137) * front
        tip = face.bump(x, z, 0, -0.288, 0.128, 0.112) * front
        x1 = x * (0.987 + 0.109 * jaw + 0.079 * lips - 0.058 * cheek + 0.062 * tip)
        x1 += x * (0.071 * chin + 0.05 * face.bump(ax, z, 0.385, -0.83, 0.2, 0.153))
        y1 = y - 0.054 * jaw * front - 0.079 * bridge - 0.006 * lips
        y1 += 0.03 * cheek * front - 0.027 * chin - 0.019 * tip
        z1 = z * 1.037 - 0.049 * jaw - 0.014 * lips - 0.019 * tip
        z1 -= (0.027 * face.smooth((ax - 0.16) / 0.237)) * jaw
        # The outer lids tilt less than Mira's. The two sides have slightly
        # different resting heights even with identical blink controls.
        x1 -= (x - np.sign(x) * 0.327) * 0.156 * orbital
        z1 -= ((z + 0.042) * 0.208 + 0.076 * (ax - 0.341) + 0.016 * x) * orbital
        y1 += 0.018 * orbital
    # Lower the arch of both brows. Leave a slight natural height difference.
    brow = face.bump(ax, z, 0.359, 0.191, 0.256, 0.135) * front
    y1 -= 0.041 * brow
    z1 -= (0.057 + 0.028 * x if second else 0.023 + 0.017 * x) * brow
    return xyz(x1, y1, z1)


@lru_cache(maxsize=1)
def ornaments():
    """The ear and stud only move with Brin's head. Fit them once in bind space."""
    return face.details().deformed(lambda q: likeness(q, False), chunk_size=16384)


def portrait(knight, *, batched=True):
    """Use the same anatomical charts as Mira with a different resting structure."""
    p, e, second = knight.pose, knight.expression, knight.second
    body = knight.actor.body
    skull = face.shapes(571 if second else 42).deform(
        smile=max(0, e.smile), open=e.mouth.opening * (1 - e.mouth.seal)
    )
    face.facial_motion(skull, e, 2 if second else 1)
    face.throat(skull, p, body.head_radius)
    parts = [skull, face.mouth(skull, e)]
    if not second:
        parts.append(ornaments() if batched else face.details())
    for side, sign in SIDES:
        eye = p.matrix("head")[:3, :3].T @ -p.matrix("eye." + sign)[:3, 1]
        lid = e.blink_left if side > 0 else e.blink_right
        brow = e.brows + side * e.asymmetry * 0.5
        parts.append(
            face.eye(
                skull,
                side,
                eye[[0, 2]],
                lid,
                brow,
                e.smile,
                knight.pupil,
                furrow=e.furrow,
                squint=e.squint,
                bias=0.63 if second else -0.83,
            )
        )
    # Preserve vertex order so anchors and shading match a single full pass.
    skip = 0 if second else sum(len(part.vertices) for part in parts[:2])
    parts = merge(parts)
    mask = None
    if not second and batched:
        mask = np.ones(len(parts.vertices), dtype=bool)
        mask[skip : skip + len(ornaments().vertices)] = False
    optical = parts.vertices[:, 11] == M.CORNEA
    shaped = parts.deformed(
        lambda q: likeness(q, second), mask=mask, chunk_size=16384 if batched else None
    )
    v = shaped.vertices
    v[optical, 3:6] = parts.vertices[optical, 3:6]
    v[optical, 6:9] = rgb("9d581c" if second else "277883")
    skin = (v[:, 11] == M.SKIN) | (v[:, 11] == M.COMPLEXION)
    v[skin, 6:9] *= [0.463, 0.406, 0.437] if second else [1.217, 1.256, 1.263]
    v[v[:, 11] == M.HAIR, 6:9] *= [0.36, 0.46, 0.60] if second else [1.064, 0.868, 0.719]
    return shaped.moved(knight.actor.head)


@lru_cache
def cut():
    """Fit the chestnut crop and its secondary controls to Brin's smaller skull."""
    body, skeleton = fitting(False)
    skull, hair = crop()
    scale = 0.929
    return skull.place(scale=scale), tuple(
        part.refit(skeleton, scale=scale * body.head_radius / BRIN.head_radius) for part in hair
    )


@lru_cache
def curls():
    """Short coiled temple locks with a few tips under the helmet rim."""
    shell = crimson()
    v = shell.vertices
    keep = v[:, 11] != M.HAIR
    index = np.cumsum(keep) - 1
    shell = Mesh(v[keep], index[shell.faces[keep[shell.faces].all(axis=1)]].astype(np.int32))
    parts = [shell]
    rng = np.random.default_rng(59)
    for side in (-1, 1):
        for j in range(10):
            # Sweep one turn of a tapering spiral down the sideburn.
            u = np.linspace(0, 1, 16)
            turn = (1.97 + rng.uniform(-0.15, 0.2)) * np.pi * u + 0.81 * j
            x = 0.332 + 0.047 * j + 0.162 * u + 0.049 * np.sin(turn)
            y = -0.886 + 0.044 * j + 0.043 * u + 0.053 * np.cos(turn)
            z = 0.524 - (0.193 + 0.033 * j + rng.uniform(0, 0.1)) * u
            z += 0.051 * np.cos(turn * 1.12) - (0.059 if side < 0 and j < 3 else 0)
            parts.append(
                lock(
                    xyz(side * x, y, z),
                    rng.uniform(0.067, 0.093),
                    rng.choice(["351820", "211622", "3f201b", "421e23"]),
                    seed=len(parts),
                    normal=(0.28 * side, -1, 0),
                    twist=0.82 * side,
                    strands=10,
                    clumps=4,
                    steps=23,
                )
            )
        for j in range(4):
            path = [
                (0.64, 0.42, 0.421),
                (0.73, 0.39, 0.148),
                (0.742, 0.478, -0.048),
                (0.738, 0.401, -0.209),
                (0.656, 0.427, -0.331),
            ]
            path = np.array(path) * (side, 1, 1) + (0, 0.064 * j, -0.036 * j)
            parts.append(
                lock(
                    path,
                    0.132,
                    "301821",
                    normal=(side, 0.41, 0),
                    seed=407 + len(parts),
                    strands=8,
                    clumps=3,
                )
            )
    # Dark roots continue behind the ear guards. Overlapping coils follow
    # the occiput and taper into an asymmetric hairline at the nape.
    a = np.linspace(-1.32, 1.32, 109)
    t = np.linspace(0, 1, 29)[:, None]
    z = 0.651 - (0.651 + 0.627 - 0.291 * a**2) * (1 - t)
    rx, ry, cy = face.skull(z)
    x = 1.016 * rx * np.sin(a)
    y = cy + 1.018 * ry * np.cos(a)
    points = xyz(x, y, z)
    parts.append(surface(likeness(points.reshape(-1, 3), True).reshape(points.shape), "25171f", M.HAIR))
    for j, a0 in enumerate(np.linspace(-1.27, 1.27, 18)):
        t = np.linspace(0, 1, 17)
        angle = rng.uniform(-0.2, 0.2) + (2.1 + rng.uniform(-0.3, 0.3)) * np.pi * t
        z = 0.483 - (1.14 - 0.232 * a0**2 + rng.uniform(-0.06, 0.06)) * t + 0.026 * np.cos(2 * angle)
        rx, ry, cy = face.skull(z)
        a = a0 + 0.094 * np.sin(angle) + 0.048 * np.sin(2 * angle)
        r = 0.043 + 0.028 * np.cos(angle)
        guide = xyz((rx + r) * np.sin(a), cy + (ry + r) * np.cos(a), z)
        normal = (np.sin(a0), np.cos(a0), 0)
        parts.append(
            lock(
                likeness(guide, True),
                rng.uniform(0.107, 0.123),
                rng.choice(["2f1e20", "26151b", "351f21"]),
                seed=704 + j,
                normal=normal,
                twist=0.78,
                strands=6,
                clumps=2,
                steps=22,
            )
        )
    return merge(parts)


def hair(knight, t):
    actor = knight.actor
    if knight.second:
        a = actor.action
        return merge(
            [
                curls().moved(actor.head),
                plume().moved(
                    actor.head
                    @ transform(
                        (0, 0, 1.269),
                        (4 * sin(7 * t) + 11 * a.recoil, 3 * sin(t * 4), -29 + 12 * a.wind),
                        0.86,
                    )
                ),
            ]
        )
    scalp, locks = cut()
    return merge([scalp.moved(actor.head), *(part.deform(actor.pose) for part in locks)])


@lru_cache
def kerchief(second):
    """Continuous folds from the inside of the collar down to the clasp."""
    # The lower point of the bib follows the cuirass. A rolled upper
    # edge leaves clearance for the jaw as it turns to face a partner.
    a = np.linspace(-np.pi, np.pi, 191)
    v = np.linspace(0, 1, 77)[:, None]
    s, c = np.sin(a), np.cos(a)
    bias = v + 0.083 * np.sin(2 * a + v * 1.95) + 0.039 * np.sin(3 * a - 0.242)
    bib = np.maximum(0, np.cos(a + 0.391)) ** 2.48
    fold = np.exp(-(((bias - 0.37) / 0.069) ** 2)) + 0.678 * np.exp(-(((bias - 0.681) / 0.027) ** 2))
    fullness = np.sin(v * np.pi)
    knot = np.exp(5.1 * (np.cos(a + 2.357) - 1))
    flare = 1 + 0.036 * np.sin(6 * a - v * 4.83) + 0.013 * np.sin(11 * a + 8.37 * v)
    r = 0.203 - 0.039 * v - 0.0028 * np.cos(a * 2)
    r -= 0.049 * face.smooth((v - 0.811) / 0.172)
    r += 0.0057 * np.sin(3 * a + 0.491 + v * 4.553) + (0.014 - 0.016 * fold) * fullness
    r += 0.0031 * np.sin(42 * v + 3.68 * a) * knot
    x = s * (r * flare + 0.009 * fullness)
    y = -c * (r + 0.003 * flare + 0.009 * fullness * bib + 0.013 * bib * (1 - v))
    low = 0.014 - 0.114 * bib - 0.014 * s
    high = 0.103 - 0.031 * c + 0.016 * np.sin(3 * a - 1.42)
    z = low + (high - low) * v + 0.028 * np.sin(2 * a + 0.713 + v * 1.415) * fullness
    z -= 0.038 * face.smooth((v - 0.87) / 0.13)
    # The collar lining goes back into the neck opening.
    z += BRIN.shoulder + 0.007 * np.sin(3 * a - v * 5.87)
    pts = xyz(x, y, z)
    dye = face.mix(
        rgb("741726" if second else "7c101f"),
        rgb("ed3522" if second else "f13c31"),
        face.smooth(v + 0.113 * fullness),
    )
    dye = dye * (1 - 0.41 * fold + 0.093 * np.cos(5 * a - v * 11))[:, :, None]
    # Turn the upper edge into a lining and close the roll on the
    # inside. Let it continue underneath the neck and into the tunic.
    u = np.linspace(0, 1, 16)[:, None]
    inside = xyz(0.031 * s, -0.029 * c, BRIN.shoulder - 0.007)
    lining = face.mix(pts[-1], inside, u)
    lining[..., 2] -= 0.011 * np.sin(np.pi * u)
    shade = face.mix(dye[-1], rgb("4c1121"), face.smooth(u / 0.524))
    pts = np.concatenate((pts, lining[1:]))
    dye = np.concatenate((dye, shade[1:]))
    parts = [surface(pts, dye, M.FABRIC, closed=True)]
    for j, w, col in (
        (0, 0.0036, "9b1831"),
        (5, 0.0018, "e28d35"),
        (8, 0.00089, "f6b441"),
        (57, 0.0021, "feae3e"),
        (60, 0.00083, "ffc45c"),
    ):
        parts.append(tube(pts[j], w, col, M.FABRIC, n=7))
    parts.extend(
        (
            ball((-0.119, 0.102, 1.113), (0.092, 0.066, 0.094), "af1c27", M.FABRIC, n=32),
            brooch((-0.079, -0.207, 1.045), 0.039).place(rot=(0, 0, -6)),
        )
    )
    return merge(parts)


@lru_cache
def clothes(second):
    body, skeleton = fitting(second)
    dz = body.shoulder - BRIN.shoulder
    belt = kit.belt(False).place((0, 0, body.hip - BRIN.hip))
    scarf = kerchief(second).place((0, 0, dz))
    length = (body.shoulder - body.hip) / (BRIN.shoulder - BRIN.hip)
    armor = kit.breastplate(False).place(
        (0, 0, body.hip - BRIN.hip * length),
        scale=(1, 1, length),
    )
    skins = [kit.tunic(False, with_neck=False), kit.mantle(False)]
    for _, sign in SIDES:
        skins += [kit.sleeves(False, sign, True), kit.sleeves(False, sign, False)]
    return belt, armor, scarf, tuple(layer.refit(skeleton) for layer in skins)


@lru_cache(maxsize=2)
def spaulder(side):
    """Fit the same engraved dome over the arm without piercing the collar."""

    def shape(points):
        x, y, z = points.T
        # A rounded return on the inside leaves room for the raised neck
        # roll. Keep the outside edge back from the shield on the parry.
        u = side * x
        lip = 0.036 * np.logaddexp(0, (-u - 0.012) / 0.036)
        lift = 1 - face.smooth((u + 0.01) / 0.126)
        return xyz(x + side * (lip + 0.024 * lift), y, z - 0.014)

    return kit.shoulder(False, side).deformed(shape)


def shoulder(pose, side, sign):
    joint = pose.matrix("shoulder." + sign)
    joint[:3, :3] = pose.matrix("clavicle." + sign)[:3, :3]
    return spaulder(side).moved(joint)


def suit(knight, *, blade=None, guard=None, tails=None):
    if blade is None:
        blade = sword().place(scale=(0.919, 0.937, 0.826))
    if guard is None:
        guard = shield().place(scale=0.741)
    actor = knight.actor
    p, second = knight.pose, knight.second
    belt, armor, scarf, layers = clothes(second)
    parts = [
        belt.moved(p.deform_matrix("pelvis")),
        armor.moved(p.deform_matrix("chest")),
        scarf.moved(p.deform_matrix("T2")),
        layers[0].deform(p),
        layers[1].deform(p) if tails is None else tails,
        *(layer.deform(p) for layer in layers[2:]),
        guard.moved(actor.shield),
    ]
    boots = []
    for side, sign in SIDES:
        parts += [
            shoulder(p, side, sign),
            kit.guards(False, True).moved(
                p.matrix("foreTwist." + sign) @ transform((0, 0, 0.59 * actor.body.forearm))
            ),
            kit.hands(actor, side, sign),
            kit.guards(False, False).moved(p.matrix("knee." + sign)),
        ]
        boots.append(boot(actor, sign, second))
    return merge(
        [
            enamel(merge(parts), second),
            *boots,
            blade.moved(actor.weapon),
        ]
    )


def model(knight, t, *, blade=None, guard=None, tails=None):
    return merge(
        [suit(knight, blade=blade, guard=guard, tails=tails), hair(knight, t), portrait(knight)]
    )
