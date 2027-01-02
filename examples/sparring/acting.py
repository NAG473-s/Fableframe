# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Eye lines, breath and arm timing for a friendly duel. Time in story frames."""

from dataclasses import replace
from math import sin

import numpy as np

from examples.sliding_boot.players import player
from examples.test663.actors import animate
from examples.test663.duel import A, B, attack, defend
from examples.test663.props import point
from fableframe import Expression, GazeTrack, Mouth, SpringTrack, aim_eyes, fingers
from fableframe.animation import blink, curve, ease
from fableframe.biped import SIDES

from .footwork import plant
from .grip import local

FIRST, LAST = 114, 270

# The eyes arrive first. The face, shoulders and crown catch up at different speeds.
WATCH = GazeTrack(
    (0, "partner"),
    (24 / 24, "hammer", 0.125),
    (38.7 / 24, "partner", 0.145),
    (65 / 24, "impact", 0.138),
    (69 / 24, "partner", 0.091),
    (86 / 24, "guard", 0.12),
    (100 / 24, "partner", 0.12),
    (127 / 24, "hammer", 0.095),
    (133 / 24, "partner", 0.12),
)
JUDGE = GazeTrack(
    (0, "partner"),
    (15 / 24, "shield", 0.09),
    (24 / 24, "partner", 0.129),
    (37 / 24, "shield", 0.108),
    (49 / 24, "partner", 0.12),
    (55 / 24, "blade", 0.101),
    (69 / 24, "partner", 0.093),
    (108.5 / 24, "hammer", 0.143),
    (116 / 24, "partner", 0.112),
)
# The force of landing passes from the torso to the crown, ears and beard.
IMPULSE = SpringTrack(
    (0, 0.0),
    (32 / 24, -0.64),
    (38 / 24, 0.135),
    (41 / 24, 1.1),
    (43 / 24, 0.05),
    (53 / 24, -0.33),
    (65 / 24, 0.23),
    (67 / 24, -1.18),
    (69 / 24, -0.25),
    (79 / 24, 0.24),
    (85 / 24, -0.48),
    (94 / 24, 0.62),
    (102 / 24, 0.07),
    (118 / 24, -0.04),
    (123 / 24, 0.15),
    (131 / 24, -0.21),
    (136 / 24, 0.04),
    (147 / 24, 0.0),
    frequency=3.18,
    damping=0.46,
)


def beat(f, a, b, c, d):
    return ease(f, a, b) - ease(f, c, d)


def hero(f):
    a = defend(f)
    # Draw breath before raising the guard. On the way down, keep the
    # chin tucked until the steel has passed the crown of the head.
    tilt = np.array(a.face, dtype=float)
    tilt += curve(
        f,
        (113, (2, 4, 8)),
        (124, (0, -3, 8)),
        (131, (4, 2, 5)),
        (136, (1, 0, 9)),
        (142, (-3, 1, 24)),
        (148, (-1, -3, 27)),
        (153, (-6, 0, 19)),
        (158, (-12, 1, 16)),
        (166, (-2, 1, 2)),
        (172, (-4, 1, 3)),
        (180, (-5, -2, 2)),
        (186, (-4, 1, 8)),
        (198, (6, 2, 12)),
        (203, (-3, 1, 4)),
        (210, (-8, -2, -6)),
        (215, (-2, 0, -12)),
        (220, (0, 0, 2)),
        (229, (-16, 1, 8)),
        (239, (-21, 2, 7)),
        (244, (-9, 0, 9)),
        (249, (-13, 2, 8)),
        (254, (-23, -5, 9)),
        (259, (-15, -4, 8)),
        (264, (-23, -2, 6)),
        (272, (-19, 0, 4)),
    )
    shift = np.array(a.shift, float)
    chest = np.array(a.chest, float)
    shift += curve(
        f,
        (114, (-0.02, 0.017, 0.005)),
        (128, (0, 0, 0)),
        (218, (0, 0, 0)),
        (231, (0, 0, -0.002)),
        (248, (0.011, -0.018, 0.023)),
        (259, (0.026, -0.032, 0.002)),
        (273, (0.032, -0.041, 0.026)),
    )
    chest += curve(
        f,
        (114, (-3, 3, -4)),
        (130, (0, 0, 0)),
        (219, (0, 0, 0)),
        (235, (-6, -1, 3)),
        (250, (-9, 1, 0)),
        (258, (-5, 2, -3)),
        (265, (-11, 2, -1)),
        (273, (-9, 0, -2)),
    )
    source = animate(replace(a, face=tilt, chest=chest, shift=shift), f / 24)
    flinch = beat(f, 146, 153, 158, 167)
    drive = beat(f, 163, 173, 179, 187)
    duck = beat(f, 198, 204, 211, 217)
    relief = beat(f, 223, 227, 233, 238)
    smile = curve(
        f,
        (113, 0.196),
        (126, 0.421),
        (142, -0.13),
        (155, -0.56),
        (170, -0.271),
        (181, -0.17),
        (192, 0.084),
        (197, -0.15),
        (207, -0.37),
        (220, 0.204),
        (227, 0.34),
        (239, 0.029),
        (246, 0.07),
        (252, 0.533),
        (258, 0.94),
        (270, 0.659),
    )
    raised = curve(
        f,
        (114, 0.046),
        (126, 0.292),
        (139, 0.465),
        (149, -0.289),
        (155, -0.619),
        (164, -0.19),
        (174, -0.354),
        (181, 0.069),
        (190, 0.068),
        (196, 0.758),
        (208, -0.31),
        (216, 0.023),
        (221, 0.562),
        (235, 0.075),
        (247, 0.167),
        (251, 0.304),
        (259, -0.019),
        (270, 0.195),
    )
    asym = curve(
        f,
        (114, -0.16),
        (124, -0.627),
        (137, -0.051),
        (159, 0.208),
        (169, 0.154),
        (186, -0.147),
        (202, -0.282),
        (217, 0.317),
        (235, 0.092),
        (244, -0.102),
        (249, 0.65),
        (255, 0.308),
        (262, 0.117),
        (269, -0.084),
    )
    opening = curve(
        f,
        (114, 0.089),
        (126, 0.069),
        (142, 0.23),
        (149, 0.0),
        (157, 0.045),
        (164, 0.349),
        (172, 0.026),
        (181, 0.398),
        (188, 0.257),
        (195, 0.04),
        (201, 0.21),
        (205, 0.052),
        (212, 0.37),
        (219, 0.541),
        (227, 0.276),
        (234, 0.045),
        (250, 0.055),
        (257, 0.562),
        (260, 0.284),
        (263, 0.45),
        (269, 0.173),
        (271, 0.105),
    )
    seal = max(
        beat(f, 144, 149, 154, 158),
        0.93 * beat(f, 166, 171, 174, 177),
        0.86 * beat(f, 202, 205, 207, 211),
        beat(f, 233, 240, 247, 252),
    )

    def lid(lag):
        normal = blink(f - lag, 130, 182, 242, 257.24, duration=4.51, closing=0.331, hold=0.37)
        brace = blink(f - lag, 154.6, 205.41, duration=6.56, closing=0.321, hold=1.12)
        return max(brace, normal)

    squint = min(
        1, 0.46 * flinch + 0.259 * drive + 0.602 * duck + 0.323 * relief + 0.201 * ease(f, 252, 258)
    )
    e = Expression(
        smile=smile,
        brows=raised,
        asymmetry=asym,
        blink_left=lid(0),
        blink_right=lid(0.224),
        smile_bias=curve(
            f,
            (114, -0.154),
            (130, 0.48),
            (148, 0.06),
            (160, -0.413),
            (172, 0.09),
            (206, 0.34),
            (221, -0.119),
            (247, 0.0),
            (252, -0.707),
            (260, -0.143),
            (270, 0.188),
        ),
        squint=squint,
        furrow=min(1, 0.71 * flinch + 0.52 * drive + 0.32 * duck),
        flare=max(0.31 * flinch, 0.62 * drive, 0.27 * duck, 0.325 * relief),
        mouth=Mouth(
            opening, roundness=0.27 * relief + 0.146 * drive, seal=seal, spread=0.28 * ease(f, 252, 257)
        ),
    )
    knight = player(source, False, expression=e)
    plant(f, knight.actor)
    return knight


def king(f):
    a = attack(f)
    t = (f - FIRST) / 24
    lag = IMPULSE.at(t)
    pitch = np.array(a.face, dtype=float)
    pitch += curve(
        f,
        (114, (-2, 1, -1)),
        (121, (0, 4, -3)),
        (129, (7, 2, -13)),
        (135, (2, 0, -12)),
        (144, (9, -3, -8)),
        (149, (10, -1, -5)),
        (154, (3, 0, -5)),
        (161, (-3, 0, -3)),
        (170, (3, 1, -3)),
        (177, (5, 2, 4)),
        (183, (7, -1, -9)),
        (192, (4, 1, -7)),
        (209, (0, -1, 2)),
        (214, (1, -2, -5)),
        (217, (4, 0, -2)),
        (222, (16, 3, 14)),
        (229, (15, 0, -8)),
        (233, (12, -2, -7)),
        (238, (3, 0, -6)),
        (243, (6, 3, -8)),
        (249, (0, 5, -11)),
        (254, (5, 2, -9)),
        (257, (2, 3, -9)),
        (261, (5, 1, -10)),
        (267, (3, 1, -8)),
        (271, (4, 1, -9)),
    )
    shift = np.array(a.shift, float)
    chest = np.array(a.chest, float)
    shift += curve(
        f,
        (114, (0.028, 0.011, -0.017)),
        (127, (0, 0, 0)),
        (218, (0, 0, 0)),
        (230, (0.01, -0.012, -0.024)),
        (238, (-0.02, -0.022, -0.012)),
        (249, (0.007, 0, 0.008)),
        (254, (0, -0.04, -0.041)),
        (258, (-0.012, -0.052, -0.024)),
        (262, (-0.012, -0.04, -0.036)),
        (272, (-0.014, -0.024, -0.008)),
    )
    chest += curve(
        f,
        (114, (3, -2, 7)),
        (130, (0, 0, 0)),
        (218, (0, 0, 0)),
        (231, (3.4, 1.3, 1.7)),
        (242, (3.1, -3.4, -5.7)),
        (250, (-2.2, -4, -1.3)),
        (254, (5, -3, -3)),
        (259, (1, -4, -4)),
        (272, (0, -2, -2)),
    )
    effort = max(beat(f, 140, 151, 154, 164), beat(f, 171, 179, 181, 190), beat(f, 194, 202, 206, 214))
    mood = curve(
        f,
        (114, 0.539),
        (123, 0.777),
        (133, 0.366),
        (148, 0.109),
        (158, 0.173),
        (170, 0.247),
        (179, 0.111),
        (190, 0.038),
        (196, 0.266),
        (204, 0.145),
        (210, 0.037),
        (219, 0.189),
        (229, 0.112),
        (237, 0.211),
        (242, 0.342),
        (246, 0.58),
        (252, 0.93),
        (257, 0.981),
        (267, 0.842),
    )
    pull = curve(
        f,
        (114, -0.12),
        (121, -0.61),
        (136, -0.12),
        (149, 0.142),
        (170, 0.560),
        (181, -0.21),
        (192, 0.156),
        (207, 0.113),
        (218, -0.647),
        (231, -0.8),
        (237, -0.247),
        (242, 0.551),
        (249, 0.223),
        (258, 0.042),
        (267, -0.291),
    )
    breath = curve(
        f,
        (114, 0.136),
        (125, 0.113),
        (139, 0.296),
        (148, 0.178),
        (154, 0.492),
        (159, 0.32),
        (165, 0.181),
        (173, 0.054),
        (181, 0.611),
        (189, 0.23),
        (200, 0.145),
        (207, 0.338),
        (213, 0.525),
        (221, 0.168),
        (230, 0.139),
        (241, 0.062),
        (247, 0.331),
        (252, 0.92),
        (256, 0.612),
        (260, 0.784),
        (264, 0.44),
        (271, 0.25),
    )
    close = max(beat(f, 141, 146, 148, 152), beat(f, 169, 174, 176, 179), beat(f, 227, 234, 240, 244))
    held = blink(
        f, 128.33, 155.87, 183.12, 211, 235.83, 253.166, duration=4.95, closing=0.319, hold=0.58
    )
    narrow = 0.235 * effort + 0.29 * beat(f, 244, 251, 260, 271)
    curl = curve(
        f,
        (113, 0.44),
        (129, 0.482),
        (150, 0.919),
        (160, 0.359),
        (174, 0.53),
        (181, 0.84),
        (185, 0.372),
        (201, 0.96),
        (211, 0.415),
        (221, 0.393),
        (237, 0.174),
        (248, 0.271),
        (260, 0.37),
        (272, 0.302),
    )
    king = animate(
        replace(
            a,
            face=pitch,
            chest=chest,
            shift=shift,
            mood=mood,
            pull=pull,
            speech=breath,
            blink=held,
            seal=close,
            squint=(narrow * 0.84, narrow),
            recoil=lag,
            wind=0.229 * sin(3.21 * t) - lag,
            curl=curl,
            spread=0.132 + 0.196 * (1 - curl),
        ),
        f / 24,
        True,
    )
    p = king.pose
    fingers(
        p,
        "L",
        curl,
        king.action.spread,
        t,
        curls={
            "thumb": 0.07 + 0.79 * curl,
            "index": 0.81 * curl,
            "ring": 0.139 + 0.843 * curl,
            "little": 0.181 + 0.778 * curl,
        },
    )
    turns = {"crown": (-3.2 + 5.32 * lag, 1.43 * sin(2.64 * t) - 0.25 * pitch[1], 1.51 * lag)}
    arch = curve(
        f,
        (114, 0.33),
        (127, 0.12),
        (148, -0.4),
        (154, -0.41),
        (164, 0.211),
        (180, 0.453),
        (187, -0.12),
        (197, -0.292),
        (208, -0.311),
        (215, 0.522),
        (227, 0.63),
        (234, 0.224),
        (241, 0.411),
        (248, 0.066),
        (253, -0.247),
        (261, 0.054),
        (270, 0.171),
    )
    for side, sign in SIDES:
        extra = side * pull
        turns["browInner." + sign] = (13.1 * arch + 5.312 * extra - 5.3 * effort, 0, 0)
        turns["brow." + sign] = (8.3 * arch + 6.78 * extra - 2.12 * effort, 0, 0)
        turns["browOuter." + sign] = (4.35 * arch + 4.4 * extra + 0.756 * effort, 0, 0)
        turns["lipCorner." + sign] = (22 * mood + 5.7 * extra, 0, 0)
        turns["earTip." + sign] = (0, side * (7.95 * lag + 6.03 * arch - 3.41 * mood), 0)
        turns["beardTip." + sign] = (
            3.8 * sin(3.4 * t) + 11.7 * lag,
            3.8 * side * lag,
            -0.116 * chest[2],
        )
    p.turn_many(turns)
    plant(f, king)
    return king


def eyes(actor):
    return (actor.pose.point("eye.R") + actor.pose.point("eye.L")) * 0.5


def look(pair, f):
    """One shared world for both actors and moving props."""
    h, k = pair.brin, pair.mallow
    brin = point(A, h.eyes)
    mallow = point(B, eyes(k))
    # Lead the crossing hammer. Look at the open gap under the swinging arm on the dodge.
    grip = point(B @ k.weapon, (0, 0, 0.38))
    guard = point(B, k.pose.point("pelvis"))
    impact = point(B @ k.weapon, (0, 0, 0.716))
    return (
        WATCH.at(
            (f - FIRST) / 24,
            brin,
            {"partner": mallow, "hammer": grip, "guard": guard, "impact": impact},
        ),
        JUDGE.at(
            (f - FIRST) / 24,
            mallow,
            {"partner": brin, "shield": pair.shield, "blade": pair.edge, "hammer": grip},
        ),
    )


def glance(pair, f):
    knight, boss = look(pair, f)
    pair.brin.expression.apply(pair.brin.pose, local(A, knight))
    aim_eyes(pair.mallow.pose, local(B, boss))
    return pair
