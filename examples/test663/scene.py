"""Shot plan for Test 663. All sets, actors and props are original 3D meshes."""

from math import cos, pi, sin

from fableframe import Camera, Lighting, merge
from fableframe.animation import blink, ease, track

from .cast import king, knight
from .garden import courtyard

DURATION = 24
FPS = 24
SIZE = (720, 1280)
CUTS = (0, 2.67, 5.67, 9.5, 13.25, 16.25, 19.92, 21.25)
SEED = 663


def outdoor(heal=0):
    return Lighting(
        key=(-0.69, -0.85, 0.49),
        sun=(0.85, 0.59, 0.395),
        key_color=(1.61 - 0.85 * heal, 1.05 + heal, 0.73 + 0.40 * heal),
        sun_color=(4.8, 2.52 + heal, 0.84),
        sky=(0.12, 0.53, 0.9),
        haze=(0.64, 0.72, 0.95),
        fog=0.017,
        exposure=0.67 + 0.10 * heal,
        bloom=0.58,
        ambient=0.64,
    )


def opening(t):
    # Slight orbit as Brin notices his last hit point.
    u = ease(t, 2.35, 5.78)
    glance = ease(t, 3.54, 3.83)
    look = track(
        t,
        (3.0, 0.019),
        (3.35, 0.055),
        (3.65, 0.057),
        (3.89, -0.058),
        (4.38, -0.048),
        (4.59, 0.05),
        (5.15, 0.027),
        (5.32, -0.051),
    )
    brin = knight(
        t,
        turn=14 - 26 * glance + 2 * sin(5 * t),
        pitch=-9 + 20 * glance,
        tilt=-8 + 7 * u,
        blink=blink(t, 3.67, 5.21),
        mood=0.73 + 0.18 * sin(5 * t),
        gaze=(look, 0.02 - 0.071 * glance),
        speech=0.29 + 0.18 * sin(3 * t),
        drop=0.23 * u,
    )
    return brin.place(rot=(0, 0, 14)), Camera(
        (0.26 - 0.36 * u, -3.39 + 0.38 * u, 1.31 - 0.23 * u),
        (0, 0, 1.18 + 0.008 * u),
        65,
        3.00 - 0.379 * u,
        1.34,
        -3 + 3 * u,
    )


def battle(t):
    u = (t - 5.67) / 3.83
    boss = king(
        t,
        turn=-9 + 2 * cos(t * 3),
        pitch=5,
        tilt=-5 + 2 * cos(t * 2),
        gaze=(-0.029, -0.021),
        speech=0.14,
        blink=blink(t, 7.19),
    )
    brin = knight(t, turn=-13 + 8 * sin(t * 3), pitch=-14, tilt=6, drop=0.12)
    return merge(
        [boss.place((0.36, 1.96, 0), rot=(0, 0, -13)), brin.place((-0.63, -0.16, 0), rot=(0, 0, 131))]
    ), Camera(
        (-0.34 + 0.42 * u, -4.75 + 0.43 * u, 1.84 + 0.12 * u),
        (0.02, 0.39, 1.13),
        38,
        5.68 - 0.45 * u,
        2.15,
    )


def choice(t):
    reveal = ease(t, 10.64, 11.44)
    snap = ease(t, 11.39, 11.72)
    gaze = track(
        t,
        (9.57, (0.04, -0.048)),
        (9.92, (-0.043, -0.043)),
        (10.98, (-0.05, -0.05)),
        (11.26, (0.014, -0.041)),
        (11.62, (0.058, 0.01)),
        (11.81, (0.026, 0.03)),
    )
    drop = ease(t, 11.58, 12.41)
    brin = knight(
        t,
        turn=-15 + 24 * snap + 2 * sin(4 * t),
        pitch=12 - 20 * snap,
        tilt=3 - 9 * snap,
        mood=0.42 + 0.54 * reveal,
        blink=blink(t, 10.32, 12.55),
        gaze=gaze,
        speech=0.065 + 0.86 * snap,
        drop=drop,
    )
    return brin.place(rot=(0, 0, 9)), Camera(
        (-0.13 + 0.19 * reveal, -3.46 + 0.33 * snap, 1.31),
        (0, 0, 0.991 + 0.016 * snap),
        58,
        3.03 - 0.32 * snap,
        1.25,
        2 - 3 * snap,
    )


def reward(t):
    smile = ease(t, 14.55, 15.46)
    heal = ease(t, 13.43, 14.76) * (1 - ease(t, 14.76, 16.29))
    start = ease(t, 16.28, 16.93)
    wave = start * (1 - ease(t, 19.05, 19.91))
    mouth = track(
        t,
        (13.5, 0.04),
        (14.36, 0.74),
        (15.26, 0.34),
        (16.76, 0.14),
        (16.96, 0.97),
        (17.33, 0.79),
        (17.65, 0.61),
        (17.85, 0),
        (18.006, 0.98),
        (18.21, 0.38),
        (18.43, 0.68),
        (18.68, 0.22),
        (19.26, 0.26),
    )
    boss = king(
        t,
        turn=-16 + smile * 18 + sin(t * 3) * 2.5,
        tilt=-5 * heal + wave * (sin(9 * t) * 3.2 + 6),
        pitch=4 - 10 * heal + wave * cos(7 * t) * 4,
        gaze=(-0.03 * (1 - smile), -0.026 + 0.019 * smile),
        blink=blink(t, 14.49, 16.39, 18.75),
        mood=smile,
        speech=mouth,
        wave=wave,
    )
    if t < 16.25:
        u = ease(t, 13.18, 16.44)
        cam = Camera(
            (-0.55 + 0.71 * u, -6.76 + 0.63 * u, 1.16 + 0.42 * u),
            (0.03, 0, 1.74 + 0.03 * u),
            42 + 5 * u,
            5.79 - 0.6 * u,
            1.45,
            -4 + 4 * u,
        )
    else:
        u = (t - 16.25) / 3.67
        cam = Camera(
            (0.47 - 0.43 * u, -6.52 + 0.25 * u, 1.88),
            (0.255 + 0.09 * wave, 0, 1.89 + 0.10 * wave),
            42.5,
            5.55 - 0.24 * u,
            1.62,
            1.7 * sin(u * pi),
        )
    return boss, cam, heal


def reaction(t):
    u = ease(t, 19.93, 20.21)
    look = ease(t, 20.42, 20.63)
    brin = knight(
        t,
        turn=12 - 16 * look,
        tilt=-5 + 4 * look,
        pitch=-6 + 6 * look,
        blink=blink(t, 20.43, 20.78, 22.94),
        gaze=(0.037 - 0.044 * look, 0.026 - 0.025 * look),
        mood=0.98 - 0.21 * look,
        speech=0.92 - 0.91 * look,
        drop=1,
    )
    return brin, Camera(
        (-0.16 + 0.08 * u, -2.89 + 0.64 * u, 1.25), (0, 0, 1.23), 59, 2.50 - 0.64 * u, 1.09, -1.2
    )


def scene(t):
    """Return world-space geometry, camera and light for a frame, in any order."""
    heal = 0
    if t < 5.67:
        cast, cam = opening(t)
    elif t < 9.5:
        cast, cam = battle(t)
    elif t < 13.25:
        cast, cam = choice(t)
    elif t < 19.92:
        cast, cam, heal = reward(t)
    else:
        cast, cam = reaction(t)
    return merge([cast, courtyard(SEED)]), cam, outdoor(heal)


# The opening and closing graphics animate over held frames.
def scene_time(t):
    return min(21.54, max(2.42, t))


SOURCES = (
    "scene.py",
    "brin.py",
    "faces.py",
    "hair.py",
    "cast.py",
    "garden.py",
    "actors.py",
    "props.py",
    "wardrobe.py",
)
