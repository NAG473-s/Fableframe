# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Mira's face, sculpted in head space. A model unit is one head radius."""

from functools import lru_cache

import numpy as np

from fableframe import BlendShapes, Mesh, merge
from fableframe.geometry import Material as M
from fableframe.geometry import ball, gem, hoop, rgb, surface, tube, xyz
from fableframe.groom import fibers, lock

SKIN = "ca7953"
RADIUS = 0.14
EYES = 0.341
BROW = "441f24"


def bump(x, z, cx, cz, w, h):
    return np.exp(-(((x - cx) / w) ** 2 + ((z - cz) / h) ** 2))


def smooth(x):
    u = np.clip(x, 0, 1)
    return u * u * (3 - 2 * u)


def mix(a, b, weight):
    return a + (b - a) * np.asarray(weight)[..., None]


def skull(z):
    """Loft the skull, with a round forehead and a narrowing jaw."""
    r = np.sqrt(np.maximum(1e-10, 1 - ((z - 0.061) / 1.045) ** 2))
    cheek = np.exp(-(((z + 0.28) / 0.28) ** 2))
    jaw = smooth((-0.15 - z) / 0.84)
    return r * (0.789 + 0.068 * cheek - 0.032 * jaw), r * (0.923 + 0.098 * jaw), 0.03 - 0.426 * jaw**2


def features(x, z, smile=0, drop=0):
    """Forward displacement of bridge, nose, cheeks, philtrum and chin."""
    u = np.abs(x)
    nose = 0.097 * bump(x, z, 0, -0.061, 0.127, 0.31)
    nose += 0.149 * bump(x, z, 0, -0.267, 0.147, 0.115)
    nose += 0.082 * bump(u, z, 0.124, -0.309, 0.073, 0.065)
    nose -= 0.047 * bump(u, z, 0.103, -0.335, 0.051, 0.028)
    nose -= 0.017 * bump(x, z, 0, -0.428, 0.034, 0.061)
    cheeks = (0.064 + 0.034 * smile) * bump(u, z, 0.444, -0.294 + 0.047 * smile, 0.263, 0.177)
    sockets = -0.078 * bump(u, z, EYES, -0.026, 0.23, 0.128)
    ridge = 0.043 * bump(u, z, 0.34, 0.173, 0.32, 0.124)
    lips = 0.069 * bump(x, z, 0, -0.517, 0.302, 0.123) - 0.023 * bump(x, z, 0, -0.678, 0.23, 0.049)
    chin = (0.097 - 0.044 * drop) * bump(x, z, 0, -0.804, 0.247, 0.134)
    corners = -0.019 * smile * bump(u, z, 0.332, -0.472, 0.032, 0.053)
    fold = -0.012 * smile * bump(u, z, 0.252 - 0.69 * (z + 0.39), -0.414, 0.034, 0.118)
    return nose + cheeks + sockets + ridge + lips + chin + corners + fold


def front(x, z, smile=0, drop=0):
    rx, ry, center = skull(z)
    return center - ry * np.sqrt(np.maximum(0, 1 - (x / rx) ** 2)) - features(x, z, smile, drop)


def tint(x, z):
    u = np.abs(x)
    blush = bump(u, z, 0.456, -0.295, 0.196, 0.147)
    nose = bump(x, z, 0, -0.251, 0.21, 0.134)
    makeup = bump(u, z, 0.36, 0.045, 0.25, 0.109)
    lip = bump(u, z, 0.03, -0.502, 0.287, 0.112)
    base = mix(rgb(SKIN), rgb("f6a07c"), 0.53 * np.exp(-((x / 0.73) ** 2 + (z / 0.83) ** 2)))
    base = mix(base, rgb("e46252"), blush * 0.46 + nose * 0.24 + lip * 0.36)
    base = mix(base, rgb("8f4438"), 0.34 * makeup)
    return base * (1 - 0.87 * bump(u, z, 0.103, -0.343, 0.049, 0.022)[..., None])


def sculpt(smile=0, drop=0):
    # Place extra vertices only in the face chart.
    a = np.interp(np.arange(321), [0, 44, 276, 320], [-np.pi, -0.98, 0.98, np.pi])[None]
    latitude = np.interp(np.arange(193), [0, 42, 128, 192], [-np.pi / 2, -0.55, 0.078, np.pi / 2])[
        :, None
    ]
    z = 0.061 + 1.045 * np.sin(latitude)
    rx, ry, center = skull(z)
    x = rx * np.sin(a)
    y = center - ry * np.cos(a) - features(x, z, smile, drop) * smooth(np.cos(a) * 2)
    color = tint(x, z)
    # Freckles belong to the deforming cheek. Bake the pigment into the front
    # chart so it can never float, wink out or shadow the face as the jaw turns.
    rng = np.random.default_rng(763)
    patch = (np.abs(a) < 1.02) & (z > -0.45) & (z < -0.11)
    u, v = x[patch], np.broadcast_to(z, x.shape)[patch]
    shade = np.zeros_like(u)
    for side in (-1, 1):
        for _ in range(35):
            cx = side * rng.uniform(0.093, 0.547)
            cz = rng.normal(-0.235, 0.046) + 0.036 * np.cos(cx * 11)
            r = rng.uniform(0.007, 0.017)
            shade += rng.uniform(0.14, 0.41) * bump(u, v, cx, cz, r, r * 0.86)
    color[patch] = mix(color[patch], rgb("81382c"), np.minimum(shade, 0.66))
    jaw = smooth((-z - 0.45) / 0.35) * smooth(np.cos(a) * 1.8)
    return surface(xyz(x, y, z - 0.083 * drop * jaw), color, M.SKIN, closed=True)


@lru_cache(maxsize=1)
def shapes():
    return BlendShapes(sculpt(), smile=sculpt(1), open=sculpt(drop=1))


def eye(side, gaze, blink, raised, smile):
    """Lay the lid margins on a curved patch. Both rims meet during a blink."""
    u = np.sin(np.linspace(-np.pi / 2, np.pi / 2, 65))[None]
    v = np.linspace(0, 1, 25)[:, None]
    arc = np.sqrt(np.maximum(0, 1 - u**2))
    x = side * (EYES + 0.181 * u)
    line = -0.049 + 0.013 * u + gaze[1] * 0.047
    middle = line - 0.027 * arc
    height = 0.094 - 0.011 * smile + 0.024 * raised + 0.02 * gaze[1]
    top = middle + (1 - blink) * (line + height * arc * (1 - 0.052 * u) - middle)
    bottom = middle + (1 - blink) * (line - (0.064 - 0.017 * smile) * arc - middle)
    z = bottom + v * (top - bottom)

    # The visible cornea stays put under the moving lids.
    def lens(z):
        d = np.clip((z + 0.034) / 0.205, -1, 1)
        return front(x, z, smile) - 0.005 - (0.103 - 0.086 * d**2) * arc**1.57

    y = lens(z)
    offset = np.clip(gaze, -1, 1) * (0.123, 0.105)
    uv = np.stack(
        np.broadcast_arrays((x - side * EYES - offset[0]) / 0.098, (z + 0.036 - offset[1]) / 0.103),
        axis=-1,
    )
    result = []
    if blink < 0.998:
        result.append(surface(xyz(x, y, z), "338978", M.EYE, uv=uv))
    for sign, edge in [(-1, bottom), (1, top)]:
        f = np.linspace(0, 1, 23)[:, None]
        dist = 0.104 if sign == 1 else 0.083
        rim_z = edge + sign * (0.027 + dist * arc) * f
        rim_y = front(x, rim_z, smile) + (0.008 if sign > 0 else 0.002) * f
        depth = front(x, edge, smile) - lens(edge)
        rim_y -= (depth + 0.004) * (1 - smooth(f))
        rim_y -= np.sin(f * np.pi) * (0.016 if sign == 1 else 0.007) * arc
        shadow = rgb("883d39" if sign == 1 else "e99676")
        pigment = mix(shadow, tint(x, rim_z), smooth(f / 0.81))
        if sign == 1:
            fold = np.exp(-(((f - 0.414 - 0.062 * u) / 0.067) ** 2)) * arc
            rim_y += 0.007 * fold
            pigment *= 1 - 0.253 * fold[..., None]
        else:
            tear = np.exp(-(((f - 0.133) / 0.096) ** 2)) * arc
            pigment += np.array([0.093, 0.049, 0.034]) * tear[..., None]
        result.append(surface(xyz(x, rim_y, rim_z), pigment, M.SKIN))
        weights = 0.002 + arc * ((0.009 + 0.003 * u) if sign == 1 else 0.002)
        result.append(
            tube(
                xyz(x, lens(edge) - 0.006, edge)[0],
                weights[0],
                "2e1820" if sign == 1 else "854334",
                n=8,
            )
        )
    # Eyelash fans join the upper margin and taper away from the face.
    for j in (44, 47, 50, 53, 56, 59, 61):
        p = np.array([x[0, j], lens(top)[0, j] - 0.009, top[0, j]])
        result.append(
            tube(
                [p, np.add(p, (side * 0.014, -0.032, 0.008)), np.add(p, (side * 0.049, -0.055, 0.037))],
                [0.008, 0.0048, 0.0004],
                "321c23",
                n=5,
                steps=6,
            )
        )
    b = np.linspace(-1, 1, 42)
    bx = side * (0.337 + 0.23 * b)
    bz = 0.149 + 0.062 * (1 - (b - 0.19) ** 2) - 0.023 * b + raised * (0.07 - 0.038 * b)
    path = xyz(bx, front(bx, bz) - 0.014, bz)
    thickness = 0.001 + 0.037 * (1 - 0.41 * b) * (1 - b**4) ** 0.45
    # Hair direction changes from near vertical at the nose to almost flat at
    # the outer end. Individual tips break up the silhouette in close-ups.
    result.append(tube(path, thickness * 0.84, BROW, M.HAIR, n=12, flat=0.62))
    u = np.linspace(0, 1, 7)
    j = np.arange(63)[:, None]
    progress = 0.03 + j / 70 + 0.011 * np.sin(j * 5.61)
    q = np.clip(progress + u * (0.04 + progress * 0.066), 0.025, 0.99)
    px, py, pz = (np.interp(q, (b + 1) / 2, c) for c in path.T)
    width = np.interp(q, (b + 1) / 2, thickness)
    v = (0.798 * np.sin(j * 2.4937) + 0.39 * np.cos(j * 1.381)) * 0.69
    pz += (v * 0.696 + (u - 0.5) * (1.02 - progress * 0.79)) * width
    py -= (0.51 + 0.41 * np.sin(u * np.pi)) * width
    shades = rgb(BROW)[None, None, :] * (0.53 + 0.46 * u + 0.21 * np.sin(j * 1.17))[..., None]
    result.append(
        fibers(xyz(px, py, pz), width * (0.079 * (1 - u) + 0.006), shades, sides=4, normal=(0, -1, 0))
    )
    return merge(result)


def mouth(expression):
    shape = expression.mouth
    smile = expression.smile
    opening = shape.opening * (1 - shape.seal)
    width = 0.241 + 0.071 * smile + 0.039 * shape.spread - 0.09 * shape.roundness
    u = np.linspace(-1, 1, 67)[None]
    v = np.linspace(0, 1, 13)[:, None]
    x = u * width
    bow = (1 - u**2) ** 0.72
    z = -0.538 + 0.086 * smile * u**2 + expression.asymmetry * 0.038 * u
    top = z + (0.007 + 0.044 * opening) * bow - 0.008 * np.exp(-((u / 0.25) ** 2))
    bottom = z - (0.008 + 0.139 * opening) * bow
    result = []
    mid = bottom + v * (top - bottom)
    cavity = front(x, mid, smile, opening) - 0.025
    incisors = np.exp(-(((np.sin(x * 31.4)) / 0.16) ** 2))
    enamel = (
        smooth((opening - 0.055) / 0.158)
        * smooth((v - 0.513 - 0.062 * incisors - 0.136 * u * u) * 22)
        * smooth((0.89 - np.abs(u)) * 5)
    )
    enamel *= 1 - 0.15 * incisors - 0.24 * u * u
    color = mix(rgb("3d1725"), rgb("ffefd9"), enamel)
    color = mix(color, rgb("bf4750"), 0.73 * smooth((0.27 - v) * 10) * bow)
    result.append(surface(xyz(x, cavity, mid), color, M.MATTE))
    for edge, sign in ((bottom, -1), (top, 1)):
        accent = 0.021 * np.exp(-(((np.abs(u) - 0.28) / 0.2) ** 2))
        lift = 0.039 + accent if sign > 0 else 0.058
        lip = edge + sign * lift * bow * v
        y = front(x, lip, smile, opening) - (0.037 + 0.028 * shape.roundness) * (1 - v)
        y -= bow * np.sin(np.pi * v) * 0.026
        colors = mix(rgb("a94239" if sign > 0 else "dd6b5b"), tint(x, lip), v**1.6)
        colors *= (1 - 0.264 * np.abs(u) ** 5)[..., None]
        if sign < 0:
            sheen = np.exp(-(((v - 0.48) / 0.091) ** 2) - ((u + 0.08) / 0.4) ** 2)
            colors += np.array([0.074, 0.039, 0.037]) * sheen[..., None]
        result.append(surface(xyz(x, y, lip), colors, M.SKIN))
    return merge(result)


@lru_cache(maxsize=1)
def details():
    parts = []
    for side in (-1, 1):
        ear = (side * 0.77, -0.024, -0.225)
        parts.append(ball(ear, (0.166, 0.102, 0.254), "ea886c", M.SKIN, n=36, rot=(0, side * 9, 0)))
        parts.append(ball((side * 0.80, -0.092, -0.22), (0.115, 0.04, 0.177), "b55648", M.SKIN, n=24))
        parts.append(
            tube(
                [
                    (side * 0.804, -0.13, -0.346),
                    (side * 0.759, -0.137, -0.292),
                    (side * 0.776, -0.135, -0.156),
                    (side * 0.851, -0.128, -0.135),
                ],
                [0.008, 0.035, 0.028, 0.004],
                "ef8c6b",
                M.SKIN,
                n=9,
                steps=17,
            )
        )
        parts.append(
            hoop(
                (side * 0.805, -0.10, -0.464),
                (0.072, 0.097),
                0.015,
                "f9ba50",
                M.METAL,
                rot=(87, 0, side * 27),
                n=32,
            )
        )
        parts.append(gem((side * 0.805, -0.10, -0.589), (0.043, 0.043, 0.071), "34cebe"))

    return merge(parts)


@lru_cache(maxsize=1)
def curls():
    rng = np.random.default_rng(818)
    parts = [ball((0, 0.216, 0.326), (0.972, 0.966, 0.982), "572030", M.HAIR, n=72)]
    colors = ("703027", "6b2725", "69221f", "913626", "85281d", "772417")

    def curl(path, width, normal=(0, -1, 0), twist=0.5, flat=0.77):
        i = len(parts)
        parts.append(
            lock(
                path,
                width,
                colors[i % len(colors)],
                seed=i * 31,
                normal=normal,
                twist=twist,
                strands=8,
                steps=24,
                clumps=3,
                flat=flat,
            )
        )

    # Spiral sections trail from the crown and curl back around the ear.
    for j in range(18):
        theta = 1.10 + (np.pi * 2 - 2.20) * j / 17
        span = rng.uniform(0.978, 1.14)
        count = 10
        t = np.linspace(0, 1, count)
        phi = theta + 0.33 * (1 - t) + 0.089 * np.sin(t * 9 + j * 2)
        r = span * (0.37 + 0.59 * np.sin(t * 2.15)) + 0.055 * np.sin(t * 17 + j)
        z = 1.16 - t**1.45 * rng.uniform(1.63, 2.1)
        path = xyz(r * np.sin(phi), 0.035 - r * np.cos(phi), z)
        curl(path, rng.uniform(0.15, 0.229), (np.sin(theta), -np.cos(theta), 0), 3.2)
    for side in (-1, 1):
        curl(
            [
                (side * 0.65, -0.39, 0.77),
                (side * 0.84, -0.55, 0.51),
                (side * 0.847, -0.585, 0.25),
                (side * 0.77, -0.57, 0.034),
                (side * 0.791, -0.5, -0.167),
                (side * 0.865, -0.441, -0.214),
                (side * 0.905, -0.45, -0.123),
            ],
            0.105,
            twist=2.4,
        )
    for j in range(9):
        t = np.linspace(0, 1, 9)
        u = j / 8 - 0.5
        a = (t - 0.43) * 2.04
        path = xyz(
            0.87 * np.sin(a) + 0.085 * np.sin(j * 0.9),
            0.94 * u - 0.15 - 0.197 * np.sin(3.8 * t + j * 0.4),
            0.316 + (0.879 - 0.406 * u * u) * np.cos(a) + 0.072 * np.sin(10.47 * t + j * 0.67),
        )
        curl(path, 0.177, (0, 0, 1), 2.1, 0.64)
    for j in range(6):
        part = (-0.48 + j * 0.068, -0.15 - j * 0.064, 1.045 + 0.071 * np.sin(j * 0.9))
        # Sweep a thick forelock across the top of the forehead.
        curl(
            [
                part,
                (part[0] - 0.144, -0.673, 1.018 - j * 0.041),
                (-0.06 - j * 0.039, -0.811, 0.94 - j * 0.063),
                (0.356 - j * 0.051, -0.863, 0.893 - j * 0.058 + 0.055 * np.sin(j * 1.6)),
                (0.716 - j * 0.045, -0.754, 0.841 - j * 0.055 + 0.058 * np.cos(j * 2.7)),
                (0.83 - j * 0.023, -0.61, 0.607 - j * 0.043),
                (0.736 - j * 0.019, -0.741, 0.476 - j * 0.036),
            ],
            0.193 - j * 0.012,
            twist=1.6 + j * 0.35,
            flat=0.76,
        )
    for j in range(4):
        curl(
            [
                (-0.233, -0.38, 1.02),
                (-0.56, -0.702, 0.921),
                (-0.747 + 0.045 * j, -0.703, 0.736 - j * 0.05),
                (-0.853 + 0.06 * j, -0.677, 0.557 - j * 0.071),
                (-0.788 + 0.043 * j, -0.635, 0.367 - j * 0.068),
                (-0.665 + 0.021 * j, -0.718, 0.357 - j * 0.041),
            ],
            0.152 - j * 0.014,
            twist=2.3,
        )
    # A teal band and a brass, four-point compass pin.
    parts.append(hoop((0, 0.164, 0.494), (1.068, 1.013), 0.079, "0f8180", M.FABRIC, rot=(49, 0, 0)))
    coin = (-0.706, -0.869, 0.64)
    parts.append(ball(coin, (0.161, 0.052, 0.161), "e99536", M.METAL, n=32))
    parts.append(ball((-0.706, -0.91, 0.64), (0.125, 0.038, 0.125), "0b5260", M.METAL, n=32))
    for j in [0, 90]:
        parts.append(
            ball(
                (-0.706, -0.95, 0.64),
                (0.035, 0.015, 0.132),
                "f9c249",
                M.METAL,
                n=16,
                rot=(0, 21 + j, 0),
            )
        )
    parts.append(gem((-0.706, -0.967, 0.64), (0.046, 0.026, 0.046), "5fe4c9"))
    return merge(parts).place(scale=(0.883, 0.969, 0.953))


@lru_cache(maxsize=1)
def hair_weights():
    # Path distance is stored in each lock's V coordinate. Limit secondary
    # movement to the loose tips below the temples and the nape.
    vertices = curls().vertices
    x, y, z = vertices[:, :3].T
    w = vertices[:, 10] ** 2 * smooth((0.37 - z) / 0.76) * (vertices[:, 11] == M.HAIR)
    ids = np.flatnonzero(w)
    return ids, w[ids], (2 * y + 0.82 * x + z)[ids]


def sway(t):
    model = curls()
    ids, w, phase = hair_weights()
    v = model.vertices.copy()
    wind = 5.4 * t + phase
    v[ids, 0] += w * (0.061 * np.sin(wind) + 0.021 * np.sin(10.24 * t - phase))
    v[ids, 1] += w * 0.054 * np.cos(wind)
    v[ids, 2] += w * 0.016 * np.sin(wind * 1.82)
    return Mesh(v, model.faces)


def portrait(pose, expression, t):
    head = pose.matrix("head")
    parts = [
        shapes().deform(
            smile=max(0, expression.smile), open=expression.mouth.opening * (1 - expression.mouth.seal)
        ),
        details(),
        mouth(expression),
        sway(t),
    ]
    for side, sign in ((-1, "R"), (1, "L")):
        direction = head[:3, :3].T @ -pose.matrix("eye." + sign)[:3, 1]
        blink = expression.blink_left if side == 1 else expression.blink_right
        raised = expression.brows + side * expression.asymmetry * 0.5
        parts.append(eye(side, direction[[0, 2]], blink, raised, expression.smile))
    head[:3, :3] *= RADIUS
    return merge(parts).moved(head)
