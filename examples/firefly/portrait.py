# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Mira's face, sculpted in head space. A model unit is one head radius."""

from functools import lru_cache

import numpy as np

from fableframe import BlendShapes, Mesh, SpringTrack, SurfacePin, merge
from fableframe.geometry import Material as M
from fableframe.geometry import (
    ball,
    fair_corners,
    gem,
    hoop,
    normalize,
    rgb,
    surface,
    transform,
    tube,
    xyz,
)
from fableframe.groom import fibers, lock
from fableframe.skeleton import align

SKIN = "ca7953"
RADIUS = 0.14
EYES = 0.341
BROW = "441f24"
LONGITUDE = np.interp(np.arange(321), [0, 44, 276, 320], [-np.pi, -0.98, 0.98, np.pi])
BAND_HEIGHT = 0.162
GROOM_SCALE = (0.883, 0.969, 0.953)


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
    nose = 0.118 * bump(x, z, 0, -0.071, 0.121, 0.287)
    nose += 0.143 * bump(x, z, 0, -0.279, 0.124, 0.102)
    nose += 0.076 * bump(u, z, 0.115, -0.302, 0.065, 0.061)
    # Recess the nostrils behind a turned alar rim, with a small
    # columella and a crease beneath each wing of the nose.
    arch = -0.334 + 0.138 * (u - 0.09)
    nose -= 0.077 * bump(u, z, 0.093, arch, 0.037, 0.018)
    nose += 0.019 * bump(u, z, 0.142, arch + 0.031, 0.052, 0.042)
    nose += 0.017 * bump(x, z, 0, -0.317, 0.091, 0.079)
    nose += 0.033 * bump(x, z, 0, -0.347, 0.041, 0.029)
    nose -= 0.028 * bump(u, z, 0.172 + 0.17 * (z + 0.31), -0.319, 0.022, 0.047)
    nose += 0.014 * bump(u, z, 0.051 - (z + 0.42) * 0.193, -0.435, 0.026, 0.054)
    nose -= 0.017 * bump(x, z, 0, -0.428, 0.034, 0.061)
    cheeks = (0.072 + 0.043 * smile) * bump(u, z, 0.425, -0.289 + 0.054 * smile, 0.248, 0.169)
    cheeks += 0.014 * smile * bump(u, z, 0.372, -0.338, 0.122, 0.114)
    cheeks += 0.021 * bump(u, z, 0.542, -0.213, 0.212, 0.125)
    cheeks -= 0.018 * bump(u, z, 0.571, -0.49, 0.19, 0.191)
    sockets = -0.078 * bump(u, z, EYES, -0.026, 0.23, 0.128)
    ridge = 0.043 * bump(u, z, 0.34, 0.173, 0.32, 0.124)
    lips = 0.069 * bump(x, z, 0, -0.517, 0.302, 0.123) - 0.023 * bump(x, z, 0, -0.678, 0.23, 0.049)
    chin = (0.097 - 0.044 * drop) * bump(x, z, 0, -0.804, 0.247, 0.134)
    corners = -0.029 * smile * bump(u, z, 0.318 + 0.01 * np.sign(x), -0.464, 0.036, 0.054)
    fold = -0.017 * smile * bump(u, z, 0.248 - 0.68 * (z + 0.39), -0.413, 0.043, 0.122)
    lips -= 0.013 * bump(x, z, 0.024, -0.672, 0.181, 0.044)
    chin += 0.011 * bump(u, z, 0.098, -0.797, 0.089, 0.069)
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
    socket = bump(u, z, 0.293, -0.057, 0.241, 0.133)
    trough = bump(u, z, 0.296, -0.154 + 2.67 * (u - 0.342) ** 2, 0.184, 0.025)
    base = mix(base, rgb("8f4438"), 0.399 * makeup + 0.236 * socket)
    base = mix(base, rgb("95493e"), 0.168 * trough)
    base = mix(base, rgb("965243"), 0.274 * bump(u, z, 0, -0.672, 0.22, 0.043))
    arch = -0.336 + 0.138 * (u - 0.09)
    nostril = bump(u, z, 0.095, arch, 0.042, 0.018)
    side = bump(u, z, 0.157, -0.223, 0.057, 0.129)
    tip = bump(x, z, 0, -0.275, 0.158, 0.1)
    rim = bump(u, z, 0.171 + 0.17 * (z + 0.31), -0.323, 0.023, 0.038)
    base = mix(base, rgb("a94c37"), 0.27 * side + 0.459 * rim)
    base = mix(base, rgb("ec7052"), 0.30 * tip)
    base = mix(base, rgb("430f14"), 0.896 * smooth(1.55 * nostril))
    return mix(base, rgb("b2503a"), 0.284 * bump(u, z, 0.15, -0.328, 0.043, 0.024))


def complexion(x, z):
    """Dry cheeks and a narrower highlight across the bridge of the nose."""
    u = np.abs(x)
    nose = bump(x, z, 0, -0.194, 0.123, 0.224)
    bridge = bump(x, z, 0, 0.13, 0.204, 0.32)
    brow = bump(u, z, 0.299, 0.178, 0.326, 0.116)
    cheek = bump(u, z, 0.449, -0.203, 0.187, 0.081)
    chin = bump(x, z, 0, -0.81, 0.248, 0.124)
    oil = 0.231 * nose + 0.122 * bridge + 0.066 * brow + 0.123 * cheek + 0.125 * chin
    rim = bump(u, z, 0.117, -0.308, 0.102, 0.078)
    return np.stack((0.476 - oil, 0.11 * nose + 0.63 * rim), axis=-1)


def pigment_noise(x, z, seed):
    """Interpolate sparse pigment variation in the neutral, undeformed face."""
    rng = np.random.default_rng(seed)
    color = np.zeros_like(x)
    for density, amount in ((11, 0.041), (32, 0.031), (87, 0.053)):
        noise = rng.uniform(-1, 1, (3 * density, 3 * density))
        u, v = (1 + x) * density, (1.1 + z) * density
        i, j = u.astype(int), v.astype(int)
        s, t = smooth(u - i), smooth(v - j)
        hi = noise[j, i] * (1 - s) + noise[j, i + 1] * s
        lo = noise[j + 1, i] * (1 - s) + noise[j + 1, i + 1] * s
        color += amount * ((1 - t) * hi + t * lo)
    return color


def sculpt(smile=0, drop=0, *, freckles=763):
    # Place extra vertices only in the face chart.
    a = LONGITUDE[None]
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
    rng = np.random.default_rng(freckles)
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
    uv = complexion(x, z)
    grain = pigment_noise(x, z, freckles) * smooth(np.cos(a) * 2)
    color *= 1 + np.array([0.49, 1.09, 1.21]) * grain[..., None]
    uv[..., 0] += grain * 0.82
    uv[..., 1] *= smooth(np.cos(a) * 2)
    return surface(xyz(x, y, z - 0.083 * drop * jaw), color, M.COMPLEXION, uv=uv, closed=True)


@lru_cache(maxsize=3)
def shapes(freckles=763):
    return BlendShapes(
        sculpt(freckles=freckles),
        smile=sculpt(1, freckles=freckles),
        open=sculpt(drop=1, freckles=freckles),
    )


def facial_motion(skin, expression, character=0):
    """Move the central cheek, brow pinch and nostrils in the actor's rest chart.

    The eye and lip patches attach to the same moving boundary rings. The
    alar lift moves pigmentation as well as silhouette, even in profile.
    """
    chart = skin.vertices.reshape(193, 321, 12)
    # Character-specific resting asymmetry in addition to the animated
    # cheek lead. Keep corrections local so the seated jaw stays continuous.
    bias = (0.77, -0.83, 0.63)[character]
    breathe = expression.flare
    pinch = expression.furrow
    squeeze = expression.squint
    lead = expression.corners
    grid = chart[31:163, 47:274]
    x, _, z = grid[..., :3].transpose(2, 0, 1)
    u = np.abs(x)
    nose = bump(x, z, 0, -0.28, 0.194, 0.177)
    wing = bump(u, z, 0.123, -0.319, 0.069, 0.066)
    cheek = bump(u, z, 0.453, -0.253, 0.156, 0.17)
    lift = (squeeze * 0.72 + (0.50 * lead + 0.14 * bias) * np.tanh(x * 7)) * cheek
    knot = bump(u, z, 0.104, 0.153, 0.122, 0.094)
    fold = bump(u, z, 0.043 + 0.113 * (z - 0.14), 0.155, 0.018, 0.089)
    # Both hands and head travel in metres. Here 0.01 corresponds to about
    # 1.4 mm of movement in the final shot.
    dx = 0.0098 * bias * nose + 0.015 * breathe * wing * np.tanh(x * 20)
    dx -= 0.013 * pinch * knot * np.tanh(x * 15)
    dy = (-0.014 * lift - 0.007 * breathe * wing) + pinch * (0.0092 * fold - 0.012 * knot)
    dz = 0.014 * lift + (0.009 * breathe + 0.0019 * bias * x) * wing
    dz -= 0.016 * pinch * knot
    # Keep one unchanged ring of neighbours outside the active region.
    fade = smooth((0.617 - u) / 0.107) * smooth((z + 0.647) / 0.20) * smooth((0.581 - z) / 0.231)
    grid[..., :3] += xyz(dx, dy, dz) * fade[..., None]
    grid[..., 6:9] *= 1 - (0.161 * pinch * fold)[..., None]
    # Rebuild the normals from the shifted tangent planes. Keep the
    # authored normals where the displacement fades at the boundary.
    rows, cols = np.gradient(grid[..., :3], axis=(0, 1))
    updated = normalize(np.cross(cols, rows))
    grid[1:-1, 1:-1, 3:6] = normalize(mix(grid[..., 3:6], updated, smooth(fade * 2)))[1:-1, 1:-1]
    return skin


def tear_corner(xx, zz, side):
    """Round the inner edge of the sclera inside the opening of the lids.

    The first and last rows stay attached to the lash lines. The teardrop
    shares an entire curved meridian with the sclera and folds down to a
    point at the medial canthus. No part is visible through a closed eye.
    """
    t = np.linspace(0, 1, len(xx))[:, None]
    distance = (side * xx - (EYES - 0.171)) / 0.342
    # Push out the lower third slightly. Interpolate both margins on the
    # same grid so the new columns also close cleanly during a blink.
    arch = np.sin(np.pi * t) * (1.33 - t)
    weight = distance * np.exp(-((distance / 0.086) ** 2))
    weight *= smooth((zz[-1] - zz[0]) / 0.022)
    x = xx + side * 0.131 * weight * arch
    x[[0, -1]] = xx[[0, -1]]
    hi = np.interp(x, xx[0, ::-1], zz[-1, ::-1])
    lo = np.interp(x, xx[0, ::-1], zz[0, ::-1])
    z = lo + t * (hi - lo)
    z[[0, -1]] = zz[[0, -1]]
    cut = 12
    inner, lens = (
        (slice(-cut - 1, None), slice(None, -cut))
        if side > 0
        else (slice(None, cut + 1), slice(cut, None))
    )
    return x, z, inner, lens


def caruncle(x, y, z, side):
    """A low fleshy crescent under the inner corner of the eyelids."""
    t = np.linspace(0, 1, len(x))[:, None]
    distance = side * (x - x[:, -1 if side > 0 else 0, None])
    w = distance / np.max(distance, axis=1, keepdims=True)
    thickness = z[-1] - z[0]
    dome = np.sin(np.pi * w) * np.sin(np.pi * t)
    depth = dome * smooth(thickness / 0.024)
    depth[:, [0, -1]] = 0
    p = xyz(x, y - 0.0048 * depth, z)
    dz, dx = np.gradient(p, axis=(0, 1))
    normals = normalize(np.cross(normalize(dz), normalize(dx)))
    tip, next_to = (-1, -2) if side > 0 else (0, 1)
    normals[:, tip] = normals[:, next_to]
    c = mix(rgb("943839"), rgb("ee9881"), (0.16 + 0.57 * w + 0.24 * depth) * (1 - 0.42 * t**4))
    return eye_patch(p, c, M.SKIN, None, normals, side < 0, side > 0)


def eye_patch(points, pigment, material, uv, normals, left, right):
    """Drop the collapsed triangle at each pointed end of a horizontal grid."""
    mesh = surface(points, pigment, material, uv=uv, normals=normals)
    count = 2 * (points.shape[1] - 1)
    columns = np.arange(len(mesh.faces)) % count
    mesh.faces = mesh.faces[(columns >= int(left)) & (columns < count - int(right))]
    return mesh


def pupil_uv(uv, radial, constriction):
    """Move iris pigment toward the pupil while keeping the limbal ring fixed.

    Only remap pigment coordinates, after generating the cornea's normals.
    The gain is bounded so that its radial derivative never reverses the iris.
    """
    if not -0.33 <= constriction <= 0.4:
        raise ValueError("Pupil gain must be in [-0.33, 0.4]")
    return uv * (1 + constriction * (1 - smooth((radial - 0.49) / 0.46)))[..., None]


def eye(skin, side, gaze, blink, raised, smile, constriction=0, *, furrow=0, squint=0, bias=0):
    """Wrap the two lid rolls around a convex cornea. Meet at the same margin."""
    x0, x1 = (176, 258) if side > 0 else (62, 144)
    rim, u, v = open_rim(skin, x0, x1, 76, 130, 103)
    u *= side
    z0 = -0.042
    height = 0.094 - 0.016 * smile + 0.018 * raised + 0.029 * gaze[1]
    height *= 1 + 0.059 * bias * side - 0.21 * squint
    # Close a sub-pixel slit before precision collapses the corner triangles.
    blink = 1.0 if blink >= 0.9995 else blink
    opening = 1 - blink
    arc = np.abs(v) ** 1.3
    tilt = 0.021 * u
    line = z0 + tilt + 0.061 * gaze[1]
    middle = line - 0.028 * (1 - u**2)
    top = line + height * arc * (1 - 0.109 * u)
    bottom = line - (0.068 - 0.029 * smile) * arc * (1 + 0.17 * u) * (1 - 0.47 * squint)
    upper = v >= 0
    edge = middle + opening * (np.where(upper, top, bottom) - middle)
    x = side * (EYES + 0.171 * u)
    # A steeper curve on the temporal side recesses the outer canthus.
    pivot = np.array([side * 0.245, -0.576, z0])
    offset = np.clip(gaze, -1, 1) * (0.145, 0.123)
    center = np.array([side * EYES, z0]) + offset

    def cornea(xx, zz):
        radius2 = (xx - pivot[0]) ** 2 + (zz - pivot[2]) ** 2
        y = pivot[1] - np.sqrt(np.maximum(0.0001, 0.279**2 - radius2))
        # Compress the iris in the direction of rotation as she looks away.
        d = np.stack(np.broadcast_arrays(xx - center[0], zz - center[1]), axis=-1)
        uv = d + 0.56 * gaze * (d @ gaze)[..., None]
        uv /= (0.090, 0.094)
        bulge = 0.009 * np.exp(-0.88 * (uv**2).sum(axis=-1))
        return y - bulge, uv

    result = []
    inner_y, _ = cornea(x, edge)
    if opening:
        # Join corresponding upper and lower lid points vertically. A fan
        # from a single centre would cross the curved slit in a near blink.
        mid = (len(u) - 1) // 2
        t = np.linspace(0, 1, 37)[:, None]
        zz = edge[: mid + 1] * t + edge[mid:][::-1] * (1 - t)
        xx = np.broadcast_to(x[: mid + 1], zz.shape)
        xx, zz, inner, lens = tear_corner(xx, zz, side)
        yy, uv = cornea(xx, zz)
        corner = caruncle(xx[:, inner], yy[:, inner], zz[:, inner], side)
        xx, yy, zz, uv = (a[:, lens] for a in (xx, yy, zz, uv))
        # Optical normals follow the eye's rotated axis. Fit a small
        # convex lens over the pigmented iris and keep it clear of the lids.
        axis = np.array([gaze[0], -np.sqrt(max(0, 1 - gaze @ gaze)), gaze[1]])
        axes = align((0, -1, 0), axis)
        radial = np.linalg.norm(uv, axis=-1)
        slope = (0.798 + 0.114 * radial**2)[..., None] * uv
        normals = normalize(xyz(slope[..., 0], -1, slope[..., 1]) @ axes.T)
        # Tighten the pupil with a soft transition inside the limbal ring.
        uv = pupil_uv(uv, radial, constriction)
        result.append(eye_patch(xyz(xx, yy, zz), "388a7b", M.CORNEA, uv, normals, side > 0, side < 0))
        result.append(corner)

    # The tear duct is inset and warm. Bring a small bead of moisture
    # along the lower lid. A crease sinks above the upper tarsal plate.
    outward = u**3 * np.where(u > 0, 0.041, 0.023)
    outer_x = x + side * outward
    # Carry the slope of a closed blink through the two canthi.
    # Leave a fine wedge for the leading triangle at each corner.
    extension = outward * (0.021 + (0.056 * u + 0.0016 * side) * blink) / 0.171
    outer_z = edge + extension + v * np.where(upper, 0.079 + 0.048 * blink, 0.065)
    outer_y = front(outer_x, outer_z, smile) - 0.004
    inner_y -= 0.004
    t = np.linspace(0, 1, 22)[:, None]
    ridge = 1 - u**4
    rx = x + t * (outer_x - x)
    rz = edge + t * (outer_z - edge)
    ry = inner_y + smooth(t) * (outer_y - inner_y)
    ry -= (np.sin(np.pi * t) * np.where(upper, 0.023, 0.014)) * ridge
    depth = np.exp(-(((t - 0.654 - 0.06 * u) / 0.099) ** 2)) * upper * ridge
    lower = (
        np.exp(-(((t - 0.61 - 0.12 * u) / 0.115) ** 2))
        * ~upper
        * ridge
        * (max(0, smile) + 0.49 * squint)
    )
    ry += 0.01 * depth + 0.006 * lower
    border = tint(outer_x, outer_z)
    dye = np.where(upper[:, None], rgb("8c4537"), rgb("ce7860"))
    pigment = mix(dye, border, smooth(t / 0.79))
    pigment *= 1 - 0.419 * depth[..., None] - 0.167 * lower[..., None]
    wet = np.exp(-(((t - 0.14) / 0.071) ** 2)) * ~upper * ridge
    pigment += np.array([0.113, 0.048, 0.062]) * wet[..., None]
    uv = complexion(rx, rz)
    uv[..., 0] = np.maximum(0.117, uv[..., 0] - 0.363 * wet)
    uv[..., 1] += 0.495 * ridge * (1 - smooth(t))
    lids = surface(xyz(rx, ry, rz), pigment, M.COMPLEXION, uv=uv, closed=True)
    # When fully closed the upper and lower margins share a tangent at
    # either corner. Use the adjacent row there to retain a valid normal.
    corners = np.array([0, (len(u) - 1) // 2, len(u) - 1])
    lids.vertices[corners, 3:6] = lids.vertices[corners + len(u), 3:6]
    socket = seam(rim, xyz(outer_x, outer_y, outer_z), border, smile, 0)
    join_skin(lids, socket, v, t, 0.82, 0.24)
    result.extend([lids, socket])

    # Lash roots follow the exact lid edge. The fan swings down with
    # the closing lid. A fine brown margin continues around the corners.
    weight = 0.00121 + arc * np.where(upper, 0.00654 + 0.0034 * u, 0.00055)
    points = xyz(x, inner_y - 0.00129, edge)
    # Sweep each half independently. A closed eyelid doubles back on
    # itself and would otherwise give the lash line a zero tangent.
    mid = (len(u) - 1) // 2
    result.append(tube(points[: mid + 1], weight[: mid + 1], "401d23", n=8))
    result.append(tube(points[mid:], weight[mid:], "aa5a4a", n=7))
    result.append(lashes(points, u, side, blink))
    result.append(eyebrow(skin, lids, socket, side, raised, furrow, bias))
    return merge(result)


def lashes(points, u, side, blink):
    """Sweep fine, uneven fans directly out of both moving lid rims."""
    mid = len(u) // 2
    paths, radii, colors = [], [], []
    for up in (True, False):
        count = 43 if up else 22
        i = np.arange(count)
        phase = i * 2.337 + 0.79 * side
        # The nasal third has no thick liner. Keep hairs sparse and short
        # there, then group longer strands toward the temple.
        t = (i + 0.43 + 0.239 * np.sin(phase)) / count
        location = -0.793 + 1.75 * (1 - (1 - t) ** 1.225)
        line = slice(0, mid + 1) if up else slice(mid, None)
        step = 1 if up != (side > 0) else -1
        root = xyz(*(np.interp(location, u[line][::step], row[::step]) for row in points[line].T))
        amount = smooth((location + 0.89) / 0.69) * smooth((1.12 - location) / 0.34)
        length = (0.014 + 0.027 * amount) * (1 + 0.149 * np.cos(1.379 * phase))
        length *= 1 if up else 0.464
        sweep = (0.107 + 0.556 * location + 0.105 * np.sin(phase * 2.69)) * side
        end = 0.371 + 0.232 * location - 1.108 * blink if up else -0.714 - 0.149 * location
        end += 0.086 * np.sin(phase)
        s = np.linspace(0, 1, 7)[None, :]
        tip = xyz(
            sweep[:, None] * (0.36 + 0.64 * s),
            -1 + (0.143 + (0.319 * blink if up else 0.148)) * s,
            end[:, None] + (0.678 * s - 0.678 if up else 0.258 * (1 - s)),
        )
        paths.append(root[:, None] + tip * (length[:, None] * s)[..., None])
        radius = (0.00121 + 0.00153 * amount) * (1.0 if up else 0.521)
        radii.append(radius[:, None] * (1 - 0.947 * s))
        tint = rgb("351c20" if up else "914e45")
        colors.append(tint[None, None] * (0.847 + 0.19 * np.cos(phase[:, None]) + 0.736 * s)[..., None])
    return fibers(np.vstack(paths), np.vstack(radii), np.vstack(colors), sides=4, normal=(0, 0, 1))


def eyebrow(skin, lids, socket, side, raised, furrow, bias):
    """Fit the arch to the posed forehead and eyelid folds in head space."""
    b = np.linspace(-1, 1, 61)
    pinch = furrow * (1 - smooth((b + 0.921) / 1.45))
    bx = side * (0.337 + 0.23 * b - 0.029 * pinch + 0.005 * side * bias)
    bz = 0.142 + 0.063 * (1 - (b - 0.19) ** 2) - 0.029 * b + raised * (0.089 - 0.049 * b)
    bz += 0.011 * bias * side * (1 - b * b) - 0.038 * pinch
    # Keep a narrow band of skull triangles above the socket, including
    # the glabella. Each brow crosses the rim as the face changes.
    rows = skin.faces[:, 0] // 321
    mask = (rows >= 89) & (rows <= 156)
    shell = merge([Mesh(skin.vertices, skin.faces[mask]), lids, socket])
    guess = front(bx, bz)
    hits = SurfacePin.cast_many(shell, xyz(bx, guess - 0.175, bz), (0, 1, 0), reach=0.276)
    by = np.array([hit.point(shell)[1] if hit else y for hit, y in zip(hits, guess, strict=True)])
    thickness = 0.0007 + 0.0237 * (1 - 0.394 * b) * (1 - b**4) ** 0.655
    path = xyz(bx, by - 0.00045 - 0.098 * thickness, bz)
    result = [tube(path, thickness, BROW, M.HAIR, n=14, up=(0, -1, 0), flat=0.406)]

    # At the head the hairs stand nearly upright. Along the body upper
    # and lower rows meet in a herringbone, then lie flat at the tail.
    s = np.linspace(0, 1, 7)[None]
    j = np.arange(93)[:, None]
    phase = j * 2.4837 + side * 0.571
    root = 0.016 + j / 103 + 0.009 * np.sin(j * 5.61 + side)
    travel = (0.033 + 0.062 * smooth(root / 0.446)) * (1 + 0.19 * np.sin(phase * 1.917))
    q = np.clip(root + s * travel, 0.009, 0.997)
    px, py, pz = (np.interp(q, (b + 1) / 2, c) for c in path.T)
    width = np.interp(q, (b + 1) / 2, thickness)
    lift = 1 - smooth(root / 0.47)
    level = 0.878 * np.sin(phase) - 0.143 * lift
    rise = lift * (1.13 - 0.416 * level) - (1 - lift) * (0.394 * level + 0.174)
    pz += (level + rise * s + 0.212 * np.sin(2.118 * phase + s * 3.14)) * width
    py -= (0.127 + 0.457 * np.sin(2.297 * s)) * width
    strand = rgb(BROW)[None, None] * (0.773 + 0.751 * s + 0.307 * np.sin(phase * 1.53))[..., None]
    radius = width * (0.117 - 0.111 * s)
    result.append(fibers(xyz(px, py, pz), radius, strand, sides=4, normal=(0, -1, 0)))
    return merge(result)


def open_rim(skin, x0, x1, z0, z1, middle):
    """Cut along grid edges. Walk the perimeter from the right corner."""
    grid = skin.vertices.reshape(193, 321, 12)
    indices = np.arange(len(skin.vertices)).reshape(grid.shape[:2])
    boundary = np.concatenate(
        (
            indices[middle:z1, x1],
            indices[z1, x1:x0:-1],
            indices[z1:z0:-1, x0],
            indices[z0, x0:x1],
            indices[z0 : middle + 1, x1],
        )
    )
    # Remove a quad by its upper left grid vertex. This also works when an
    # earlier feature has already been cut in a different part of the face.
    quad = skin.faces[::2, 0]
    row, col = np.divmod(quad, grid.shape[1])
    inside = (x0 <= col) & (col < x1) & (z0 <= row) & (row < z1)
    skin.faces = skin.faces[np.repeat(~inside, 2)]
    # At the two corners the margins meet. The top and bottom ranges
    # can have different numbers of rows.
    x = (boundary % grid.shape[1] - (x0 + x1) / 2) * (2 / (x1 - x0))
    z = boundary // grid.shape[1] - middle
    v = z / np.where(z >= 0, z1 - middle, middle - z0)
    angle = np.arctan2(v, x)
    return skin.vertices[boundary], np.cos(angle), np.sin(angle)


def fill_pole(mesh, count):
    """Use one smooth normal where the radial grid collapses to a point."""
    around = mesh.vertices[count : 2 * count - 1, 3:6]
    mesh.vertices[:count, 3:6] = normalize(np.mean(around, axis=0))
    # The first ring has collapsed to one point. Keep the fan, dropping
    # the zero-area triangle from each quad without changing vertex order.
    mesh.faces = mesh.faces[mesh.faces[:, 1] >= count]


def seam(rim, inner, dye, smile, opening, *, vertical=None):
    """Fit the last ring of the patch to the moving face, including normals."""
    s = np.linspace(0, 1, 21)[:, None]
    x, y, z = (inner + (rim[:, :3] - inner) * s[..., None]).transpose(2, 0, 1)

    if vertical is not None:
        z = fair_corners(x, z, s, vertical)

    # Reconstruct the rest height of the jaw. Sculpting lowers the
    # chin when the mouth opens. Evaluating the cheek on the lowered
    # coordinates again would leave a second jawline at the patch edge.
    def depth_at(xx, zz):
        h = zz
        if opening:
            for _ in range(5):
                h = zz + 0.083 * opening * smooth((-h - 0.45) / 0.35)
        return front(xx, h, smile, opening)

    depth = depth_at(x, z)
    w = smooth(s)
    y = depth + (y[0] - depth[0]) * (1 - w) + (y[-1] - depth[-1]) * w
    color = mix(dye, tint(x, z), smooth(s / 0.57))
    color = mix(color, rim[:, 6:9], smooth((s - 0.57) / 0.43))
    # Evaluate derivatives in face space. UV lines fan out widely
    # towards the corners, so differencing in UV would imprint the grid.
    delta = 0.0007
    dx = depth_at(x + delta, z) - depth_at(x - delta, z)
    dz = depth_at(x, z + delta) - depth_at(x, z - delta)
    normals = normalize(xyz(dx, -2 * delta, dz))
    uv = mix(complexion(x, z), rim[:, 9:11], smooth((s - 0.57) / 0.43))
    patch = surface(xyz(x, y, z), color, M.COMPLEXION, uv=uv, normals=normals, closed=True)
    end = patch.vertices[-len(rim) :]
    end[:] = rim
    return patch


def join_skin(roll, patch, v, t, start, corner):
    """Match the outer ring and turn smoothly around a lip or eyelid corner."""
    # The radial grid winds towards +Y. Face the normals forward and blend
    # back to the surrounding skin at the perimeter and where the two halves
    # close. Otherwise the rolled edges can make a black seam in profile.
    n = len(v)
    normals = roll.vertices.reshape(len(t), n, 12)[..., 3:6]
    rim = patch.vertices[:n]
    blend = smooth((t - start) / (1 - start))
    blend = 1 - (1 - blend) * smooth(np.abs(v) / corner)
    normals[:] = normalize(mix(-normals, rim[:, 3:6], blend))
    roll.vertices[-n:] = rim


def mouth(skin, expression):
    """Animate lip rolls over a recessed oral cavity and a curved dental arch."""
    shape = expression.mouth
    smile = expression.smile
    opening = shape.opening * (1 - shape.seal)
    width = 0.216 + 0.064 * smile + 0.028 * shape.spread - 0.092 * shape.roundness
    rim, u, v = open_rim(skin, 74, 246, 28, 60, 47)
    gap = (0.002 + 0.207 * opening + 0.016 * max(0, smile)) * (1 - shape.seal)
    roundness = shape.roundness
    side = expression.corners

    def margins(q, bow):
        # The corners rise at different speeds, with a shallower groove
        # along the lower lip and two peaks at the centre of the upper lip.
        line = -0.544 + 0.077 * smile * q * q + side * 0.032 * q + 0.011 * smile
        line += 0.0021 * np.exp(-((q / 0.171) ** 2))
        line -= 0.0047 * np.exp(-(((np.abs(q) - 0.50) / 0.329) ** 2))
        return line + 0.22 * gap * bow, line - 0.78 * gap * bow

    def lips(q):
        bow = np.maximum(0, 1 - q * q) ** (0.77 - 0.21 * roundness)
        return (*margins(q, bow), bow)

    top, bottom, _ = lips(u)
    upper = v >= 0
    direction = np.where(upper, 1.0, -1.0)
    x = u * width
    z = np.where(upper, top, bottom)
    strength = 1 - u**4
    protrude = 0.004 + (0.031 + 0.032 * roundness) * strength
    y = front(x, z, smile, opening) - protrude
    accent = 0.021 * np.exp(-(((np.abs(u) - 0.298) / 0.212) ** 2))
    thickness = np.where(upper, 0.038 + accent, 0.057 + 0.005 * opening)
    # Carry the slope of the smile through the roll. Without this
    # offset the lip can fold over itself near a raised corner.
    wide = 0.0215 * u**3
    slope = (0.154 * smile * u + side * 0.032) / width
    outer_z = z + wide * slope + direction * thickness * np.abs(v) ** 0.91
    outer_x = x + wide
    outer_y = front(outer_x, outer_z, smile, opening) - 0.004
    t = np.linspace(0, 1, 18)[:, None]
    xx = x + t * (outer_x - x)
    zz = z + t * (outer_z - z)
    yy = y + t * (outer_y - y)
    yy -= np.sin(np.pi * t**0.72) * (0.009 + 0.018 * strength) * np.where(upper, 0.92, 1.08)
    border = tint(outer_x, outer_z)
    vermilion = np.where(upper[:, None], rgb("ae4940"), rgb("e57464"))
    pigment = mix(rgb("662136"), vermilion, smooth(t / 0.287))
    pigment = mix(pigment, border, smooth((t - 0.436) / 0.564))
    pigment *= 1 - 0.231 * (smooth((abs(u) - 0.62) / 0.35) * (1 - smooth(t)))[..., None]
    # The wet edge travels with the lip roll. Its reflection follows the
    # actual light sources. Vertical grooves soften near the corners.
    moisture = (1 - smooth((t - 0.462) / 0.45)) * smooth(np.abs(v) / 0.61)
    furrow = (0.5 + 0.5 * np.cos(u * 92 + np.sin(u * 61) + 2.45 * t)) ** 4
    furrow *= moisture * smooth(t / 0.24)
    yy += 0.00155 * furrow
    pigment *= 1 - 0.061 * furrow[..., None]
    uv = complexion(xx, zz)
    uv[..., 0] += (np.where(upper, 0.291, 0.179) - uv[..., 0]) * moisture + 0.058 * furrow
    uv[..., 1] += 0.45 * moisture
    rolls = surface(xyz(xx, yy, zz), pigment, M.COMPLEXION, uv=uv, closed=True)
    # When the lips seal, both corners sit on the shared lip tangent.
    # Run each first diagonal into the roll to give the corner area,
    # even with one side of the mouth pulling up and the other down.
    rolls.faces = rolls.faces.copy()
    for i in (0, int(np.argmin(u))):
        j = i + len(u)
        rolls.faces[2 * i : 2 * i + 2] = ((i, i + 1, j + 1), (i, j + 1, j))
    cheeks = seam(rim, xyz(outer_x, outer_y, outer_z), border, smile, opening, vertical=v)
    join_skin(rolls, cheeks, v, t, 0.64, 0.29)
    parts = [rolls, cheeks]

    # Retreat from the lip margin into a dark bowl. The teeth hide behind
    # the upper lip when she closes her mouth.
    center = -0.544 + 0.011 * smile - 0.28 * gap
    radius = np.sqrt(np.maximum(0, 1 - t * t))
    bowl = xyz(x * t, -0.765 + (y + 0.765) * t**3 + 0.064 * radius, center + (z - center) * t)
    parts.append(surface(bowl, mix(rgb("250f1d"), rgb("622532"), t**5), M.MATTE, closed=True))
    fill_pole(parts[-1], len(x))

    q = np.linspace(-0.965, 0.965, 161)[None]
    h = np.linspace(0, 1, 12)[:, None]
    hi, _, lift = lips(q)
    # Give every incisor a rolled edge. Moderate colour variation keeps
    # individual teeth visible as one continuous, warm band in a wide shot.
    groove = np.exp(-((np.sin(q * np.pi * 3.45) / 0.146) ** 2))
    teeth = smooth((opening + 0.25 * max(0, smile) - 0.098) / 0.245)
    edge = hi - (0.012 + 0.039 * max(0, smile) + 0.011 * opening) * lift * teeth
    edge += 0.0038 * groove + 0.018 * (1 - teeth) + 0.016 * q**4
    tx = width * q
    ty = front(tx, hi, smile, opening) - (0.004 + (0.031 + 0.032 * roundness) * (1 - q**4))
    z = edge + (0.039 + hi - edge) * h
    y = ty + 0.034 + 0.024 * q**4 + 0.007 * (2 * h - 1) ** 4 + 0.0039 * groove + 0.108 * h**2
    tooth_color = mix(rgb("995751"), rgb("f7ead8"), (1 - 0.193 * groove) * smooth((0.957 - h) / 0.48))
    tooth_color *= (1 - 0.51 * q**4)[..., None]
    parts.append(surface(xyz(tx, y, z), tooth_color, M.MATTE))
    # The tongue lifts separately for consonants and retreats on closure.
    tx = 0.76 * width * q
    _, lo, _ = lips(tx / width)
    tz = lo - 0.059 + h * (0.054 + (0.063 * shape.tongue + 0.028 * opening) * lift)
    tz -= 0.004 * np.exp(-((q / 0.11) ** 2))
    ty = front(tx, lo, smile, opening) + 0.029 + 0.053 * q * q + 0.044 * (1 - h) ** 2
    parts.append(surface(xyz(tx, ty, tz), mix(rgb("75243b"), rgb("e76e73"), h), M.SKIN))
    return merge(parts)


def ear(side):
    """One continuous shell from the ear canal over the helix and around the back."""
    theta = np.linspace(0, np.pi, 111)[:, None]
    angle = np.linspace(-np.pi, np.pi, 137)
    r = np.sin(theta)
    u, v = r * np.cos(angle), r * np.sin(angle)
    facing = smooth(np.cos(theta) * 2.8)
    lobe = smooth((-v - 0.39) / 0.394)
    # A rolled helix surrounds a recessed concha. The antihelix forks
    # towards the temple. The lower branch fades into the fleshy lobe.
    helix = np.exp(-(((r - 0.86) / 0.116) ** 2)) * (1 - lobe) * smooth((v + 1.24 + 0.77 * u) * 2)
    bowl = bump(u, v, -0.097, -0.081, 0.411, 0.447)
    canal = bump(u, v, -0.279, -0.15, 0.183, 0.192)
    arch = 0.361 - 0.33 * (v + 0.028) ** 2 - 0.62 * smooth((-v - 0.16) / 0.493)
    fork = 0.7 * smooth((v - 0.147) / 0.352)
    ridge = np.maximum(
        bump(u, v, arch, 0.016, 0.143, 0.519),
        bump(u, v, arch - fork, 0.324, 0.17, 0.194),
    )
    tragus = bump(u, v, -0.509, -0.17, 0.207, 0.16)
    root = bump(u, v, -0.478, 0.125 - 0.217 * u, 0.345, 0.097)
    plate = 0.030 * helix + 0.025 * ridge + 0.041 * tragus + 0.017 * root
    relief = plate - 0.029 * bowl - 0.015 * canal
    d = 0.008 + 0.044 * np.cos(theta) + facing * relief
    d += 0.018 * (1 - facing) * (1 - r**2)
    # Sweep the ear back. Its silhouette widens towards the upper rim.
    h = u * (0.127 + 0.014 * v - 0.027 * lobe) + 0.043 * v - 0.009 * lobe
    x = 0.818 + h * 0.638 + d * 0.77
    y = -0.049 + h * 0.77 - d * 0.638
    z = -0.218 + v * (0.238 + 0.005 * side) + 0.012 * u
    color = mix(rgb("df765d"), rgb("883533"), facing * (0.591 * bowl + 0.487 * canal))
    color = mix(color, rgb("fda880"), facing * (13.7 * plate + 0.41 * lobe))
    transmission = 0.25 + 0.72 * smooth((r - 0.47) * 2.04) - 0.161 * lobe
    uv = np.stack((0.433 - 0.062 * helix, transmission), axis=-1)
    shell = surface(xyz(side * x, y, z), color, M.COMPLEXION, uv=uv, closed=True)
    # Use one smooth normal per pole and discard the zero-area triangles.
    n = len(angle)
    grid = shell.vertices.reshape(len(theta), n, 12)
    for end, row in ((0, 1), (-1, -2)):
        grid[end, :, 3:6] = normalize(np.mean(grid[row, :-1, 3:6], axis=0))
    k = np.arange(len(shell.faces))
    shell.faces = shell.faces[
        ((k >= 2 * (n - 1)) | (k % 2 == 1)) & ((k < len(k) - 2 * (n - 1)) | (k % 2 == 0))
    ]
    if side > 0:
        shell.vertices[:, 3:6] *= -1
        shell.faces = shell.faces[:, [0, 2, 1]]
    return shell


@lru_cache(maxsize=1)
def details():
    parts = []
    for side in (-1, 1):
        parts.append(ear(side))
        parts.append(ball((side * 0.808, -0.115, -0.379), 0.032, "efb543", M.METAL, n=16))
    return merge(parts)


# Inertial cues in degrees at the footfalls, head turns and lift-off. A
# single cue drives opposite ears differently as the skull turns in yaw.
IMPULSES = (
    (-0.11, (0, 0, 0)),
    (0.05, (-5, -4, 3)),
    (0.24, (0, 0, 0)),
    (0.48, (4, 4, -2)),
    (0.66, (0, 0, 0)),
    (0.93, (-5, -8, 4)),
    (1.21, (-2, 8, 0)),
    (1.38, (4, 0, -3)),
    (1.71, (-7, 4, 4)),
    (1.85, (0, 0, 0)),
    (2.12, (-12, -5, 1)),
    (2.27, (2, 3, 0)),
    (2.5, (0, 0, 0)),
    (2.94, (6, -3, -1)),
    (3.17, (0, 0, 0)),
    (3.42, (-5, 4, 2)),
    (3.76, (1, -3, 0)),
    (3.97, (0, 2, 1)),
    (4.38, (5, -2, 0)),
    (4.54, (-4, 0, 0)),
    (4.97, (1, 0, 1)),
    (5.16, (0, 0, 0)),
    (5.67, (2, -1, 0)),
    (5.92, (0, 0, 0)),
    (6.14, (-11, -3, 4)),
    (6.4, (2, 8, 0)),
    (6.72, (0, -1, -2)),
    (6.92, (-4, -3, 0)),
    (7.18, (8, -5, 3)),
    (7.39, (2, 4, 0)),
    (7.51, (0, 0, 0)),
)
PENDANT = SpringTrack(*IMPULSES, frequency=3.12, damping=0.34)
FRINGE = SpringTrack(*IMPULSES, frequency=2.26, damping=0.47)


@lru_cache(maxsize=1)
def earring():
    return merge(
        [
            hoop((0, 0, -0.081), (0.067, 0.086), 0.012, "ffc64a", M.METAL, rot=(90, 0, 0), n=32),
            hoop((0, 0, -0.177), (0.021, 0.025), 0.009, "efaa29", M.METAL, rot=(90, 0, 72), n=17),
            gem((0, 0, -0.224), (0.046, 0.036, 0.073), "1fd5be"),
            ball((0, 0, -0.20), (0.032, 0.028, 0.029), "23a799", M.GEM, n=16),
        ]
    )


def pendant_frame(head, side, t):
    # Keep the pivot in the lobe but let gravity keep the pendant upright.
    # Work in head space so the final portrait scale also applies here.
    pivot = (side * 0.808, -0.115, -0.379)
    pitch, yaw, roll = PENDANT.at(t)
    axis = transform(rot=(pitch + side * yaw, roll, 0))[:3, 2]
    frame = transform(pivot, rot=(0, 0, side * 27))
    frame[:3, :3] = align((0, 0, 1), head[:3, :3].T @ axis) @ frame[:3, :3]
    return frame


def band_radius(angle):
    crown = 1.171 - 0.043 * np.sin(angle) ** 2
    return (
        crown
        - 0.041 * np.exp(-(((angle - 0.317) / 0.237) ** 2))
        - 0.057 * smooth((angle - 1.23) / 0.33)
    )


def band_center(angle):
    k = np.sin(angle) ** 2
    return 0.332 - 0.343 * k - 0.166 * k**2


def compress(points):
    # Compress the hair where it passes under the band. Work in cylindrical
    # coordinates about the forehead and roll off the pressure at its edges.
    x, y, z = points.T
    z = z - BAND_HEIGHT
    r = np.hypot(x, z)
    a = np.arctan2(x, z)
    d = np.abs(y - band_center(a))
    n = band_radius(a) - 0.015
    blend = smooth((0.279 - d) / 0.172) * smooth((1.91 - np.abs(a)) / 0.32)
    blend *= smooth((r - 0.902) / 0.107)
    dr = 0.5 * (r - n + np.hypot(r - n, 0.049))
    return points - xyz(np.sin(a), 0, np.cos(a)) * (dr * blend)[:, None]


def under_band(hair):
    x, y, z = hair.vertices[:, :3].T
    r = np.hypot(x, z - BAND_HEIGHT)
    a = np.arctan2(x, z - BAND_HEIGHT)
    middle = np.abs(y - band_center(a)) < 0.28
    active = (r > 0.90) & middle & (np.abs(a) < 1.92)
    return hair.deformed(compress, mask=active)


def headband():
    # A softly padded band with two lines of gold stitching. Fold the
    # tips inward so the ends lie under the hair behind the ears.
    a = np.linspace(-1.912, 1.941, 143)[:, None]
    fade = smooth((np.abs(a) - 1.477) / 0.461)
    axis = xyz(np.sin(a), 0, np.cos(a))
    base = axis * (band_radius(a) - 0.251 * fade)[..., None]
    base += xyz(0, band_center(a) - 0.178 * fade, BAND_HEIGHT + 0.047 * fade)
    theta = np.linspace(np.pi, -np.pi, 33)[None]
    radius = 0.048 * np.cos(theta)
    z = 0.113 * np.sin(theta)
    weave = base + axis * radius[..., None] + xyz(0, z, 0)
    color = mix(rgb("0b4f62"), rgb("17979b"), smooth(np.cos(theta)))
    parts = [surface(weave, color, M.FABRIC, closed=True)]
    for s in (-1, 1):
        wire = base + 0.033 * axis
        wire[:, :, 1] += 0.079 * s
        parts.append(tube(wire[:, 0], 0.0069, "e8ae56", M.FABRIC, n=7))
    return merge(parts)


@lru_cache(maxsize=1)
def curls():
    rng = np.random.default_rng(818)
    parts = [ball((0, 0.19, 0.26), (0.941, 0.879, 0.995), "491d22", M.HAIR, n=72)]
    colors = ("703027", "6b2725", "69221f", "913626", "85281d", "772417")

    def curl(path, width, normal=(0, -1, 0), twist=0.5, flat=0.77, *, front=False):
        i = len(parts)
        parts.append(
            lock(
                path,
                width,
                colors[i % len(colors)],
                seed=i * 31,
                normal=normal,
                twist=twist,
                strands=17 if front else 8,
                steps=41 if front else 24,
                clumps=4 if front else 3,
                flat=flat,
            )
        )

    # Spiral sections trail from the crown and curl back around the ear.
    for j in range(18):
        theta = 1.10 + (np.pi * 2 - 2.20) * j / 17
        span = rng.uniform(0.978, 1.14)
        count = 10
        t = np.linspace(0, 1, count)
        # Comb over the occipital curve before tapering in at the nape.
        back = np.clip(-np.cos(theta), 0, 1)
        phi = theta + 0.37 * (1 - t) + 0.081 * np.sin(t * 9 + j * 2)
        r = span * (0.36 + 0.619 * np.sin(t * 2.39)) + 0.039 * np.sin(t * 17 + j)
        r += 0.129 * back * np.sin(t * np.pi * 0.83)
        z = 1.145 - t**1.37 * rng.uniform(1.59, 2.013)
        # Divide the curl groups at each temple so a head turn cannot
        # drag the heavy nape locks through the ear or its pendant.
        sweep = smooth((0.617 - z) / 0.645)
        if j in (0, 16, 17):
            phi += (1 if j >= 16 else -1) * (0.193 if j in (0, 16) else 0.163) * sweep
        elif j in (1, 2, 15):
            phi += {1: 0.517, 2: 0.279, 15: -0.293}[j] * sweep
        path = xyz(r * np.sin(phi), 0.075 - r * np.cos(phi), z)
        width = rng.uniform(0.168, 0.248)
        # Comb the two temple locks back in an S instead of letting the
        # wisps meet in a point below her cheek. Keep the earring clear.
        if j in (16, 17):
            path[5:] = (
                [
                    (-0.823, -0.432, 0.377),
                    (-0.916, -0.421, 0.122),
                    (-0.888, -0.410, -0.086),
                    (-0.810, -0.431, -0.237),
                    (-0.825, -0.482, -0.333),
                ]
                if j == 16
                else [
                    (-0.681, -0.647, 0.348),
                    (-0.749, -0.621, 0.157),
                    (-0.709, -0.578, -0.072),
                    (-0.825, -0.506, -0.272),
                    (-0.908, -0.459, -0.237),
                ]
            )
            width *= 0.904 if j == 16 else 0.831
        curl(path, width, (np.sin(theta), -np.cos(theta), 0), 2.47, 0.724)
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
            front=True,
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
            front=True,
        )
    # Shorter locks tuck under the longer ones at the nape. Stagger
    # their seams and vary each tip instead of exposing the scalp.
    for i, phi in enumerate(np.linspace(-1.11, 1.11, 13)):
        v = np.linspace(0, 1, 13)
        inset = np.sin(np.pi * v)
        u = phi + 0.088 * np.sin(v * 7.6 + i * 0.67) * inset - 0.17 * v
        r = 0.854 + 0.194 * np.sin(v * 4.034) + 0.033 * np.cos(8.4 * v + i)
        z = 0.713 - v * (1.39 + 0.096 * np.sin(3.43 * i + 1.7))
        path = xyz(r * np.sin(u) * 0.953, 0.085 + r * np.cos(u), z)
        curl(path, 0.164 + 0.027 * np.sin(2.8 * i), (np.sin(phi), np.cos(phi), 0), 1.272, 0.53)
    # A softer curl in front of the ear supports the turned end of the band.
    curl(
        [
            (0.749, 0.03, 0.69),
            (0.945, -0.084, 0.49),
            (1.021, -0.242, 0.278),
            (0.934, -0.337, 0.036),
            (0.896, -0.357, -0.188),
            (0.829, -0.325, -0.314),
        ],
        0.121,
        normal=(1, 0, 0),
        twist=1.57,
        flat=0.73,
    )
    for j in range(2):
        curl(
            [
                (-0.762, -0.523, 0.512),
                (-0.839 - 0.028 * j, -0.587, 0.247),
                (-0.808 - 0.036 * j, -0.547, -0.041),
                (-0.731, -0.568, -0.212 - 0.085 * j),
                (-0.762 - 0.024 * j, -0.500, -0.405 - 0.046 * j),
                (-0.862, -0.412, -0.413 - 0.026 * j),
                (-0.877, -0.346, -0.347),
            ],
            0.062 - 0.033 * j,
            normal=(-0.77, -0.59, 0),
            twist=1.13 + 1.22 * j,
            flat=0.58,
            front=True,
        )
    parts = [under_band(merge(parts)), headband()]
    # Brass four-point compass pin.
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
    return merge(parts).place(scale=GROOM_SCALE)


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
    pitch, turn, roll = FRINGE.at(t)
    wind = 5.4 * t + phase
    v[ids, 0] += w * (0.027 * np.sin(wind) + 0.0061 * turn - 0.0048 * roll)
    v[ids, 1] += w * (0.028 * np.cos(wind) + 0.0061 * pitch)
    v[ids, 2] += w * 0.016 * np.sin(wind * 1.82)
    return Mesh(v, model.faces)


def throat(skin, pose, radius=RADIUS):
    # Reuse the lower latitude rings for the underside of the jaw and
    # the neck. Each ring is sewn to its neighbour in the same skin grid.
    # Work in head space so the upper rim includes the animated jaw drop.
    grid = skin.vertices.reshape(193, 321, 12)
    start = 27
    angle = LONGITUDE
    # Lift the back of the seam to the occiput. Keep all loops in the
    # facial chart in place for the lips and eyes.
    rows = np.arange(start, 65)[:, None]
    shift = smooth((0.55 - np.cos(angle)) / 1.53) * 13.41
    target = rows + smooth((65 - rows) / (65 - start)) * shift
    ix = target.astype(int)
    cols = np.flatnonzero(shift > 0)
    ix = ix[:, cols]
    moved = mix(grid[ix, cols, :11], grid[ix + 1, cols, :11], target[:, cols] - ix)
    moved[..., 3:6] = normalize(moved[..., 3:6])
    grid[start:65, cols, :11] = moved
    rim = grid[start, :, :3].astype(float)
    head = pose.matrix("head")
    neck = pose.matrix("chest")
    neck[:3, 3] = pose.point("neck")
    frame = head[:3, :3].T @ neck[:3, :3]
    origin = (neck[:3, 3] - head[:3, 3]) @ head[:3, :3] / radius
    # The chin faces forward of the throat. Reparameterize each meridian
    # so the back of the jaw can open wider as it runs into the nape.
    a = angle - 0.183 * np.sin(angle)
    s, c = np.sin(a), np.cos(a)
    up = np.linspace(0, 1, start + 1)[:, None]
    front = np.maximum(0, np.cos(angle)) ** 1.11
    back = smooth(-np.cos(angle))
    # Keep the lowest rings below the collar. Use the actual neck frame
    # for the broad base and the head frame for the tangent of the jaw.
    base = xyz(0.082 * s, -0.067 * c - 0.01, -0.089)
    column = xyz(0.052 * s, -0.054 * c + 0.004, -0.025)
    base = base @ frame.T / radius + origin
    column = column @ frame.T / radius + origin
    tangent = normalize(rim - grid[start + 1, :, :3])
    jaw = rim + tangent * (0.171 + front * 0.139 - back * 0.091)[:, None]
    # Guide the submental curve inward before it turns down into the neck.
    under = rim + xyz(
        -0.113 * s, 0.124 + 0.21 * front - 0.192 * back, -0.091 - 0.184 * front + 0.027 * back
    )
    arch = column + (0.593 - 0.157 * front - 0.405 * back)[:, None] * frame[:, 2]
    arch += xyz(-0.044 * s, 0.047 * c, 0.027 * front)
    under = mix(under, 0.532 * arch + 0.468 * jaw, back * 0.882)
    # A quintic Bézier patch from the collar to the deformed chin.
    stations = np.stack((base, column, arch, under, jaw, rim))
    k = np.arange(6)
    weights = np.array([1, 5, 10, 10, 5, 1]) * up**k * (1 - up) ** (5 - k)
    p = (weights @ stations.reshape(6, -1)).reshape(len(up), len(a), 3)
    # A shallow pair of cords connects the collar to the jaw under the ear.
    cord = np.exp(-(((np.abs(a) - 0.632 - up * 1.811) / 0.183) ** 2))
    fullness = (0.012 * cord + 0.004 * np.exp(-((a / 0.35) ** 2))) * np.sin(np.pi * up) ** 2
    p += (xyz(s, -c, 0) @ frame.T) * fullness[..., None]
    gradient = mix(rgb("a95c45"), rgb("cc7654"), smooth(up / 0.43))
    shade = 1 - (0.274 * front + 0.125) * np.exp(-(((up - 0.581) / 0.183) ** 2))
    # Fade fine pigment across the last rows only. Pulling individual
    # freckles down the whole throat leaves vertical bands under the chin.
    edge = grid[start, :, 6:11]
    soft = sum(np.roll(edge, k, axis=0) for k in range(-5, 6)) / 11
    soft[[0, -1]] = 0.5 * (soft[0] + soft[-1])
    blend = mix(soft, edge, smooth((up - 0.916) / 0.084))
    dye = mix(gradient * shade[..., None], blend[..., :3], smooth((up - 0.50) / 0.49))
    uv = mix(np.array([0.465, 0]), blend[..., 3:5], smooth(up))
    skin_patch = surface(p, dye, M.COMPLEXION, uv=uv, closed=True).vertices.reshape(*p.shape[:2], 12)
    skin_patch[-1, :, 3:6] = normalize(skin_patch[-1, :, 3:6] + grid[start, :, 3:6])
    grid[: start + 1] = skin_patch


def chin_profile(points):
    """Round Mira's jaw in head space after the lower lip and throat are fitted."""
    x, y, z = points.T
    # Roll from the cheeks around the lower jaw. Fade before the neck
    # turns down towards the collar. Preserve the upper lip and the ears.
    front = smooth((-y - 0.294) / 0.512)
    blend = front * smooth((z + 1.37) / 0.286)
    jaw = smooth((-z - 0.545) / 0.414) * blend
    side = x * x
    flank = np.exp(-side / 0.169)
    center = np.exp(-side / 0.097)
    x1 = x * (1 + 0.271 * flank * jaw)
    y1 = y + jaw * (0.062 * center - 0.148 * side * flank)
    z1 = z + jaw * 0.071 * (0.672 + 0.328 * flank)
    return xyz(x1, y1, z1)


def jawline(mesh):
    # Apply one map on both sides of the stitched chin and lip boundaries.
    # Work in small blocks so the normal transport stays in cache.
    _, y, z = mesh.vertices[:, :3].T
    active = (z < -0.544) & (y < -0.293) & (z > -1.371)
    return mesh.deformed(chin_profile, mask=active, chunk_size=8192)


def portrait(pose, expression, t, constriction=0):
    head = pose.matrix("head")
    skin = shapes().deform(
        smile=max(0, expression.smile), open=expression.mouth.opening * (1 - expression.mouth.seal)
    )
    facial_motion(skin, expression)
    throat(skin, pose)
    parts = [
        skin,
        mouth(skin, expression),
    ]
    for side, sign in ((-1, "R"), (1, "L")):
        parts.append(earring().moved(pendant_frame(head, side, t)))
        direction = head[:3, :3].T @ -pose.matrix("eye." + sign)[:3, 1]
        blink = expression.blink_left if side == 1 else expression.blink_right
        raised = expression.brows + side * expression.asymmetry * 0.5
        parts.append(
            eye(
                skin,
                side,
                direction[[0, 2]],
                blink,
                raised,
                expression.smile,
                constriction,
                furrow=expression.furrow,
                squint=expression.squint,
                bias=0.77,
            )
        )
    shaped = jawline(merge(parts))
    head[:3, :3] *= RADIUS
    return merge([shaped, details(), sway(t)]).moved(head)
