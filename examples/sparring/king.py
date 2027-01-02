# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Mallow in close-up. The inset eyes, skin and shorter practice hammer."""

from functools import lru_cache

import numpy as np

from examples.firefly.portrait import pupil_uv
from examples.test663.actors import KING
from examples.test663.cast import facial_skin, regalia
from examples.test663.faces import portrait, sculpt
from examples.test663.features import FacePose, blend, brow, bump, mouth, ramp
from examples.test663.hair import beard
from examples.test663.props import maul
from examples.test663.wardrobe import outfit
from fableframe import Material as M
from fableframe.geometry import merge, normalize, rgb, surface, transform, tube, xyz


@lru_cache
def practice_hammer():
    """Shorten the pommel behind the fist. Leave the palm and face untouched."""

    def shape(q):
        result = q.copy()
        z = q[:, 2]
        result[:, 2] = z + np.maximum(0, -0.133 - z) * 0.831
        return result

    hammer = maul()
    return hammer.deformed(shape, mask=hammer.vertices[:, 2] < -0.132)


def eye(rig, side, rim, *, pupil=0):
    """Match corresponding upper and lower lid points, even mid-blink."""
    axes = rig.axes("eye", side)
    gaze = -axes[:, 1]
    wink = np.clip(-rig.angle("lidTop", side) / 57, 0, 1)
    lower = np.clip(rig.angle("lidBottom", side) / 27, 0, 1)
    mood = rig.mood
    # Keep the seam at the outer corner. The old socket has 162 intervals
    # around its boundary, with the original start in the lower left.
    n = len(rim.u) - 1
    start = np.argmin(rim.u)
    order = (np.arange(n + 1) + start) % n
    theta = np.linspace(0, 2 * np.pi, n + 1)
    arc = np.abs(np.sin(theta)) ** 1.26
    arc[[0, n // 2, n]] = 0
    # Winding around the socket starts with the lower lid.
    u = -np.cos(theta) * side
    top = theta > np.pi
    x = side * (0.381 + u * 0.244)
    z0 = 0.005 + 0.036 * mood
    line = z0 + (0.047 - 0.041 * mood) * u + 0.072 * gaze[2]
    seam = line - 0.028 * (1 - u * u)
    if wink > 0.9994:
        wink = lower = 1
    high = line + (0.143 + 0.022 * mood + 0.026 * gaze[2]) * (1 - 0.124 * u) * arc
    low = line - (0.116 - 0.017 * mood) * arc
    z = seam + np.where(top, (high - seam) * (1 - wink), (low - seam) * (1 - lower))

    def dome(x, z):
        dx = x - side * 0.381
        dz = z - z0
        return -0.938 + side * 0.399 * dx + 1.516 * dx**2 + 1.598 * dz**2

    y = dome(x, z)
    parts = []
    if wink < 1:
        middle = n // 2
        t = np.linspace(0, 1, 39)[:, None]
        xx = np.broadcast_to(x[: middle + 1], (len(t), middle + 1))
        zz = z[: middle + 1] + t * (z[middle:][::-1] - z[: middle + 1])
        yy = dome(xx, zz)
        offset = gaze[[0, 2]] * (0.218, 0.208)
        d = xyz(xx - 0.381 * side - offset[0], 0 * xx, zz - z0 - 0.009 - offset[1])[..., (0, 2)]
        uv = (d + 0.533 * (d @ gaze[[0, 2]])[..., None] * gaze[[0, 2]]) / (0.148, 0.151)
        r2 = np.sum(uv**2, axis=-1)
        slope = uv * (0.839 + 0.091 * r2)[..., None]
        normals = normalize(xyz(slope[..., 0], -1, slope[..., 1]) @ axes.T)
        uv = pupil_uv(uv, np.sqrt(r2), pupil)
        cap = surface(xyz(xx, yy, zz), "cb6614", M.CORNEA, uv=uv, normals=normals)
        columns = np.arange(len(cap.faces)) % (2 * middle)
        cap.faces = cap.faces[(columns != 0) & (columns != 2 * middle - 1)]
        parts.append(cap)

    # Roll the skin over the eyeball, easing into the existing rim.
    k = np.linspace(0, 1, 21)[:, None]
    extension = 0.031 * u**3
    x1 = x + side * extension
    z1 = (
        z
        + (0.047 - 0.041 * mood + 0.056 * u * wink + 0.0015 * side) * extension / 0.244
        - np.sin(theta) * np.where(top, 0.061 + 0.063 * wink, 0.061)
    )
    y1 = -sculpt(x1, z1) - 0.005
    ridge = 1 - u**4
    crease = np.exp(-(((k - 0.68) / 0.123) ** 2)) * top * ridge
    px = x + k * (x1 - x)
    py = (
        y
        - 0.004
        + (y1 - y + 0.004) * ramp(0, 1, k)
        - 0.027 * ridge * np.sin(np.pi * k)
        + 0.006 * crease
    )
    pz = z + k * (z1 - z)
    tone = blend(rgb("884391"), rgb("bf5391"), np.where(top, 0.136, 0.589))
    color = blend(rgb("5a2468"), tone, ramp(0, 0.347, k)) * (1 - 0.457 * crease)[..., None]
    # The boundary object stays in the original order for the next frame.
    inverse = np.argsort(order[:-1])
    inverse = np.r_[inverse, inverse[0]]
    lid = surface(xyz(px, py, pz), color, M.SKIN, closed=True)
    lid.vertices[:, 3:6] *= -1
    bridge = rim.close(
        x1[inverse],
        z1[inverse],
        -y1[inverse],
        color[-1, inverse],
        sculpt,
        vertical=-np.sin(theta[inverse]),
    )
    border = bridge.vertices[:n]
    edge = lid.vertices[-n - 1 : -1]
    normals = normalize(edge[:, 3:6] + border[order[:-1], 3:6])
    edge[:, 3:6] = normals
    lid.vertices[-1, 3:6] = normals[0]
    border[order[:-1], 3:6] = normals
    bridge.vertices[n, 3:6] = border[0, 3:6]
    parts.extend([lid, bridge])
    for upper in (True, False):
        ring = slice(n // 2, None) if upper else slice(None, n // 2 + 1)
        thickness = 0.002 + arc[ring] * (0.014 if upper else 0.0033)
        path = xyz(x[ring], y[ring] - 0.006, z[ring] + (0.001 if upper else -0.003))
        parts.append(tube(path, thickness, "281133" if upper else "822e68", M.SKIN, n=9))
    return parts


def expression(actor, *, pupil=0):
    rig = FacePose(actor)
    skull, left, right, lips = portrait()
    parts = [skull, *mouth(rig, lips, sculpt)]
    for side, rim in [(-1, left), (1, right)]:
        parts += eye(rig, side, rim, pupil=pupil)
        parts += brow(side, rig, sculpt)
    mask = merge(parts)
    head = facial_skin(actor, mask)
    skin = mask.vertices[:, 11] == M.SKIN
    x, y, z = mask.vertices[skin, :3].T
    front = ramp(-0.2, -0.668, y)
    cheeks = bump(abs(x), z, 0.519, -0.279, 0.221, 0.172)
    nose = bump(x, z, 0, -0.232, 0.178, 0.119)
    wet = bump(x, z, 0, -0.467, 0.433, 0.112)
    gloss = 0.432 - (0.128 * nose + 0.051 * cheeks + 0.08 * wet) * front
    head.vertices[skin, 11] = M.COMPLEXION
    head.vertices[skin, 9] = gloss
    head.vertices[skin, 10] = 0.105 + 0.106 * front
    head.vertices[skin, 6:9] *= 1 + (0.067 * cheeks * front * actor.action.mood)[:, None] * [
        1,
        -0.69,
        -0.41,
    ]
    return head


def royal(actor, *, pupil=0):
    horns, ears, crown = regalia()
    p = actor.pose
    bind = transform(KING.bind[KING.index["head"]], scale=actor.body.head_radius)
    return merge(
        [
            practice_hammer().moved(actor.weapon),
            outfit(actor),
            horns.moved(actor.head),
            ears["R"].deform(p),
            ears["L"].deform(p),
            crown.moved(p.deform_matrix("crown") @ bind),
            *(chunk.deform(p) for chunk in beard()),
            expression(actor, pupil=pupil),
        ]
    )
