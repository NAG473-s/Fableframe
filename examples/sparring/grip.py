# SPDX-License-Identifier: LicenseRef-Fableframe-Production
"""Palm placement for the practice weapons."""

import numpy as np

from fableframe.skeleton import align, unit


def local(stage, xyz):
    return np.linalg.solve(stage[:3, :3], xyz - stage[:3, 3])


def grip(actor, sign, center, axes, pole, *, lock=0, anchor=None):
    """Orient the knuckles along the handle and let the palm turn about it.

    Work from the hilt back down the forearm. The palm adds a short third
    link in the chain. Estimate the virtual length from elbow to hilt, then
    refine it with the hand in place. Lock the tool during impact.
    """
    pose, body = actor.pose, actor.body
    chain = tuple(j + "." + sign for j in ("shoulder", "elbow", "wrist"))
    side = -1 if sign == "R" else 1
    shoulder = pose.point(chain[0])
    goal = center - shoulder
    ray = unit(goal)
    bend = np.subtract(pole, shoulder)
    bend = unit(bend - ray * (bend @ ray))
    upper = body.upper_arm
    lower = body.forearm
    palm = np.array([0, -0.24, -0.772]) * body.palm
    length = lower + np.linalg.norm(palm)
    shaft = unit(axes[:, 2])
    for _ in range(6):
        distance = min(np.linalg.norm(goal), upper + length - 0.00006)
        along = (distance**2 + upper**2 - length**2) / (2 * distance)
        elbow = ray * along + bend * np.sqrt(max(0, upper**2 - along**2))
        toward = unit(distance * ray - elbow)
        # A handle lying along the forearm would force the wrist sideways.
        # Let the weapon swing out of that alignment between impacts.
        dot = shaft @ toward
        sine = 0.18 * np.tanh(dot / 0.18) * (1 - lock) + dot * lock
        normal = unit(shaft - dot * toward)
        axis = toward * sine + normal * np.sqrt(max(0, 1 - sine * sine))
        x = side * axis
        z = -unit(toward - sine * axis)
        hand = np.column_stack([x, np.cross(z, x), z])
        shift = hand @ palm
        forward = shift @ toward
        length = forward + np.sqrt(lower**2 - shift @ shift + forward**2)
    tool = align(shaft, axis) @ axes
    if anchor is None:
        anchor = np.zeros(3)
    offset = palm + hand.T @ tool @ anchor
    target = center + axes @ anchor
    pose.reach_offset(*chain, target, shoulder + elbow, offset, axes=hand)
    result = np.eye(4)
    result[:3, :3] = tool
    result[:3, 3] = pose.point(chain[-1], palm)
    return result
