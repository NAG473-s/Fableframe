# SPDX-License-Identifier: Apache-2.0
"""Retargeting keeps a performance separate from an actor's proportions."""

import unittest

import numpy as np

from fableframe import Joint, Skeleton, fingers, human_skeleton
from fableframe.geometry import ball


class RetargetTests(unittest.TestCase):
    def setUp(self):
        self.short = human_skeleton(height=1.5)
        self.tall = human_skeleton(height=1.95)

    def test_inherit_motion_on_a_different_stride(self):
        pose = self.short.pose((0.2, 0.3, 0.4), (0, 3, 40))
        pose.turn("elbow.R", (-47, 3, 16))
        fingers(pose, "R", 0.7, curls={"thumb": 0.45})
        start = pose.world.copy()
        for scale in [0, 1, 1.3]:
            new = pose.retarget(self.tall, travel=scale)
            np.testing.assert_allclose(new.local[1:, :3, 3], self.tall.offset[1:])
            np.testing.assert_array_equal(new.world[:, :3, :3], pose.world[:, :3, :3])
            np.testing.assert_allclose(
                new.point("root") - self.tall.bind[0], scale * np.array([0.2, 0.3, 0.4])
            )
            new.turn("elbow.R", (10, 0, 1))
            np.testing.assert_array_equal(pose.world, start)
        result = pose.retarget(self.tall, travel=1.3)
        np.testing.assert_allclose(result.world[:, :3, 3], start[:, :3, 3] * 1.3, atol=1e-7)

    def test_different_parent_chains_and_root_offsets(self):
        src = Skeleton(
            [
                Joint("hip", None, (1, 0, 0.9)),
                Joint("chest", "hip", (1, 0, 1.13)),
                Joint("neck", "chest", (1, 0, 1.31)),
                Joint("head", "neck", (1, 0, 1.45)),
            ]
        )
        dst = Skeleton(
            [
                Joint("hip", None, (0, 0, 1)),
                Joint("spine", "hip", (0, 0, 1.1)),
                Joint("chest", "spine", (0, 0, 1.25)),
                Joint("head", "chest", (0, 0, 1.54)),
                Joint("ear", "head", (0.08, 0, 1.54)),
            ]
        )
        small = src.pose((0, -0.5, 0)).turn_many(
            {"hip": (-1, 5, 85), "chest": (2, 27, -10), "neck": (-22, -9, -15), "head": (13, 0, 18)}
        )
        tall = small.retarget(dst, travel=2)
        np.testing.assert_allclose(tall.point("hip"), [0, -1, 1])
        for name in ("hip", "chest", "head"):
            np.testing.assert_allclose(tall.matrix(name)[:3, :3], small.matrix(name)[:3, :3], atol=1e-6)
        for name in ("ear", "spine"):
            np.testing.assert_array_equal(tall.local[dst.index[name], :3, :3], np.eye(3))
        np.testing.assert_allclose(tall.point("ear"), tall.point("head", (0.08, 0, 0)))
        back = tall.retarget(src, travel=0.5)
        np.testing.assert_allclose(back.point("hip"), small.point("hip"))
        np.testing.assert_allclose(back.matrix("head")[:3, :3], small.matrix("head")[:3, :3], atol=1e-6)

    def test_refit_skin_with_sparse_and_mixed_influences(self):
        mesh = ball((0, 0, 1.2), 0.22, "fafafa", n=14)
        original = mesh.vertices.copy()
        w = np.zeros(len(original), np.float32)
        w[[1, 4, 27, -1]] = 0.125, 0.77, 1.0, 0.25
        skin = self.short.skin(mesh, {"chest": 1 - w, "head": w})
        fitted = skin.refit(self.tall)
        self.assertIs(fitted.skeleton, self.tall)
        np.testing.assert_array_equal(fitted.mesh.faces, mesh.faces)
        np.testing.assert_array_equal(fitted.mesh.vertices[:, 3:], original[:, 3:])
        delta = self.tall.bind - self.short.bind
        h, c = (delta[self.short.index[n]] for n in ("head", "chest"))
        points = original[:, :3] + c + w[:, None] * (h - c)
        np.testing.assert_allclose(fitted.deform(self.tall.pose()).vertices[:, :3], points, atol=2e-7)
        regular = self.short.pose().turn("head", (5, 17, -4))
        scaled = skin.refit(self.tall, scale=1.3).deform(regular.retarget(self.tall))
        np.testing.assert_allclose(
            scaled.vertices[:, :3], skin.deform(regular).vertices[:, :3] * 1.3, atol=3e-7
        )
        fitted.mesh.vertices[:] = 0
        fitted.influences[0][-1][:] = 0
        np.testing.assert_array_equal(mesh.vertices, original)
        np.testing.assert_allclose(
            skin.deform(self.short.pose()).vertices[:, :3], original[:, :3], atol=1e-7
        )

    def test_missing_anchors_and_unusable_scales(self):
        other = Skeleton([Joint("different", None, (0, 0, 0))])
        pose = self.tall.pose()
        skin = self.short.skin(ball((0, 0, 0), 0.22, "abcdef", n=6), {"neck": 1.0})
        for bad in (None, "skeleton"):
            with self.assertRaises(TypeError):
                pose.retarget(bad)
            with self.assertRaises(TypeError):
                skin.refit(bad)
        with self.assertRaisesRegex(ValueError, "root"):
            pose.retarget(other)
        with self.assertRaisesRegex(ValueError, "neck"):
            skin.refit(other)
        for bad in (-1, np.inf, np.nan, []):
            with self.assertRaises(ValueError):
                pose.retarget(self.short, travel=bad)
            with self.assertRaises(ValueError):
                skin.refit(self.short, scale=bad)
        with self.assertRaises(ValueError):
            skin.refit(self.short, scale=0)
