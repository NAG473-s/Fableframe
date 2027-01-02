# SPDX-License-Identifier: Apache-2.0
"""Fableframe — a small, headless studio for character animation."""

from .biped import Anatomy, human_skeleton
from .camera import CameraTrack, orbit, project, pull_focus, unproject
from .edit import FrameRange, Shot, Timeline
from .exposure import Exposure, StackedViews
from .geometry import Material, Mesh, merge
from .renderer import Camera, Lighting, develop, render
from .skeleton import Joint, Pose, Skeleton, Skin
from .walk import Foot, Walk

__all__ = [
    "Anatomy",
    "Camera",
    "CameraTrack",
    "Exposure",
    "Foot",
    "FrameRange",
    "Joint",
    "Lighting",
    "Material",
    "Mesh",
    "Pose",
    "Shot",
    "Skeleton",
    "Skin",
    "StackedViews",
    "Timeline",
    "Walk",
    "develop",
    "human_skeleton",
    "merge",
    "orbit",
    "project",
    "pull_focus",
    "render",
    "unproject",
]
