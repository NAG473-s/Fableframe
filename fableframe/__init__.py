# SPDX-License-Identifier: Apache-2.0
"""Fableframe — a small, headless studio for character animation."""

from .biped import Anatomy, human_skeleton
from .exposure import Exposure, StackedViews
from .geometry import Material, Mesh, merge
from .renderer import Camera, Lighting, develop, render
from .skeleton import Joint, Pose, Skeleton, Skin

__all__ = [
    "Anatomy",
    "Camera",
    "Exposure",
    "Joint",
    "Lighting",
    "Material",
    "Mesh",
    "Pose",
    "Skeleton",
    "Skin",
    "StackedViews",
    "develop",
    "human_skeleton",
    "merge",
    "render",
]
