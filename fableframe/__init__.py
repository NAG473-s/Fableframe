"""Fableframe — a small, headless studio for character animation."""

from .geometry import Material, Mesh, merge
from .renderer import Camera, Lighting, render

__all__ = ["Camera", "Lighting", "Material", "Mesh", "merge", "render"]
