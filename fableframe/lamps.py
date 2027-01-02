# SPDX-License-Identifier: Apache-2.0
"""Scene-linear point and spot lamps. Distances are in metres."""

from dataclasses import dataclass
from math import cos, hypot, isfinite, radians

Vec = tuple[float, float, float]
MAX_LAMPS = 8


def blackbody(kelvin, power=1):
    """Approximate the Planckian locus in linear sRGB, scaling the peak channel.

    Use the polynomial approximation of CIE xy chromaticity for 1667 K to
    25000 K. Negative components outside the sRGB triangle are clipped.
    """
    if not 1667 <= kelvin <= 25000 or not isfinite(power) or power < 0:
        raise ValueError("Use 1667 to 25000 K and non-negative finite power")
    k = 1000 / kelvin
    if kelvin <= 4000:
        x = -0.2661239 * k**3 - 0.2343580 * k**2 + 0.8776956 * k + 0.179910
    else:
        x = -3.0258469 * k**3 + 2.1070379 * k**2 + 0.2226347 * k + 0.240390
    if kelvin <= 2222:
        y = -1.1063814 * x**3 - 1.34811020 * x**2 + 2.18555832 * x - 0.20219683
    elif kelvin <= 4000:
        y = -0.9549476 * x**3 - 1.37418593 * x**2 + 2.09137015 * x - 0.16748867
    else:
        y = 3.0817580 * x**3 - 5.87338670 * x**2 + 3.75112997 * x - 0.37001483
    z = 1 - x - y
    rgb = (
        3.2406 * x - 1.5372 * y - 0.4986 * z,
        -0.9689 * x + 1.8758 * y + 0.0415 * z,
        0.0557 * x - 0.2040 * y + 1.0570 * z,
    )
    return tuple(power * (max(c, 0) / max(rgb)) for c in rgb)


def _vector(v):
    result = tuple(float(i) for i in v)
    if len(result) != 3 or not all(isfinite(x) and abs(x) <= 1e9 for x in result):
        raise ValueError("Lamp vectors require three finite components in range")
    return result


@dataclass(frozen=True)
class Lamp:
    """A local emitter with an optional spotlight target and ray-traced penumbra.

    Colour is linear RGB intensity. Beam is the full outer angle in degrees
    and feather the fraction of the half angle dedicated to falloff. Reach
    limits the illuminated volume. Set shadow_rays to zero for a cheap fill.
    """

    position: Vec
    color: Vec
    radius: float = 0.05
    reach: float = 4
    target: Vec | None = None
    beam: float = 54
    feather: float = 0.34
    shadow_rays: int = 0

    def __post_init__(self):
        for name in ("position", "color", "target"):
            if name == "target" and self.target is None:
                continue
            object.__setattr__(self, name, _vector(getattr(self, name)))
        if (
            min(self.color) < 0
            or not 1e-5 <= self.radius <= self.reach <= 1e6
            or not 0.1 <= self.beam < 180
            or not 0 <= self.feather <= 1
            or type(self.shadow_rays) is not int
            or not 0 <= self.shadow_rays <= 16
        ):
            raise ValueError("Invalid lamp colour, radius, reach, cone or shadow count")
        if self.target is not None and self.target == self.position:
            raise ValueError("Aim the spotlight away from its position")

    def parameters(self):
        axis = (0, 0, 0)
        outer = inner = -2
        if self.target is not None:
            v = tuple(b - a for a, b in zip(self.position, self.target, strict=True))
            norm = hypot(*v)
            axis = tuple(x / norm for x in v)
            outer = cos(radians(self.beam / 2))
            inner = cos(radians((1 - self.feather) * self.beam / 2))
        return (*self.position, *self.color, *axis, self.radius, 1 / self.reach**2, outer, inner)
