# SPDX-License-Identifier: Apache-2.0
"""Compile and call the software rasterizer. All lighting is in linear RGB."""

import hashlib
import math
import os
import platform
import subprocess
import tempfile
from ctypes import CDLL, POINTER, Structure, byref, c_double, c_float, c_int, c_void_p
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from .lamps import MAX_LAMPS, Lamp

NATIVE = Path(__file__).parent / "native"
Vec = tuple[float, float, float]


class _Local(Structure):
    _fields_ = [("values", c_float * 13), ("shadow_rays", c_int)]


class _Settings(Structure):
    _fields_ = [
        ("values", c_float * 48),
        ("output", c_int * 6),
        ("lamp_count", c_int),
        ("lamps", _Local * MAX_LAMPS),
    ]


@lru_cache(maxsize=1)
def _load():
    # A packaged worker has no compiler or writable application directory.
    # Only use a library bundled alongside this trusted Python package.
    bundled = NATIVE / "renderer.so"
    if bundled.is_file():
        return _bind(bundled)
    compiler = os.environ.get("CXX", "g++")
    flags = [
        "-std=c++17",
        "-fPIC",
        "-shared",
        "-O3",
        "-fopenmp",
        "-ffp-contract=off",
        "-fno-math-errno",
        "-fno-trapping-math",
    ]
    if os.environ.get("FABLEFRAME_PORTABLE") == "1":
        flags.append("-DFABLEFRAME_SCALAR")
    elif platform.machine().lower() in {"x86_64", "amd64"}:
        flags.append("-march=native")

    sources = [NATIVE / "engine.cpp", *sorted(NATIVE.glob("*.hpp"))]
    # Include the target instruction set in the filename. A shared cache
    # can then move between machines without running an incompatible binary.
    try:
        macros = subprocess.run(
            [compiler, *flags, "-dM", "-E", "-x", "c++", "-"],
            input=b"",
            stdout=subprocess.PIPE,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError) as err:
        raise RuntimeError("The CPU renderer needs a C++17 compiler with OpenMP") from err
    key = hashlib.sha256(str((compiler, flags)).encode() + macros)
    for source in sources:
        key.update(source.read_bytes())
    cache = NATIVE.parents[1] / ".cache"
    cache.mkdir(exist_ok=True)
    lib = cache / f"renderer-{key.hexdigest()[:16]}.so"
    if not lib.exists():
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            out = Path(tmp) / lib.name
            subprocess.run([compiler, *flags, str(sources[0]), "-o", str(out)], check=True)
            out.replace(lib)
    return _bind(lib)


def _bind(lib):
    compiled = CDLL(str(lib))
    fn = compiled.render_frame
    fn.argtypes = [POINTER(_Settings), c_void_p, c_int, c_void_p, c_int, c_void_p]
    fn.restype = c_int
    compiled.render_hold.argtypes = [*fn.argtypes, c_void_p, c_int]
    compiled.render_hold.restype = c_int
    compiled.surface_contact.argtypes = [c_void_p, c_void_p, c_int] * 2 + [c_void_p]
    compiled.surface_contact.restype = c_int
    compiled.surface_pins.argtypes = [
        c_void_p,
        c_void_p,
        c_int,
        c_void_p,
        c_void_p,
        c_double,
        c_int,
        c_void_p,
        c_void_p,
    ]
    compiled.surface_pins.restype = c_int
    compiled.ribbon_motion.argtypes = [
        c_void_p,
        c_int,
        c_int,
        c_double,
        c_double,
        c_double,
        c_double,
        c_int,
        c_void_p,
    ]
    compiled.ribbon_motion.restype = c_int
    compiled.ribbon_contact.argtypes = [*compiled.ribbon_motion.argtypes, c_void_p, c_int]
    compiled.ribbon_contact.restype = c_int
    finish = compiled.develop_film
    finish.argtypes = [c_void_p, c_void_p, c_int]
    finish.restype = None
    return compiled


def develop(pixels):
    """Apply the same tone curve after exposure integration across the shutter."""
    linear = np.ascontiguousarray(pixels, dtype=np.float32)
    if (
        linear.ndim != 3
        or linear.shape[2] != 3
        or not 1 <= linear.size <= 108000000
        or not np.isfinite(linear).all()
    ):
        raise ValueError("Expected finite linear RGB")
    h, w, _ = linear.shape
    out = np.empty_like(linear, dtype=np.uint8)
    _load().develop_film(linear.ctypes.data, out.ctypes.data, w * h)
    return Image.fromarray(out)


def unit(v):
    length = math.hypot(*v)
    if not length:
        raise ValueError("Direction cannot be zero")
    return tuple(x / length for x in v)


@dataclass
class Camera:
    eye: Vec = (0, -4, 1)
    target: Vec = (0, 0, 1)
    lens: float = 50
    focus: float | None = None
    fstop: float = 2.8
    roll: float = 0


@dataclass
class Lighting:
    key: Vec = (-0.65, -0.8, 0.75)
    sun: Vec = (0.75, 0.65, 0.56)
    sky: Vec = (0.11, 0.26, 0.64)
    haze: Vec = (0.64, 0.38, 0.56)
    key_color: Vec = (1.45, 1.15, 0.95)
    sun_color: Vec = (2.65, 1.16, 0.55)
    exposure: float = 0.85
    fog: float = 0.045
    bloom: float = 0.34
    ambient: float = 1.0
    # Apparent source radii are tangents of the half angle. Distances use metres.
    key_radius: float = 0.235
    sun_radius: float = 0.029
    subsurface: float = 0.008
    point: Vec = (0, 0, 0)
    point_color: Vec = (0, 0, 0)
    point_radius: float = 0.20
    mist: float = 0.0
    vignette: float = 0.175
    clouds: float = 0.0
    bounce: float = 1.0
    lamps: tuple[Lamp, ...] = ()


def render(
    mesh,
    camera: Camera,
    lighting: Lighting,
    size=(720, 1280),
    ss=1,
    quality=True,
    *,
    indirect=0,
    jitter=(0, 0),
    linear=False,
):
    """Render an sRGB image or an exposed linear float32 frame for shutter integration."""
    return _render(mesh, camera, lighting, size, ss, quality, indirect, jitter, linear)


def _hold(mesh, camera, lighting, size, ss, quality, indirect, offsets):
    """Sum samples from one frozen pose, in the order of the pixel pattern."""
    pattern = np.ascontiguousarray(offsets, dtype=np.float32)
    if (
        pattern.ndim != 2
        or pattern.shape[1] != 2
        or not 1 <= len(pattern) <= 256
        or not np.isfinite(pattern).all()
        or np.max(np.abs(pattern)) > 0.5
    ):
        raise ValueError("Invalid spatial sample offsets")
    return _render(mesh, camera, lighting, size, ss, quality, indirect, (0, 0), True, pattern)


def _render(mesh, camera, lighting, size, ss, quality, indirect, jitter, linear, offsets=None):
    w, h = size
    if not all(isinstance(v, (int, np.integer)) for v in (w, h, ss, indirect)):
        raise ValueError("Frame dimensions and sample counts must be integers")
    w, h, ss, indirect = map(int, (w, h, ss, indirect))
    c = camera
    distance = math.dist(c.eye, c.target)
    focus = distance if c.focus is None else c.focus
    params = [
        *c.eye,
        *c.target,
        *unit(lighting.key),
        *unit(lighting.sun),
        *lighting.sky,
        *lighting.haze,
        *lighting.key_color,
        *lighting.sun_color,
        c.lens,
        focus,
        c.fstop,
        lighting.exposure,
        lighting.fog,
        lighting.bloom,
        math.radians(c.roll),
        lighting.ambient,
        lighting.key_radius,
        lighting.sun_radius,
        lighting.subsurface,
        *lighting.point,
        *lighting.point_color,
        lighting.point_radius,
        lighting.mist,
        lighting.vignette,
        lighting.clouds,
        lighting.bounce,
        *jitter,
    ]
    if (
        len(params) != 48
        or not all(map(math.isfinite, params))
        or min(distance, c.lens, c.fstop, focus, lighting.point_radius) <= 0
        or min(
            lighting.key_radius,
            lighting.sun_radius,
            lighting.subsurface,
            lighting.exposure,
            lighting.fog,
            lighting.bloom,
            lighting.ambient,
            lighting.mist,
            lighting.bounce,
            lighting.vignette,
        )
        < 0
        or not 0 <= lighting.clouds <= 1
        or max(map(abs, jitter)) > 0.5
        or not 0 <= indirect <= 128
    ):
        raise ValueError("Invalid camera or light configuration")
    if min(w, h, ss) < 1 or w * h * ss * ss > 36_000_000:
        raise ValueError("Frame must contain 1 to 36 million samples")
    cfg = _Settings((c_float * 48)(*params), (c_int * 6)(w, h, ss, int(quality), indirect, int(linear)))
    if not isinstance(lighting.lamps, tuple) or len(lighting.lamps) > MAX_LAMPS:
        raise ValueError(f"Provide a tuple of up to {MAX_LAMPS} local lights")
    for lamp in lighting.lamps:
        if not isinstance(lamp, Lamp):
            raise ValueError("Expected Lamp objects")
        if any(lamp.color):
            cfg.lamps[cfg.lamp_count] = _Local((c_float * 13)(*lamp.parameters()), lamp.shadow_rays)
            cfg.lamp_count += 1
    v = np.ascontiguousarray(mesh.vertices, dtype=np.float32)
    src = np.asarray(mesh.faces)
    if src.size and (src.dtype.kind not in "iu" or src.max() >= len(v) or src.min() < 0):
        raise ValueError("Invalid triangle indices")
    f = np.ascontiguousarray(src, dtype=np.int32)
    if v.ndim != 2 or v.shape[1] != 12 or f.ndim != 2 or f.shape[1] != 3:
        raise ValueError("Expected 12 floats per vertex and triangle indices")
    if not np.isfinite(v).all():
        raise ValueError("Invalid triangle mesh")
    pixels = np.empty((h, w, 3), dtype=np.float32 if linear else np.uint8)
    args = byref(cfg), v.ctypes.data, len(v), f.ctypes.data, len(f), pixels.ctypes.data
    if offsets is None:
        failed = _load().render_frame(*args)
    else:
        failed = _load().render_hold(*args, offsets.ctypes.data, len(offsets))
    if failed:
        raise RuntimeError("Renderer failed to allocate frame")
    return pixels if linear else Image.fromarray(pixels)
