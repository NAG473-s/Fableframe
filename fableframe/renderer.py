# SPDX-License-Identifier: Apache-2.0
"""Compile and call the software rasterizer. All lighting is in linear RGB."""

import hashlib
import math
import os
import subprocess
import tempfile
from ctypes import CDLL, POINTER, Structure, byref, c_float, c_int, c_void_p
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

NATIVE = Path(__file__).parent / "native"
Vec = tuple[float, float, float]


class _Settings(Structure):
    _fields_ = [("values", c_float * 32), ("output", c_int * 4)]


@lru_cache(maxsize=1)
def _load():
    compiler = os.environ.get("CXX", "g++")
    flags = ["-std=c++17", "-fPIC", "-shared", "-O3", "-fopenmp", "-ffp-contract=fast"]
    sources = [NATIVE / "engine.cpp", *sorted(NATIVE.glob("*.hpp"))]
    key = hashlib.sha256(str((compiler, flags)).encode())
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
    fn = CDLL(str(lib)).render_frame
    fn.argtypes = [POINTER(_Settings), c_void_p, c_int, c_void_p, c_int, c_void_p]
    fn.restype = c_int
    return fn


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


def render(mesh, camera: Camera, lighting: Lighting, size=(720, 1280), ss=1, quality=True):
    """Render a mesh at the requested size with ss x ss subpixel sampling."""
    w, h = size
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
    ]
    if (
        len(params) != 32
        or not all(map(math.isfinite, params))
        or min(distance, c.lens, c.fstop, focus) <= 0
    ):
        raise ValueError("Invalid camera or light configuration")
    if min(w, h, ss) < 1 or w * h * ss * ss > 36_000_000:
        raise ValueError("Frame must contain 1 to 36 million samples")
    cfg = _Settings((c_float * 32)(*params), (c_int * 4)(w, h, ss, int(quality)))
    v = np.ascontiguousarray(mesh.vertices, dtype=np.float32)
    f = np.ascontiguousarray(mesh.faces, dtype=np.int32)
    if v.ndim != 2 or v.shape[1] != 12 or f.ndim != 2 or f.shape[1] != 3:
        raise ValueError("Expected 12 floats per vertex and triangle indices")
    if (f.size and (f.max() >= len(v) or f.min() < 0)) or not np.isfinite(v).all():
        raise ValueError("Invalid triangle mesh")
    pixels = np.empty((h, w, 3), dtype=np.uint8)
    if _load()(byref(cfg), v.ctypes.data, len(v), f.ctypes.data, len(f), pixels.ctypes.data):
        raise RuntimeError("Renderer failed to allocate frame")
    return Image.fromarray(pixels)
