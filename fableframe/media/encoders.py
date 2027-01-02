# SPDX-License-Identifier: Apache-2.0
"""Load the standalone RGB encoder or the optional compact-export bindings."""

import ctypes as c
import os
import subprocess
import tempfile
from ctypes.util import find_library
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from struct import pack, unpack_from

ROOT = Path(__file__).parent
CACHE = ROOT.parents[1] / ".cache"
# VisualOn AAC LC has a 1600-sample analysis window delay.
PRIMING = 1600


@lru_cache(maxsize=2)
def native(name):
    if name == "master" and (ROOT / "master.so").is_file():
        return _bind(name, ROOT / "master.so")
    source = ROOT / (name + ".cpp")
    flags = ["-std=c++17", "-fPIC", "-shared", "-O3", "-fopenmp"]
    libs = []
    if name == "compact":
        prefix = os.environ.get("FABLEFRAME_CODEC_PREFIX")
        include = (Path(prefix) if prefix else CACHE / "sysroot" / "usr") / "include"
        if include.is_dir():
            flags.append("-I" + str(include.resolve()))
        for library in ("openh264", "vo-aacenc"):
            soname = find_library(library)
            if soname is None:
                raise RuntimeError(
                    f"MP4 needs lib{library}. Install the codec libraries or export MOV."
                )
            libs.append("-l:" + soname)
    compiler = os.environ.get("CXX", "g++")
    key = sha256(source.read_bytes() + repr([compiler, *flags, *libs]).encode()).hexdigest()[:16]
    out = CACHE / f"{name}-{key}.so"
    if not out.is_file():
        CACHE.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
            lib = Path(tmp) / out.name
            try:
                subprocess.run([compiler, *flags, str(source), *libs, "-o", str(lib)], check=True)
            except (OSError, subprocess.CalledProcessError) as err:
                hint = " and the OpenH264 and VisualOn AAC development headers" if libs else ""
                raise RuntimeError(
                    f"The {name} writer needs a C++17 compiler with OpenMP{hint}"
                ) from err
            lib.replace(out)
    return _bind(name, out)


def _bind(name, out):
    lib = c.CDLL(str(out))
    if name == "master":
        lib.pack_rgb.argtypes = [c.c_char_p, c.c_int, c.c_int, c.POINTER(c.c_size_t)]
        lib.pack_rgb.restype = c.c_void_p
    else:
        lib.open_video.argtypes = [c.c_int] * 4
        lib.open_video.restype = c.c_void_p
        lib.encode_video.argtypes = [c.c_void_p, c.c_char_p, c.POINTER(c.c_size_t)]
        lib.encode_video.restype = c.c_void_p
        lib.close_video.argtypes = [c.c_void_p]
        lib.close_video.restype = None
        lib.open_audio.argtypes = []
        lib.open_audio.restype = c.c_void_p
        lib.encode_audio.argtypes = [c.c_void_p, c.c_void_p, c.c_void_p]
        lib.encode_audio.restype = c.c_int
        lib.close_audio.argtypes = [c.c_void_p]
        lib.close_audio.restype = None
    return lib


def pack_rgb(rgb, size):
    w, h = size
    if w < 1 or h < 1 or len(rgb) != w * h * 3:
        raise ValueError("RGB buffer does not match the output dimensions")
    length = c.c_size_t()
    ptr = native("master").pack_rgb(rgb, w, h, c.byref(length))
    if not ptr:
        raise RuntimeError("Lossless image encoding failed")
    return c.string_at(ptr, length.value)


def nal_units(data):
    pos = 0
    while pos < len(data):
        if pos + 4 > len(data):
            raise ValueError("Truncated AVC length")
        n = unpack_from(">I", data, pos)[0]
        if n < 1 or pos + 4 + n > len(data):
            raise ValueError("Truncated AVC packet")
        yield data[pos + 4] & 31, data[pos : pos + n + 4]
        pos += 4 + n


# High Profile limits in kbit/s and kbit before the High Profile scaling
# factor (H.264 Annex A, Tables A-1 and A-2). Equal-rate levels can still
# have different picture or reference limits. Never lower the encoder's level.
_RATE_LIMITS = (
    (10, 64, 175),
    (9, 128, 350),  # Level 1b has a non-monotonic level_idc in High Profile.
    (11, 192, 500),
    (12, 384, 1000),
    (13, 768, 2000),
    (20, 2000, 2000),
    (21, 4000, 4000),
    (22, 4000, 4000),
    (30, 10000, 10000),
    (31, 14000, 14000),
    (32, 20000, 20000),
    (40, 20000, 25000),
    (41, 50000, 62500),
    (42, 50000, 62500),
    (50, 135000, 135000),
    (51, 240000, 240000),
    (52, 240000, 240000),
    (60, 240000, 240000),
    (61, 480000, 480000),
    (62, 800000, 800000),
)


def high_profile_level(minimum, sizes, fps):
    """Check the final AVC payload against rate and coded picture buffer limits."""
    if not sizes or fps <= 0:
        raise ValueError("Expected AVC access units and a positive frame rate")
    total = sum(sizes) * 8 * fps
    eligible = False
    for level, rate, capacity in _RATE_LIMITS:
        eligible |= level == minimum
        # High Profile uses 1.25 times the base VCL limits. Count the
        # complete sample, including length prefixes, as a conservative bound.
        rate *= 1250
        if not eligible or total > rate * len(sizes):
            continue
        # In bits times fps, a frame interval consumes exactly 'rate'.
        # A burst must fit even when the average over the film is small.
        backlog = 0
        for size in sizes:
            backlog += size * 8 * fps
            if backlog > capacity * 1250 * fps:
                break
            backlog = max(0, backlog - rate)
        else:
            return level
    raise ValueError("AVC data exceeds supported levels. Increase the MP4 quantizer.")


class Compact:
    """One encoder pair per movie. No B frames, so decode and display order coincide."""

    def __init__(self, size, fps, with_sound, qp):
        self.size = size
        self.fps = fps
        self.lib = lib = native("compact")
        self.sps = self.pps = None
        self.buf = c.create_string_buffer(8192)
        self.video = lib.open_video(*size, fps, qp)
        if not self.video:
            raise RuntimeError(f"OpenH264 could not initialize at {size} and {fps} fps")
        self.audio = lib.open_audio() if with_sound else None
        if with_sound and not self.audio:
            self.close()
            raise RuntimeError("VisualOn AAC could not initialize")

    def close(self):
        if self.video:
            self.lib.close_video(self.video)
            self.video = None
        if self.audio:
            self.lib.close_audio(self.audio)
            self.audio = None

    def picture(self, rgb):
        if len(rgb) != self.size[0] * self.size[1] * 3:
            raise ValueError("RGB buffer does not match the output dimensions")
        length = c.c_size_t()
        ptr = self.lib.encode_video(self.video, rgb, c.byref(length))
        if not ptr:
            raise RuntimeError("OpenH264 failed to return a picture")
        parts = []
        key = False
        for kind, nal in nal_units(c.string_at(ptr, length.value)):
            if kind in (7, 8):
                field = "sps" if kind == 7 else "pps"
                if getattr(self, field) not in (None, nal[4:]):
                    raise RuntimeError("AVC configuration changed inside a track")
                setattr(self, field, nal[4:])
            else:
                key |= kind == 5
                parts.append(nal)
        return b"".join(parts), key

    def access_unit(self, pcm):
        if len(pcm) != 4096:
            raise ValueError("AAC units need 1024 stereo sample pairs")
        src = c.create_string_buffer(pcm, 4096)
        n = self.lib.encode_audio(self.audio, src, self.buf)
        if not 0 < n <= len(self.buf):
            raise RuntimeError("VisualOn AAC failed to return a packet")
        return self.buf.raw[:n]

    def config(self, sizes=()):
        if not self.sps or not self.pps:
            raise RuntimeError("No AVC parameter sets in picture data")
        # OpenH264 chooses a level before it knows the rate of a constant-QP
        # encode. Parameter sets live only in avcC, so this needs no second pass.
        sps = self.sps
        if sizes and len(sps) >= 4 and sps[1] == 100:
            level = high_profile_level(sps[3], sizes, self.fps)
            sps = sps[:3] + bytes([level]) + sps[4:]
        return (
            b"\x01"
            + sps[1:4]
            + b"\xff\xe1"
            + pack(">H", len(sps))
            + sps
            + b"\x01"
            + pack(">H", len(self.pps))
            + self.pps
        )
