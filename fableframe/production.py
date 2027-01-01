# SPDX-License-Identifier: Apache-2.0
"""Resumable frame production, still extraction and deterministic video export."""

import math
import os
import subprocess
import tempfile
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from PIL import Image

from .renderer import render

ROOT = Path(__file__).parent


@dataclass(frozen=True)
class Take:
    scene: object
    size: tuple[int, int]
    fps: int
    ss: int = 1
    draft: bool = False

    def __post_init__(self):
        if not (1 <= self.fps <= 240 and self.scene.DURATION > 0):
            raise ValueError("Invalid frame rate or duration")
        if min(self.size) <= 0 or any(i % 2 for i in self.size):
            raise ValueError("Frame dimensions must be positive and even")
        if self.count < 1:
            raise ValueError("The scene must contain at least one frame")

    @property
    def count(self):
        return round(self.scene.DURATION * self.fps)

    def at(self, index):
        return index / self.fps

    def render_time(self, t):
        return getattr(self.scene, "scene_time", lambda x: x)(t)

    def cache_key(self):
        key = sha256(repr((self.size, self.ss, self.draft, self.fps)).encode())
        script = Path(self.scene.__file__)
        files = [
            ROOT / f for f in ("animation.py", "renderer.py", "geometry.py", "biped.py", "skeleton.py")
        ]
        files += sorted((ROOT / "native").glob("*.?pp"))
        files += [script.parent / f for f in getattr(self.scene, "SOURCES", [script.name])]
        for f in files:
            key.update(f.name.encode())
            key.update(f.read_bytes())
        return key.hexdigest()[:16]


class Production:
    def __init__(self, take, cache, composite=None):
        self.take = take
        self.composite = composite
        self.cache = Path(cache) / take.cache_key()
        self.cache.mkdir(exist_ok=True, parents=True)

    def path(self, t):
        return self.cache / f"{self.take.render_time(t):012.6f}.png"

    def plate(self, t):
        if not math.isfinite(t) or t < 0 or t >= self.take.scene.DURATION:
            raise ValueError("Time is outside the film")
        path = self.path(t)
        if path.is_file():
            with Image.open(path) as image:
                image.load()
                return image
        mesh, cam, lighting = self.take.scene.scene(self.take.render_time(t))
        image = render(mesh, cam, lighting, self.take.size, self.take.ss, not self.take.draft)
        atomic_png(path, image)
        return image

    def frame(self, t):
        image = self.plate(t)
        return self.composite(image, t) if self.composite else image

    def prepare(self):
        print(f"Frame cache: {self.cache}", flush=True)
        for i in range(self.take.count):
            t = self.take.at(i)
            if not self.path(t).is_file():
                self.plate(t)
            if i % 12 == 0 or i == self.take.count - 1:
                print(f"Prepared {i + 1}/{self.take.count}", flush=True)

    def video(self, path, audio=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        w, h = self.take.size
        movie = [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            str(self.take.fps),
            "-i",
            "pipe:0",
        ]
        if audio:
            movie.extend(
                ["-i", str(audio), "-af", "apad", "-c:a", "aac", "-b:a", "192k", "-ar", "48000"]
            )
        movie.extend(
            [
                "-t",
                str(self.take.count / self.take.fps),
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "15",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
            ]
        )
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            out = Path(tmp) / "movie.mp4"
            with subprocess.Popen([*movie, str(out)], stdin=subprocess.PIPE) as encoder:
                for i in range(self.take.count):
                    image = self.frame(self.take.at(i))
                    if image.size != self.take.size or image.mode != "RGB":
                        raise ValueError("Composite must return RGB at the original resolution")
                    encoder.stdin.write(image.tobytes())
                    if i % 48 == 0:
                        print(f"Encoded {i + 1}/{self.take.count}", flush=True)
                encoder.stdin.close()
                if encoder.wait():
                    raise RuntimeError("FFmpeg could not finish the movie")
            os.replace(out, path)


def atomic_png(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "frame.png"
        image.save(staged, compress_level=2)
        os.replace(staged, path)
