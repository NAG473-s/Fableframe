# SPDX-License-Identifier: Apache-2.0
"""Single-pass lossless MOV and compact MP4 delivery, including stereo sound."""

import os
import tempfile
import wave
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from ..edit import FrameRange
from .encoders import PRIMING, Compact, pack_rgb
from .isobmff import FRAME_BYTES, RATE, Movie


def soundtrack(path, count, *, start=0):
    """Load uncompressed 16-bit mono or stereo WAV. Match the movie sample count."""
    if any(type(n) is not int or n < 0 for n in (count, start)):
        raise ValueError("Expected whole non-negative audio sample offsets")
    with wave.open(str(path), "rb") as wav:
        channels = wav.getnchannels()
        if wav.getsampwidth() != 2 or channels not in (1, 2) or wav.getcomptype() != "NONE":
            raise ValueError("Soundtracks require 16-bit mono or stereo PCM WAV")
        rate = wav.getframerate()
        if not 8000 <= rate <= 192000:
            raise ValueError("Unsupported WAV sample rate")
        # Seek only to the requested portion. Keep the resampler on the
        # absolute movie clock so edits match a slice of the full soundtrack.
        first = start * rate // RATE
        last = min(wav.getnframes(), ((start + count) * rate + RATE - 1) // RATE + 1)
        if first >= last or count == 0:
            return bytes(count * FRAME_BYTES)
        end = min(count, max(0, round(wav.getnframes() * RATE / rate) - start))
        wav.setpos(first)
        frames = last - first
        data = wav.readframes(frames)
        if len(data) != frames * channels * 2:
            raise ValueError("Truncated WAV data")
    samples = np.frombuffer(data, "<i2").reshape(-1, channels)
    if rate != RATE and frames:
        times = np.arange(start, start + end) * rate / RATE
        ramp = np.arange(first, last)
        samples = np.stack([np.interp(times, ramp, x) for x in samples.T], axis=1).round().astype("<i2")
    if channels == 1:
        samples = np.repeat(samples, 2, axis=1)
    return samples[:count].tobytes().ljust(count * FRAME_BYTES, b"\x00")


def export(take, frames, path, audio=None, *, master=None, qp=18, span=None):
    """Stream both outputs from the same pixels. Publish only completed tracks."""
    path = Path(path)
    files = [path]
    if path.suffix.lower() not in (".mp4", ".mov"):
        raise ValueError("Expected an MP4 or MOV destination")
    if master is not None:
        if path.suffix.lower() != ".mp4" or Path(master).suffix.lower() != ".mov":
            raise ValueError("A companion master needs an MP4 destination and a MOV path")
        files.append(Path(master))
    if len({file.resolve() for file in files}) != len(files):
        raise ValueError("Each movie needs its own destination")
    if audio and Path(audio).resolve() in {file.resolve() for file in files}:
        raise ValueError("The soundtrack cannot be an output path")
    w, h = take.size
    compact = path.suffix.lower() == ".mp4"
    if max(w, h) > 65535 or (compact and (min(w, h) < 16 or max(w, h) > 8192)):
        raise ValueError("Frame dimensions outside codec limits")
    if not 1 <= qp <= 51:
        raise ValueError("AVC quantizer must be between 1 and 51")

    selected = (FrameRange(0, take.count) if span is None else span).indices(take)
    count = len(selected)
    first = round(selected.start * RATE / take.fps)

    def sample(index):
        # Round both boundaries on the source clock. Consecutive exports
        # concatenate without duplicating or dropping a sample at odd rates.
        return round((selected.start + index) * RATE / take.fps) - first

    sound = soundtrack(audio, sample(count), start=first) if audio else None
    with ExitStack() as stack:
        codec = None
        if compact:
            codec = Compact(take.size, take.fps, sound is not None, qp)
            stack.callback(codec.close)
        movies = []
        for file in files:
            lossless = file.suffix.lower() == ".mov"
            file.parent.mkdir(parents=True, exist_ok=True)
            folder = stack.enter_context(tempfile.TemporaryDirectory(dir=file.parent))
            tmp = Path(folder) / "movie"
            output = stack.enter_context(tmp.open("wb"))
            movie = Movie(
                output,
                take.size,
                take.fps,
                count,
                master=lossless,
                has_audio=sound is not None,
                priming=0 if lossless else PRIMING,
                first_frame=selected.start,
            )
            movies.append((movie, tmp, file))
        # The independent MOV encoder can work on the same immutable RGB frame
        # while AVC and AAC advance in sequence. Join before requesting the
        # next frame to bound memory and propagate any master error in order.
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=1)) if master is not None else None
        cursor = 0
        for i, frame in enumerate(frames):
            if frame.size != take.size or frame.mode != "RGB":
                raise ValueError("Composite must return RGB at the original resolution")
            rgb = frame.tobytes()
            pending = pool.submit(pack_rgb, rgb, take.size) if pool else None
            end = sample(i + 1)
            for movie, _, _ in movies:
                if movie.master:
                    packet = pending.result() if pending else pack_rgb(rgb, take.size)
                    samples = (
                        None if sound is None else sound[sample(i) * FRAME_BYTES : end * FRAME_BYTES]
                    )
                    movie.append(packet, sound=samples)
                else:
                    packet, key = codec.picture(rgb)
                    units = []
                    if sound is not None:
                        while cursor < end + PRIMING:
                            unit = sound[cursor * FRAME_BYTES : (cursor + 1024) * FRAME_BYTES]
                            units.append(codec.access_unit(unit.ljust(4096, b"\x00")))
                            cursor += 1024
                    movie.append(packet, key, units)
            if i % 48 == 0 or i + 1 == count:
                print(f"Encoded {i + 1}/{count}", flush=True)
        for movie, _, _ in movies:
            if not movie.master:
                movie.avcc = codec.config(movie.video.sizes)
            movie.finish()
            movie.file.close()
        for _, tmp, file in movies:
            os.replace(tmp, file)
