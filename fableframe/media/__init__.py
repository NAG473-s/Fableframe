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


def destinations(path, audio=None, *, master=None, qp=18, copies=()):
    """Validate all outputs before rendering. None selects lossless MOV."""
    path = Path(path)
    compact = path.suffix.lower() == ".mp4"
    if not compact and path.suffix.lower() != ".mov":
        raise ValueError("Expected an MP4 or MOV destination")
    if type(qp) is not int or not 1 <= qp <= 51:
        raise ValueError("AVC quantizer must be an integer between 1 and 51")
    files = [(path, qp if compact else None)]
    if not isinstance(copies, (tuple, list)) or len(copies) > 3:
        raise ValueError("Use a list or tuple of up to three additional MP4 outputs")
    for item in copies:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise ValueError("Provide a quantizer and path per additional MP4")
        quality, name = item
        if not compact or Path(name).suffix.lower() != ".mp4":
            raise ValueError("Additional encodes require MP4 destinations")
        if type(quality) is not int or not 1 <= quality <= 51:
            raise ValueError("AVC quantizer must be an integer between 1 and 51")
        if any(quality == previous for _, previous in files):
            raise ValueError("Choose a different quantizer for each MP4")
        files.append((Path(name), quality))
    if master is not None:
        if not compact or Path(master).suffix.lower() != ".mov":
            raise ValueError("A companion master needs an MP4 destination and a MOV path")
        files.append((Path(master), None))
    resolved = {file.resolve() for file, _ in files}
    if len(resolved) != len(files):
        raise ValueError("Each movie needs its own destination")
    if audio and Path(audio).resolve() in resolved:
        raise ValueError("The soundtrack cannot be an output path")
    if any(file.is_dir() for file, _ in files):
        raise ValueError("A movie destination is a directory")
    return files


def export(take, frames, path, audio=None, *, master=None, qp=18, span=None, copies=()):
    """Stream distinct MOV and MP4 encodes from the same pixels and one audio clock."""
    files = destinations(path, audio, master=master, qp=qp, copies=copies)
    w, h = take.size
    compact = files[0][1] is not None
    if max(w, h) > 65535 or (compact and (min(w, h) < 16 or max(w, h) > 8192)):
        raise ValueError("Frame dimensions outside codec limits")

    selected = (FrameRange(0, take.count) if span is None else span).indices(take)
    count = len(selected)
    first = round(selected.start * RATE / take.fps)

    def sample(index):
        # Round both boundaries on the source clock. Consecutive exports
        # concatenate without duplicating or dropping a sample at odd rates.
        return round((selected.start + index) * RATE / take.fps) - first

    sound = soundtrack(audio, sample(count), start=first) if audio else None
    with ExitStack() as stack:
        codecs = []
        movies = []
        for file, quantizer in files:
            lossless = quantizer is None
            if lossless:
                codecs.append(None)
            else:
                # The primary encoder supplies identical AAC packets to all MP4s.
                codec = Compact(take.size, take.fps, not codecs and sound is not None, quantizer)
                stack.callback(codec.close)
                codecs.append(codec)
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

        def picture(codec, rgb):
            if codec is None:
                return pack_rgb(rgb, take.size), True
            return codec.picture(rgb)

        # Each worker gets the same immutable bytes and an independent video
        # encoder. Join every picture before advancing any encoder to the next
        # frame. ExitStack drains workers before closing their native handles.
        pool = None
        if len(files) > 1:
            pool = stack.enter_context(ThreadPoolExecutor(max_workers=len(files) - 1))
        cursor = 0
        for i, frame in enumerate(frames):
            if frame.size != take.size or frame.mode != "RGB":
                raise ValueError("Composite must return RGB at the original resolution")
            rgb = frame.tobytes()
            pending = [pool.submit(picture, codec, rgb) for codec in codecs[1:]]
            encoded = [picture(codecs[0], rgb)]
            end = sample(i + 1)
            units = []
            if compact and sound is not None:
                while cursor < end + PRIMING:
                    unit = sound[cursor * FRAME_BYTES : (cursor + 1024) * FRAME_BYTES]
                    units.append(codecs[0].access_unit(unit.ljust(4096, b"\x00")))
                    cursor += 1024
            encoded.extend(job.result() for job in pending)
            for (movie, _, _), (packet, key) in zip(movies, encoded, strict=True):
                if movie.master:
                    samples = (
                        None if sound is None else sound[sample(i) * FRAME_BYTES : end * FRAME_BYTES]
                    )
                    movie.append(packet, sound=samples)
                else:
                    movie.append(packet, key, units)
            if i % 48 == 0 or i + 1 == count:
                print(f"Encoded {i + 1}/{count}", flush=True)
        for (movie, _, _), codec in zip(movies, codecs, strict=True):
            if codec is not None:
                movie.avcc = codec.config(movie.video.sizes)
            movie.finish()
            movie.file.close()

        for _, tmp, file in movies:
            os.replace(tmp, file)
