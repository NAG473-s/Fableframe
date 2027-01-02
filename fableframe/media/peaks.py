# SPDX-License-Identifier: Apache-2.0
"""Check intersample peaks in a 48 kHz film mix or write a protected copy.

Measure at four times the input rate using a windowed sinc interpolator.
Exact digital sample peaks are included as well. This is a true peak
estimate. A later lossy encode can introduce new peaks.
"""

import argparse
import os
import tempfile
import wave
from dataclasses import dataclass
from math import isfinite, log10
from pathlib import Path

import numpy as np

from .isobmff import RATE

# Three non-integer phases of a symmetric 4x polyphase interpolation filter.
# A sample at i + phase/4 depends on ten samples on either side of i.
_RADIUS = 10
_AXIS = np.arange(-4 * _RADIUS, 4 * _RADIUS + 1)
_TAPS = np.sinc(_AXIS / 4) * np.kaiser(len(_AXIS), 9.4)
_TAPS *= 4 / _TAPS.sum()
_PHASES = tuple(_TAPS[k::4] for k in (1, 2, 3))

# Include the support of both smoothing passes and the look-ahead window.
_BLOCK = 3 * RATE
_PADDING = 4096


@dataclass(frozen=True)
class Peaks:
    samples: int
    sample_db: float
    true_db: float
    peak_seconds: float


def _db(peak):
    return 20 * log10(peak / 32768) if peak else -float("inf")


def _peaks(pcm):
    """Estimate the largest absolute level in each input sample interval."""
    data = pcm.astype(np.float64)
    peak = np.max(np.abs(data), axis=1)
    for channel in data.T:
        for phase in _PHASES:
            curve = np.convolve(channel, phase)
            strip = curve[_RADIUS : _RADIUS + len(data)]
            np.maximum(peak, np.abs(strip), out=peak)
    return peak


def _maximum(values, before, after):
    """Linear-time sliding peak. Each window spans at most two aligned blocks."""
    width = before + after + 1
    extra = -(len(values) + width - 1) % width
    data = np.pad(values, (before, after + extra), mode="edge").reshape(-1, width)
    left = np.maximum.accumulate(data[:, ::-1], axis=1)[:, ::-1].ravel()
    right = np.maximum.accumulate(data, axis=1).ravel()
    return np.maximum(left[: len(values)], right[width - 1 : width - 1 + len(values)])


def _mean(values, before, after):
    cumulative = np.cumsum(np.pad(values, (before + 1, after), mode="edge"))
    width = before + after + 1
    return (cumulative[width:] - cumulative[:-width]) / width


def _protect(pcm, peaks, ceiling):
    """Attenuate transients with one gain envelope for both channels."""
    reduction = np.maximum(0, 20 * np.log10(np.maximum(peaks, 1e-12) / 32768) - ceiling)
    if not np.any(reduction):
        return pcm
    # Hold a peak for longer than both smoothing windows together, including
    # the interpolation taps. Gain is already down when the peak arrives.
    held = _maximum(reduction, 2955, 855)
    smoothed = _mean(_mean(held, 418, 1246), 232, 724)
    scale = 10 ** (-np.maximum(smoothed, 0) / 20)
    return np.rint(pcm * scale[:, None]).astype("<i2")


def _validate(source):
    if (source.getframerate(), source.getsampwidth(), source.getcomptype()) != (RATE, 2, "NONE"):
        raise ValueError("Check a 48 kHz, 16-bit PCM WAV mix")
    channels, total = source.getnchannels(), source.getnframes()
    if channels not in (1, 2) or not total:
        raise ValueError("Expected a non-empty mono or stereo WAV")
    return channels, total


def _scan(source, writer=None, ceiling=None):
    channels, total = _validate(source)
    if writer is not None:
        writer.setparams((channels, 2, RATE, total, "NONE", "uncompressed"))
    largest, sample, moment = 0.0, 0, 0
    for start in range(0, total, _BLOCK):
        first, end = max(0, start - _PADDING), min(total, start + _BLOCK)
        last = min(total, end + _PADDING)
        source.setpos(first)
        chunk = source.readframes(last - first)
        if len(chunk) != (last - first) * 2 * channels:
            raise ValueError("Truncated WAV data")
        pcm = np.frombuffer(chunk, "<i2").reshape(-1, channels)
        region = slice(start - first, end - first)
        peaks = _peaks(pcm)
        local = peaks[region]
        index = int(np.argmax(local))
        if local[index] > largest:
            largest = local[index]
            moment = start + index
        samples = pcm[region]
        sample = max(sample, int(samples.max()), -int(samples.min()))
        if writer is not None:
            writer.writeframesraw(_protect(pcm, peaks, ceiling)[region].tobytes())
    return Peaks(total, _db(sample), _db(largest), moment / RATE)


def measure(path):
    """Read the entire mix, with bounded memory regardless of its duration."""
    with wave.open(str(path), "rb") as source:
        return _scan(source)


def protect(path, output, ceiling=-2.1):
    """Write a new WAV only after checking the rounded 16-bit samples."""
    output = Path(output)
    if not isfinite(ceiling) or not -90 <= ceiling <= 0:
        raise ValueError("Choose a finite peak ceiling from -90 to 0 dBTP")
    if output.suffix.lower() != ".wav":
        raise ValueError("Use a WAV destination")
    if output.exists():
        raise FileExistsError("Choose a new output file to preserve existing audio")
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "protected.wav"
        with wave.open(str(path), "rb") as source:
            _validate(source)
            with wave.open(str(staged), "wb") as writer:
                before = _scan(source, writer, ceiling)
        after = measure(staged)
        if after.samples != before.samples or after.true_db > ceiling + 0.01:
            raise ValueError("Rounded samples missed the requested peak ceiling")
        os.link(staged, output)
    return before, after


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mix", type=Path)
    parser.add_argument("--output", type=Path, help="Write a new peak-limited WAV")
    parser.add_argument("--ceiling", type=float, help="Ceiling in dBTP for the new WAV (default -2.1)")
    args = parser.parse_args()
    if args.ceiling is not None and not args.output:
        parser.error("--ceiling needs --output")
    try:
        if args.output:
            levels = protect(args.mix, args.output, -2.1 if args.ceiling is None else args.ceiling)
        else:
            levels = (measure(args.mix),)
    except (ValueError, wave.Error, OSError, EOFError) as err:
        parser.error(str(err) or "Unreadable WAV")
    paths = (args.mix, args.output) if args.output else (args.mix,)
    for path, stats in zip(paths, levels, strict=True):
        print(
            f"{path}  {stats.samples} samples/channel  {stats.sample_db:.2f} dBFS  "
            f"estimated {stats.true_db:.2f} dBTP at {stats.peak_seconds:.5f} s"
        )


if __name__ == "__main__":
    main()
