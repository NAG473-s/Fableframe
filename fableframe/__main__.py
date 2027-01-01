# SPDX-License-Identifier: Apache-2.0
"""Render a trusted Python scene module or an entire movie."""

import argparse
import importlib
from pathlib import Path

from .production import Production, Take, atomic_png


def resolution(value):
    try:
        w, h = value.lower().split("x")
        return int(w), int(h)
    except ValueError:
        raise argparse.ArgumentTypeError("Use WIDTHxHEIGHT, for example 720x1280") from None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("module", help="Import path of a trusted scene module")
    parser.add_argument("output", type=Path, help="Destination .mp4, or .png for --time")
    parser.add_argument("--size", type=resolution, help="Override pixel dimensions")
    parser.add_argument("--fps", type=int, help="Override frames per second")
    parser.add_argument("--ss", type=int, default=1, choices=[1, 2, 3, 4], help="Samples per axis")
    parser.add_argument("--draft", action="store_true", help="Fewer light and lens samples")
    parser.add_argument("--cache", type=Path, default=Path("renders/plates"))
    parser.add_argument("--clean-plate", action="store_true", help="Skip screen overlays")
    parser.add_argument("--silent", action="store_true", help="Skip soundtrack")
    parser.add_argument("--time", type=float, help="Render a single frame at this second")
    args = parser.parse_args()
    suffix = ".mp4" if args.time is None else ".png"
    if args.output.suffix.lower() != suffix:
        parser.error(f"Expected {suffix} output")
    spec = importlib.import_module(args.module)
    size = args.size or spec.SIZE
    fps = args.fps if args.fps is not None else spec.FPS
    try:
        take = Take(spec, size, fps, args.ss, args.draft)
        production = Production(
            take, args.cache, None if args.clean_plate else getattr(spec, "composite", None)
        )
        if args.time is not None:
            atomic_png(args.output, production.frame(args.time))
        else:
            soundtrack = None if args.silent else getattr(spec, "AUDIO", None)
            if soundtrack and not Path(soundtrack).is_file():
                raise FileNotFoundError(f"Missing audio source {soundtrack}")
            production.prepare()
            production.video(args.output, soundtrack)
    except (ValueError, FileNotFoundError) as err:
        parser.error(str(err))
    print(args.output.resolve())


if __name__ == "__main__":
    main()
