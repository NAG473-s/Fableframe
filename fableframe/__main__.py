# SPDX-License-Identifier: Apache-2.0
"""Render a trusted Python scene module or an entire movie."""

import argparse
import importlib
import os
import tempfile
from pathlib import Path

from .edit import FrameRange
from .media import destinations
from .parts import receive_parts, write_part
from .production import Production, Take, atomic_png


def write_still(path, image):
    """Write a clean plate or finished still, keeping cached plates lossless."""
    path = Path(path)
    if path.suffix.lower() == ".png":
        atomic_png(path, image)
        return
    if path.suffix.lower() not in (".jpg", ".jpeg"):
        raise ValueError("Choose .png, .jpg or .jpeg for --time")
    if image.mode != "RGB":
        raise ValueError("JPEG needs an RGB still. Choose .png for transparency.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "cover.jpg"
        # Full chroma resolution keeps small coloured titles sharp on a phone.
        image.save(staged, quality=95, subsampling=0, optimize=True)
        os.replace(staged, path)


def resolution(value):
    try:
        w, h = value.lower().split("x")
        return int(w), int(h)
    except ValueError:
        raise argparse.ArgumentTypeError("Use WIDTHxHEIGHT, for example 720x1280") from None


def part(value):
    try:
        index, count = map(int, value.split("/"))
    except ValueError:
        raise argparse.ArgumentTypeError("Use INDEX/COUNT, for example 1/4") from None
    if not 1 <= index <= count:
        raise argparse.ArgumentTypeError("Number parts from 1 through COUNT")
    return index, count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("module", help="Import path of a trusted scene module")
    parser.add_argument(
        "output", type=Path, help="Destination movie, PNG or JPEG for --time, or ZIP for --part"
    )
    parser.add_argument("--size", type=resolution, help="Override pixel dimensions")
    parser.add_argument("--fps", type=int, help="Override frames per second")
    parser.add_argument("--ss", type=int, default=1, choices=[1, 2, 3, 4], help="Samples per axis")
    parser.add_argument("--samples", type=int, help="Shutter samples per frame, 1 to 256")
    parser.add_argument("--shutter", type=float, help="Shutter angle from 0 to 360 degrees")
    parser.add_argument("--indirect", type=int, help="Indirect rays per lighting probe, 0 to 128")
    parser.add_argument("--draft", action="store_true", help="Fewer light and lens samples")
    parser.add_argument(
        "--jobs", type=int, default=1, help="Prepare plates or composite frames in parallel"
    )
    parser.add_argument("--cache", type=Path, default=Path("renders/plates"))
    parser.add_argument("--clean-plate", action="store_true", help="Skip screen overlays")
    parser.add_argument("--master", type=Path, help="Also write a lossless MOV when producing MP4")
    parser.add_argument("--qp", type=int, default=18, help="H.264 quantizer, 1 to 51. Lower is finer.")
    parser.add_argument(
        "--also-mp4",
        nargs=2,
        action="append",
        default=[],
        metavar=("QP", "PATH"),
        help="Encode an additional MP4 at a different quantizer in the same pass (up to three)",
    )
    parser.add_argument("--silent", action="store_true", help="Skip soundtrack")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--frames",
        type=int,
        nargs=2,
        metavar=("FIRST", "STOP"),
        help="Export zero-based frames FIRST through STOP - 1 with matching audio",
    )
    mode.add_argument("--shot", type=int, help="Export one complete shot, numbered from 1")
    mode.add_argument("--time", type=float, help="Render a single frame at this second")
    mode.add_argument(
        "--part", type=part, metavar="INDEX/COUNT", help="Render one share of the 3D plates as a ZIP"
    )
    mode.add_argument(
        "--from-parts", type=Path, nargs="+", metavar="ZIP", help="Assemble a complete set of parts"
    )
    args = parser.parse_args()
    suffix = args.output.suffix.lower()
    if args.jobs < 1:
        parser.error("Use a positive number of jobs")
    if args.time is not None and args.jobs != 1:
        parser.error("Use a single job for --time")
    if args.time is not None and suffix not in (".png", ".jpg", ".jpeg"):
        parser.error("Choose .png, .jpg or .jpeg for --time")
    if args.part and suffix != ".zip":
        parser.error("Choose .zip for --part")
    if args.time is None and not args.part and suffix not in (".mp4", ".mov"):
        parser.error("Choose .mp4 or .mov for a movie")
    if args.master and (suffix != ".mp4" or args.master.suffix.lower() != ".mov"):
        parser.error("--master needs an MP4 destination and a MOV path")
    if not 1 <= args.qp <= 51:
        parser.error("Use a quantizer between 1 and 51")
    if args.also_mp4 and suffix != ".mp4":
        parser.error("--also-mp4 needs a primary MP4 destination")
    spec = importlib.import_module(args.module)
    size = args.size or spec.SIZE
    fps = args.fps if args.fps is not None else spec.FPS
    try:
        take = Take(spec, size, fps, args.ss, args.draft, args.samples, args.shutter, args.indirect)
        span = FrameRange(*args.frames) if args.frames is not None else None
        if args.shot is not None:
            span = FrameRange.shot(take, args.shot)
        if span is not None:
            span.indices(take)
        production = Production(
            take, args.cache, None if args.clean_plate else getattr(spec, "composite", None)
        )
        if args.part:
            write_part(production, args.output, *args.part, jobs=args.jobs)
        elif args.time is not None:
            write_still(args.output, production.frame(args.time))
        else:
            soundtrack = None if args.silent else getattr(spec, "AUDIO", None)
            if soundtrack and not Path(soundtrack).is_file():
                raise FileNotFoundError(f"Missing audio source {soundtrack}")
            copies = [(int(quality), Path(file)) for quality, file in args.also_mp4]
            destinations(args.output, soundtrack, master=args.master, qp=args.qp, copies=copies)
            if args.from_parts:
                receive_parts(production, args.from_parts)
            else:
                production.prepare(jobs=args.jobs, span=span)
            production.video(
                args.output,
                soundtrack,
                master=args.master,
                qp=args.qp,
                jobs=args.jobs,
                span=span,
                copies=copies,
            )
    except (ValueError, FileNotFoundError, RuntimeError) as err:
        parser.error(str(err))
    print(args.output.resolve())


if __name__ == "__main__":
    main()
