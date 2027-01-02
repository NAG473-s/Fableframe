# SPDX-License-Identifier: Apache-2.0
"""Plan or prepare Fableframe plates for a private Lambda worker in Stockholm."""

import argparse
import tempfile
from decimal import Decimal
from functools import partial
from importlib import import_module
from pathlib import Path

from ..__main__ import resolution
from ..edit import FrameRange
from ..production import Production, Take
from .dispatch import RESERVE, Allowance, Meter, dispatch, invoke, pending
from .package import SCENES, bundle
from .remote import clients, temporary_worker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=SCENES)
    parser.add_argument("--size", type=resolution)
    parser.add_argument("--fps", type=int)
    parser.add_argument("--draft", action="store_true")
    parser.add_argument("--ss", type=int, default=1)
    parser.add_argument("--samples", type=int)
    parser.add_argument("--shutter", type=float)
    parser.add_argument("--indirect", type=int)
    parser.add_argument("--frames", nargs=2, type=int, metavar=("FIRST", "STOP"))
    parser.add_argument("--cache", type=Path, default=Path("renders/plates"))
    parser.add_argument("--jobs", type=int, choices=range(1, 9), default=3)
    parser.add_argument("--limit", type=int, help="At most this many missing frames, including a pilot")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--package", type=Path, metavar="PATH.zip", help="Build a private worker ZIP locally"
    )
    mode.add_argument(
        "--run", action="store_true", help="Explicitly create a temporary worker and invoke it"
    )
    parser.add_argument("--profile", help="Local CLI profile, required with --run")
    parser.add_argument(
        "--ledger", type=Path, help="Keep the same cost file for every batch of this project"
    )
    parser.add_argument("--cents", type=int, help="Cumulative gross US cent allowance, 1 to 100")
    args = parser.parse_args()
    if args.run and not (args.profile and args.ledger and args.cents and 1 <= args.cents <= 100):
        parser.error("--run requires --profile, --ledger and --cents (1 to 100)")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    scene = import_module(args.scene)
    take = Take(
        scene,
        args.size or scene.SIZE,
        scene.FPS if args.fps is None else args.fps,
        args.ss,
        args.draft,
        args.samples,
        args.shutter,
        args.indirect,
    )
    production = Production(take, args.cache)
    if args.package:
        total = bundle(take, args.package)
        print(f"Local package, {args.package.stat().st_size:,} bytes zipped, {total:,} bytes expanded")
        return
    span = FrameRange(*args.frames) if args.frames is not None else None
    work = pending(production, span)[: args.limit]
    print(f"{len(work)} missing plates selected, take {production.cache.name}", flush=True)
    if not args.run:
        print(
            f"Local plan only. Reserve up to ${RESERVE / 1e9:.6f} per outstanding request before tax."
        )
        return
    if not work:
        return
    with Allowance(args.ledger, args.cents) as allowance:
        if allowance.spent + RESERVE > allowance.limit:
            print("Insufficient allowance for another invocation. Finish locally.")
            return
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "worker.zip"
            bundle(take, path)
            aws = clients(args.profile)
            with temporary_worker(aws, path, take, args.jobs) as name:
                meter = Meter()
                call = partial(invoke, aws["lambda"], name, meter=meter)

                def progress(index, stored, actual, spent):
                    status = "stored" if stored else "oversize, left local"
                    print(
                        f"Frame {index} {status}, debit {actual}, cumulative USD {spent / 1e9:.7f}",
                        flush=True,
                    )

                # Send a single frame before enabling concurrency. Refuse to
                # fan out a broken package or an unreadable response.
                n = dispatch(production, work[:1], call, allowance, 1, progress)
                if n:
                    n += dispatch(production, work[1:], call, allowance, args.jobs, progress)
        print(meter.summary())
        print(f"Cumulative estimate before tax or credits USD {Decimal(allowance.spent) / 10**9:.9f}")
    print(f"Received {n}/{len(work)}. Use the normal local render command to finish.")


if __name__ == "__main__":
    main()
