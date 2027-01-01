# SPDX-License-Identifier: Apache-2.0
"""Estimate the 3D pass for Test 663 from measured throughput on this host."""

import argparse
import math
import os
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from multiprocessing import get_context
from time import perf_counter


def sample_plan(take, count):
    """Sample the actual shutter timeline, weighting each pose equally."""
    poses = []
    for i in range(take.count):
        t = take.at(i)
        exposure = take.exposure(t)
        for seconds, jitter in exposure.instants(t, take.fps, take.scene.DURATION, take.cuts):
            poses.append((take.render_time(seconds), jitter, exposure.indirect))
    if not 1 <= count <= len(poses):
        raise ValueError(f"Choose between 1 and {len(poses)} probes")
    # Use integer midpoints of equal-sized strata, including partial frames.
    return len(poses), [poses[((2 * i + 1) * len(poses)) // (2 * count)] for i in range(count)]


def warm_up(barrier):
    from examples import test663
    from fableframe.renderer import _load

    _load()
    test663.scene(1.0)
    # Exclude imports, library loading and the first construction of the set.
    barrier.wait(timeout=300)


def probe(task):
    from examples import test663
    from fableframe import render

    seconds, jitter, rays = task
    start = perf_counter()
    image = render(
        *test663.scene(seconds),
        size=test663.SIZE,
        quality=True,
        linear=True,
        jitter=jitter,
        indirect=rays,
    )
    fingerprint = sha256(image).digest()
    return start, perf_counter(), fingerprint


def forecast(total, results, overhead_minutes=0, hourly_usd=None):
    if not results or not isinstance(total, int) or total < len(results):
        raise ValueError("Invalid probe count")
    if any(n < 0 or not math.isfinite(n) for n in (overhead_minutes, hourly_usd or 0)):
        raise ValueError("Time and rate must be finite and nonnegative")
    if any(
        not (math.isfinite(start) and math.isfinite(end) and start < end) for start, end, _ in results
    ):
        raise ValueError("Invalid probe time")
    # Count elapsed time only once when several samples run concurrently.
    elapsed = max(end for _, end, _ in results) - min(start for start, _, _ in results)
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError("Invalid measured time")
    seconds = elapsed * total / len(results)
    cost = None if hourly_usd is None else hourly_usd * (seconds + 60 * overhead_minutes) / 3600
    return elapsed, seconds, cost


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4, help="One CPU thread per process")
    parser.add_argument("--probes", type=int, help="Default is at least 18 and 6 per worker")
    parser.add_argument("--hourly-usd", type=float, help="Hourly rate for the entire machine")
    parser.add_argument("--extra-minutes", type=float, default=0, help="Setup and export allowance")
    args = parser.parse_args()
    count = max(18, 6 * args.jobs) if args.probes is None else args.probes
    if not 1 <= args.jobs <= count:
        parser.error("Use a positive job count and at least one probe per job")
    if any(n < 0 or not math.isfinite(n) for n in (args.extra_minutes, args.hourly_usd or 0)):
        parser.error("Time and rate must be finite and nonnegative")
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", OMP_WAIT_POLICY="PASSIVE")
    from examples import test663
    from fableframe.production import Take
    from fableframe.renderer import _load

    take = Take(test663, test663.SIZE, test663.FPS)
    try:
        total, plan = sample_plan(take, count)
    except ValueError as exc:
        parser.error(str(exc))
    _load()
    context = get_context("spawn")
    print(f"Timing {count} of {total} 3D samples on {args.jobs} workers", flush=True)
    with ProcessPoolExecutor(
        args.jobs, mp_context=context, initializer=warm_up, initargs=(context.Barrier(args.jobs),)
    ) as pool:
        results = list(pool.map(probe, plan))
    elapsed, seconds, cost = forecast(total, results, args.extra_minutes, args.hourly_usd)
    print(f"Elapsed {elapsed:.2f} s, {count / elapsed:.3f} samples/s")
    print("Linear RGB SHA-256", sha256(b"".join(row[2] for row in results)).hexdigest())
    print(f"Estimated 3D pass on this host {seconds / 60:.1f} min")
    print(
        f"Including {args.extra_minutes:g} min allowance {(seconds / 60 + args.extra_minutes):.1f} min"
    )
    if cost is not None:
        print(f"Estimated compute cost at ${args.hourly_usd:g}/h including allowance ${cost:.2f}")


if __name__ == "__main__":
    main()
