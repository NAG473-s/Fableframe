# SPDX-License-Identifier: Apache-2.0
"""Time four uncached production samples and fingerprint all linear RGB values."""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from multiprocessing import get_context
from statistics import median
from time import perf_counter

# Story seconds. Exercise a face, a duel, a reverse shot and a reaction.
MOMENTS = (3.35, 6.37, 17.29, 21.88)


def warm_up(barrier):
    global gate
    gate = barrier
    from examples import test663
    from fableframe.renderer import _load

    _load()
    test663.scene(1.0)


def render_batch(moments):
    from examples import test663
    from fableframe import render

    gate.wait(timeout=300)
    start = perf_counter()
    result = {}
    for moment in moments:
        frame = render(
            *test663.scene(moment),
            size=(1080, 1920),
            quality=True,
            indirect=12,
            jitter=(0.15, -0.3),
            linear=True,
        )
        result[moment] = sha256(frame).digest()
    return start, perf_counter(), result


def benchmark(jobs, rounds):
    context = get_context("spawn")
    barrier = context.Barrier(jobs)
    timings = []
    reference = None
    with ProcessPoolExecutor(
        jobs, mp_context=context, initializer=warm_up, initargs=(barrier,)
    ) as workers:
        for i in range(rounds):
            batches = [MOMENTS[j::jobs] for j in range(jobs)]
            results = list(workers.map(render_batch, batches))
            elapsed = max(r[1] for r in results) - min(r[0] for r in results)
            timings.append(elapsed)
            hashes = {k: v for _, _, group in results for k, v in group.items()}
            digest = sha256(b"".join(hashes[t] for t in MOMENTS)).hexdigest()
            print(f"Round {i + 1}  {elapsed:.3f} s  SHA-256 {digest}", flush=True)
            if reference is not None and digest != reference:
                raise RuntimeError("The linear frames changed between rounds")
            reference = digest
    print(f"Median for four samples  {median(timings):.3f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--threads", type=int, default=4, help="Total CPU thread budget")
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if args.rounds < 1 or args.threads < args.jobs:
        parser.error("Use positive rounds and at least one thread per job")
    # Set these before worker imports, including the first NumPy call.
    os.environ["OMP_NUM_THREADS"] = str(args.threads // args.jobs)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_WAIT_POLICY"] = "PASSIVE"
    # On a cold checkout, compile once before any processes are spawned.
    from fableframe.renderer import _load

    _load()
    print(f"Workers  {args.jobs}    OpenMP threads per worker  {args.threads // args.jobs}", flush=True)
    benchmark(args.jobs, args.rounds)


if __name__ == "__main__":
    main()
