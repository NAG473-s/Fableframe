# SPDX-License-Identifier: Apache-2.0
"""Time the fit of each moving head including its final rigid transformation."""

from hashlib import sha256
from statistics import median
from time import process_time

import numpy as np

from examples.sliding_boot import players, rehearsal
from examples.test663.closeups import take


def measure():
    # Keep the talk, blink, recoil and turn samples distinct. Alternate the
    # order independently for each character to reduce second-run effects.
    brin = (-1.281, -0.119, 2.721, 3.346, 4.282, 9.792, 10.422, 11.419, 12.129, 20.78, 22.435, 23.98)
    tavi = (0.263, 0.937, 1.144, 1.501, 1.987, 2.296, 2.702, 2.992, 3.187, 3.692, 4.211, 4.668)
    poses = [(take(t)[0], rehearsal.cast(s)[1]) for t, s in zip(brin, tavi, strict=True)]
    for actor in poses[0]:
        players.portrait(actor, batched=False)
        players.portrait(actor)

    fingerprint = sha256()
    timings = np.empty((len(poses), 2, 2))
    for index, pair in enumerate(poses):
        for who, actor in enumerate(pair):
            results = []
            for mode in (index % 2, 1 - index % 2):
                start = process_time()
                head = players.portrait(actor, batched=bool(mode))
                timings[index, who, mode] = process_time() - start
                results.append(head)
            for attr in ("vertices", "faces"):
                before, after = (getattr(mesh, attr).tobytes() for mesh in results)
                if before != after:
                    raise RuntimeError(f"Different {attr} on pose {index}, actor {who}")
                fingerprint.update(before)
    print("24 identical fits", fingerprint.hexdigest())
    for i, name in enumerate(("Brin", "Tavi")):
        full, batch = timings[:, i, :].T * 1000
        print(
            name,
            "mean ms",
            round(full.mean(), 3),
            round(batch.mean(), 3),
            "median ms",
            round(median(full), 3),
            round(median(batch), 3),
            "wins",
            int(sum(batch < full)),
        )
    full, batch = timings.sum(axis=(0, 1))
    print(
        "Total CPU seconds",
        round(full, 3),
        round(batch, 3),
        "reduction",
        round((1 - batch / full) * 100, 2),
        "percent",
    )


if __name__ == "__main__":
    measure()
