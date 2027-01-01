# SPDX-License-Identifier: Apache-2.0
"""Check how local measurements become an estimate for a full 3D pass."""

import math
import unittest
from bisect import bisect_right

from benchmarks.capacity import forecast, sample_plan
from examples import test663
from fableframe.production import Take


class CapacityTests(unittest.TestCase):
    def setUp(self):
        self.take = Take(test663, test663.SIZE, test663.FPS)

    def test_strata_cover_the_real_cuts_and_light_samples(self):
        total, plan = sample_plan(self.take, 18)
        self.assertEqual(total, 8298)
        self.assertEqual(len(plan), 18)
        cuts = tuple(self.take.render_time(t) for t in self.take.cuts)
        self.assertEqual({bisect_right(cuts, t) for t, _, _ in plan}, set(range(9)))
        self.assertLess(plan[0][0], 0)  # The teaser is before story time zero.
        self.assertEqual({rays for _, _, rays in plan}, {10, 12})
        self.assertEqual(plan, sorted(plan))
        self.assertTrue(all(-0.5 < j < 0.5 for _, jitter, _ in plan for j in jitter))

    def test_exact_middle_probes_are_a_subset_of_the_full_pass(self):
        total, all_poses = sample_plan(self.take, 8298)
        _, plan = sample_plan(self.take, 3)
        self.assertEqual(len(all_poses), total)
        self.assertEqual(plan, [all_poses[i] for i in (1383, 4149, 6915)])
        for count in (0, -1, total + 1):
            with self.subTest(count=count), self.assertRaises(ValueError):
                sample_plan(self.take, count)

    def test_parallel_jobs_use_wall_time_and_the_whole_host_rate(self):
        # Four samples across two workers in five elapsed seconds.
        results = [(7, 9, b""), (6, 8, b""), (8, 10, b""), (9, 11, b"")]
        self.assertEqual(forecast(2880, results), (5, 3600, None))
        self.assertEqual(forecast(2880, results, 15, 2), (5, 3600, 2.5))
        self.assertEqual(forecast(2880, results, 15, 0), (5, 3600, 0))

    def test_invalid_times_and_rates_do_not_produce_estimates(self):
        ok = [(0, 1, b"")]
        for n in (-1, math.nan, math.inf):
            with self.subTest(n=n):
                for args in ((1, ok, n), (1, ok, 0, n), (2, [*ok, (0, n, b"")])):
                    with self.assertRaises(ValueError):
                        forecast(*args)
        for args in ((1, []), (0, ok), (1, [(1, 1, b"")]), (1, ok + ok)):
            with self.assertRaises(ValueError):
                forecast(*args)
