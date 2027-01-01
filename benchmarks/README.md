# CPU performance

[The benchmark](test663.py) evaluates four uncached production samples from Test 663. It builds each scene, renders linear RGB and fingerprints the result. Compilation, process startup, scene warm-up, overlays, PNG caching and movie encoding are outside the timed interval.

Run from the repository root with the dependencies in the [setup guide](../README.md).

```sh
uv run --frozen python -m benchmarks.test663 --threads 4 --jobs 4 --rounds 3
uv run --frozen python -m benchmarks.test663 --threads 4 --jobs 1 --rounds 3
FABLEFRAME_PORTABLE=1 uv run --frozen python -m benchmarks.test663 --threads 4 --jobs 4
```

The four samples use story times 3.35, 6.37, 17.29 and 21.88 seconds, a 1080 × 1920 image, full lens and shadow quality, 12 indirect rays per probe and the same subpixel offset of (0.15, −0.3). The script hashes all four raw float32 buffers independently in memory, then hashes those four digests in story order. Check that the fingerprints agree before comparing speed.

## Test 663 measurements

Linux on an Intel Xeon Platinum 8573C, a four-CPU quota, Python 3.11.18, GCC 14.2.0 and OpenBLAS limited to one thread. All versions used the same benchmark script. Each trial started a fresh set of workers. The three revisions ran in alternating order with the full-film queue paused.

| Revision | Workers × threads | Times for four samples in seconds | Median |
| --- | --- | --- | --- |
| `0e42276` | 1 × 4 | 15.990, 16.891, 18.370 | 16.891 s |
| `42aa88b` | 4 × 1 | 11.425, 11.171, 10.647 | 11.171 s |
| `8063827` | 4 × 1 | 7.723, 7.854, 8.472 | 7.854 s |

All nine trials produced the same SHA-256 digest.

```text
1bff9056e20bebff1e94a2c921e8bfcf3636995a273f507473515e530964f383
```

The second round of CPU changes reduced the median by **29.7%** at the same worker count. Both rounds together reduced it by **53.5%**. The first comparison with the original revision includes a change in how work is scheduled. These timings apply to the four samples on this machine. A finished film frame integrates multiple samples and has additional compositing and delivery costs. Different CPUs, compilers and scene versions can change throughput and floating-point results.

### What changed

- Each worker evaluates one frame at a time. Shared vertices are projected once per view.
- A conservative depth snapshot rejects fully hidden triangles. Eligible AVX-512 CPUs evaluate sixteen coverage tests or shadow taps together, masking out-of-bounds lanes.
- A bounding volume hierarchy tests four boxes at once on SSE2 and eight on AVX2. AVX2 also tests the triangles of a leaf together. Traversal respects the original order at coincident hits.
- The lens and shadow filters share precomputed spiral patterns. The bloom filter processes adjacent columns together, reuses scratch memory and preserves the accumulation order.

The benchmark requires the separately licensed [Test 663 material](../examples/test663/LICENSE). The benchmark code itself is covered by the [engine license](../LICENSE).
