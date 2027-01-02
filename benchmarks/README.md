# CPU performance

[The benchmark](test663.py) evaluates four uncached production samples from Test 663. It builds each scene, renders linear RGB and fingerprints the result. Compilation, process startup, scene warm-up, overlays, PNG caching and movie encoding are outside the timed interval.

Run from the repository root with the dependencies in the [setup guide](../README.md).

```sh
uv run --frozen python -m benchmarks.test663 --threads 4 --jobs 4 --rounds 3
uv run --frozen python -m benchmarks.test663 --threads 4 --jobs 1 --rounds 3
FABLEFRAME_PORTABLE=1 uv run --frozen python -m benchmarks.test663 --threads 4 --jobs 4
```

The four samples use story times 3.35, 6.37, 17.29 and 21.88 seconds, a 1080 × 1920 image, full lens and shadow quality, 12 indirect rays per probe and the same subpixel offset of (0.15, −0.3). The script hashes all four raw float32 buffers independently in memory, then hashes those four digests in story order. Check that the fingerprints agree before comparing speed.

## Estimate the cost of a new render

Run the [capacity probe](capacity.py) on the target machine with the CPU and memory
available for the actual render. The following example uses a hypothetical rate
of USD 2.00 per hour for the entire machine and adds five minutes for other work.
Omit `--hourly-usd` for a time estimate alone. The program does not contact a
provider, launch an instance or upload the film.

```sh
uv run --frozen python -m benchmarks.capacity --jobs 4 --probes 24 --extra-minutes 5 --hourly-usd 2
```

The probe splits the full 8,298-sample shutter timeline into equal intervals.
It evaluates the middle pose in each interval at 1080 × 1920, using that pose's
camera, subpixel offset and indirect light settings. Both 18 and 24 probes visit
all nine shots including the teaser. The default count is six per worker with
a minimum of 18. Each worker uses one CPU thread. Start with a worker count
that fits in memory. Compare the fingerprint with the same probe count on the
other machine to check that the inputs and results agree.

The forecast uses total elapsed time from the first start to the last finish.
It counts overlapping workers once. Multiplying this time by 8,298 and dividing
by the probe count gives the estimate for a cold render with no cached frames.
One short run can be sensitive to CPU throttling, competing work and the last
worker to finish. Repeat on an idle machine before budgeting. Allow time for
setup, sample integration, writing plates, graphics, encoding and transfer.
Storage, data charges, billing increments and taxes are outside this calculation.

On the four-CPU Linux host described below, one 24-probe run took 57.75 seconds.
This projects to 332.8 minutes for all 8,298 samples, before the time allowance.
This is a local extrapolation. Run the same command on a candidate instance to
measure how the available memory bandwidth and CPU scheduling affect it.

```text
341294c1514fc430873e757be4af694864486627ea54bf733e800ac709f0ee13
```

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

### Geometry and hierarchy follow-up

A separate series compared `c540123` with `4cec6c5`. Both ran four workers with one thread each. The order was A, B, B, A, A, B, B, A, A, B. The script, four samples and CPU budget were unchanged.

| Revision | Times for four samples in seconds | Median |
| --- | --- | --- |
| A · `c540123` | 10.250, 8.953, 7.804, 8.474, 8.489 | 8.489 s |
| B · `4cec6c5` | 8.152, 9.375, 7.206, 10.198, 8.093 | 8.152 s |

All ten runs matched the digest above. The median fell by 4.0% in this series. The timings overlap, so the exact gain is uncertain. Times from separate series should not be combined into a single speed estimate. Additional checks at 20 story times found identical vertex and triangle arrays.

### Ray tracing, filtering and memory traffic

An additional A/B test alternated the native renderer from `3918699` with the revised renderer in the same four warmed worker processes. Each comparison used the same four moments and linear RGB fingerprint above. Each pair reversed the order of the previous pair. The production workers were paused during this test.

| Version | Wall time in seconds, eight rounds | Median | Median system CPU time across workers |
| --- | --- | ---: | ---: |
| Previous | 7.392, 9.997, 8.301, 8.413, 7.155, 9.427, 8.412, 9.037 | 8.412 s | 2.988 s |
| Revised | 7.299, 6.627, 8.821, 6.392, 7.604, 8.529, 7.515, 7.810 | 7.559 s | 0.836 s |

The median wall time decreased by 10.1%. The revised version won six of eight pairs. All 16 digests matched, and seven additional comparisons found no difference in any linear channel. A preliminary version with just the ray hierarchy and allocation changes had inconsistent wall times. The final comparison also includes the depth, normal, reflection and lens changes below.

- The ray hierarchy partitions compact centroid/index pairs. A leaf builds its edges once in final order. Traversal descends directly into the first candidate and stacks only unvisited siblings.
- Reflection and indirect light queries run in small image tiles. The shader and filters share normalized surface normals and a one-byte material mask.
- AVX computes the farthest depth of a complete 8 × 8 tile in eight row loads. Partial tiles use a bounded scalar loop. The lens prefilter avoids copying an entire RGB image.
- On Linux, large arrays request transparent huge pages for aligned spans strictly inside each allocation. The kernel may ignore this hint. The median number of minor page faults across four workers fell from 502,773 to 35,712 on this host. No system configuration changes are required.

### Editing an existing shot

The film uses 8,298 shutter samples at the default frame rate. A regression test changes one file at a time and compares the cache locations for all 612 frames. Editing the final performance needs 1,070 samples across 98 frames. The remaining 7,228 samples are reused when the original plates are present. This is an 87.1% reduction in sample count for this particular edit. Shared model changes still invalidate the full 3D pass. A change to titles alone invalidates none of it.

### Parallel work distribution

Parallel workers now take the longest exposures first, after any frames explicitly marked for priority. This helps keep the last few costly frames from running alone. Repeated stills with the same cache path enter the queue once. The final encoder always receives frames in edit order.

A scheduling simulation assigned each of the 612 frames to the next available worker, with each shutter sample costing one time unit. The longest worker queue dropped from 2,086 to 2,078 units with four workers and from 142 to 136 units with 64 workers. The simulation assumes equal sample costs and no overhead. It does not measure a cloud instance or predict its actual runtime.

### Sharing the take without a shared filesystem

The [part planner](../fableframe/parts.py) assigns each unique plate to one
machine before checking for local cache hits. This keeps the assignments stable
when any worker restarts. On Test 663 the unit of work in the table is one
shutter sample. The comparison splits the timeline into consecutive sections
with equal frame counts (rounded down at each boundary).

| Machines | Consecutive sections, smallest to largest | Balanced parts, smallest to largest |
| ---: | ---: | ---: |
| 2 | 3,614–4,684 | 4,148–4,150 |
| 4 | 1,630–3,054 | 2,072–2,078 |
| 8 | 770–1,624 | 1,034–1,044 |
| 16 | 380–1,114 | 516–526 |

Every row accounts for the same 8,298 samples and 612 frames. The table measures
work distribution only. Props, ray visibility and machine performance also
affect elapsed time. On this Linux host a two-part CLI test with independent
caches rendered 12 draft frames of the armature study at 128 × 192. Reversing
the archive order at assembly gave the same MP4 and MOV bytes as a standalone
render.

### Finishing Test 663 across two hosts

The final 1080 × 1920 render started on a four-CPU Linux host. With 279 of
612 frames still missing, a second Linux host with 32 vCPUs took work from the
opposite end of the queue. Both hosts used the same renderer binary, Python
3.11.18, NumPy 1.26.4 and one OpenMP thread per worker. The second host ran 32
workers. This production run transferred individual PNGs as they finished.
The ZIP workflow above was tested separately.

| Work on the second host | Count |
| --- | ---: |
| Assigned frames | 259 |
| Additional frames rendered for comparison | 4 |
| Shutter samples across those 263 frames | 2,988 |
| Additional single-sample probes | 4 |
| Elapsed time including worker startup and uploads | 581.3 s |

The production kept 360 frames from the first host and 252 from the second.
The first host also finished seven of the assigned frames before the two
queues met. Locally rendered frames took precedence. This timing covers
one batch of the 3D pass. It excludes machine provisioning, final graphics
and movie encoding.

A separate transfer test split the finished 3D cache into four archives
of 153 plates each. Reading them in reverse order into an empty cache
reproduced every one of the 612 original PNG files byte for byte.

The four-probe float32 fingerprints differed across the hosts. Across all
11 overlapping full exposures, 8,941 of 22,809,600 pixels differed in at least
one 8-bit RGB channel. At 79 pixels the largest channel difference exceeded
four levels. Per-frame RGB PSNR ranged from 70.26 to 87.28 dB. Inspect matching
frames before mixing results. A matching source revision alone does not
guarantee identical pixels on different machines.

### Preparing six shots of The Dullahan on Lambda

A production trial using the scene and worker at `99bb5da` returned 201
different 1080 × 1920 frames. The first run sent four frames. The second
reused the same cache and sent 197 more. Each returned picture integrates
14 moving poses with 12 indirect rays per probe. These are some of the
longest exposures in the film. The other 1,959 frames use the local queue.

| Measurement | Result |
| --- | ---: |
| Successful synchronous responses | 201 of 201 |
| Shutter samples | 2,814 |
| PNG bytes validated locally | 395,606,428 |
| JSON response bytes including base64 | 527,528,563 |
| Minimum, median and maximum billed time per frame | 100.960, 112.625 and 131.486 s |
| Sum of billed durations | 22,804.518 s |
| Compute at 2,048 MB | 45,609.036 GB-s |

The x86-64 worker ran Python 3.12 with AVX2 and one render thread in
Stockholm. Up to seven calls ran concurrently. Billed seconds add up across
overlapping invocations. They cannot be read as elapsed time. The figures
exclude local captioning, sound and video encoding.

The original launcher logged a conservative debit for each frame. To check
the totals, we reconstructed each JSON payload length from the request,
the cached PNG length, the fixed SHA-256 field and the runtime's JSON spacing.
Subtracting the request and transfer terms from each debit recovered a whole
number of billed milliseconds on all 201 calls. The sum agreed with the
journal. Current versions report batch totals directly. A shared monthly
allowance depends on other usage and the figures above do not establish
a final bill.

The table compares one complete exposure in each run of consecutive cloud
frames with a separate local render. It uses RGB samples before titles and
compression. A pixel counts once even if two or three channels differ.

| Frame | Subject | Changed pixels | Largest 8-bit channel difference | RGB PSNR |
| ---: | --- | ---: | ---: | ---: |
| 22 | The ward | 241 | 11 | 89.26 dB |
| 161 | Gallop | 84 | 2 | 96.20 dB |
| 284 | Stop on the bridge | 35 | 4 | 97.74 dB |
| 474 | The coin in hand | 278 | 10 | 88.91 dB |
| 551 | The first flash | 208 | 2 | 92.63 dB |
| 625 | Relief | 405 | 3 | 88.85 dB |

Of 12,441,600 pixels across the six comparisons, 1,251 changed. Only four
pixels differed by more than four levels in any channel. The original cloud
frames stayed in the production cache. The comparison renders used a separate cache.

### The Sliding Boot and the cost of a freeze frame

The [second short](../examples/sliding_boot/scene.py) runs for 612 frames at
1080 × 1920 and 24 fps. Its comparison holds the same 3D view from frame 492
through frame 554, inclusive. The title animation and measurement still
advance on the output clock. All 63 frames use the same zero-shutter plate
with 18 spatial samples. The renderer evaluates that plate once.

| Work for the complete film | Without reuse | With plate reuse |
| --- | ---: | ---: |
| 3D plates | 612 | 550 |
| Exposure samples | 7,245 | 6,129 |
| Composited frames | 612 | 612 |

This saves 1,116 exposure samples (15.4%). The sample count measures work
scheduled. It does not predict elapsed time, since some samples draw two
independently lit views and others use a single camera.

The four-worker host supplied 89 final plates and the 32-worker host supplied
461. Both ran the same renderer binary. A strict byte comparison on an early
control frame stopped the first batch. Decoding the two PNGs at 18 seconds
showed a one-level difference in a single 8-bit channel at 19 of 2,073,600
pixels. The remaining pixels matched exactly. The resumed transfer checked
each file against its sender’s SHA-256 digest and kept local plates wherever
the queues overlapped.

The finishing host composited the cached plates and wrote the MOV master
and MP4 together in 99.87 seconds with four workers and MP4 quantizer 16.
An independent decode recovered all 612 input RGB hashes and 1,224,000
stereo PCM sample pairs from the master. The MP4 averaged 43.15 dB luma
PSNR against the master. The decoded AAC mix aligned to the source with
zero samples of delay.

### Reusing shadows and the ray hierarchy within a single exposure

The [hold benchmark](hold.py) renders the same frozen comparison in two
ways. The first builds both directional shadow maps and the ray hierarchy
for every subpixel offset. The second builds them once per camera. Every
offset still evaluates visibility, indirect lighting, reflections, skin,
atmosphere and the lens. Both paths accumulate linear float32 RGB in the
same order. The benchmark checks the whole array after each run.

```sh
OMP_NUM_THREADS=1 uv run --frozen python -m benchmarks.hold --scale 3 --samples 6 --rounds 4
OMP_NUM_THREADS=1 uv run --frozen python -m benchmarks.hold --scale 1 --samples 18 --rounds 4
```

These four-pair medians were measured on the Xeon Platinum 8573C with one
render thread, 14 indirect rays per probe and full lens and shadow quality.
The tests alternated the order of the two paths. Other local CPU work was
running during part of the test. The full-resolution shared runs ranged
from 87.9 to 132.5 s. Results vary with contention.

| One frozen comparison | Separate | Shared | Median time saved |
| --- | ---: | ---: | ---: |
| 360 × 640, 6 samples | 7.699 s | 4.069 s | 47.1% |
| 1080 × 1920, 18 samples | 100.408 s | 90.402 s | 10.0% |

These figures cover one plate before tone mapping, titles or encoding.
Moving exposures with different poses still rebuild their shadow maps.
The full-resolution sum had SHA-256
`23a3eeb9ec9fde335aa3e398ba885a56a380c0ea3444ee1abda896596f4ff6d9`
in every trial.

### Peak memory for a moving shot

A separate test released the surface buffer after shading and reused the
gloss and prefilter buffers for defocus and bloom. Each row measures the
maximum resident set of a fresh Linux process, including the scene and
renderer, in MiB. The library was already compiled. Each process evaluated
one 1080 × 1920 linear sample with the same jitter as the Test 663 benchmark,
12 indirect rays and one render thread. Times in this table are scene
times passed directly to `scene(t)`.

| Scene | Time | Before | With buffer reuse |
| --- | ---: | ---: | ---: |
| The Bridge Upgrade | 2.40 s | 743.5 | 600.8 |
| The Bridge Upgrade | 19.40 s | 674.1 | 533.1 |
| The Bridge Upgrade | 21.50 s | 657.6 | 507.2 |
| Test 663 | 6.37 s | 860.4 | 741.3 |
| Test 663 | 21.88 s | 724.0 | 621.7 |

All five raw RGB hashes matched. A separate comparison across eight views
from the three films, four pairs per view, measured 149.57 s total before
and 149.13 s after. This is a memory improvement with little change to
aggregate render time. The comparison excluded scene construction and
checked every channel for equality. The split-screen tests used the upper
1080 × 960 view.

### The Bridge Upgrade and the cost of the comparison

The [bridge scene](../examples/hay_bridge/scene.py) produced 564 unique frames
at 1080 × 1920 and 24 fps. Each exposure uses 12 indirect samples.
During the vote (frames 276 through 338), one exposure sample draws two
half-height views. Counting camera views separately helps explain why the
comparison takes more work than a single tracking shot.

| Section | Frames | Shutter samples per frame | Camera views per sample | Total views |
| --- | ---: | ---: | ---: | ---: |
| Teaser | 36 | 12 | 1 | 432 |
| Side-by-side vote | 63 | 10 | 2 | 1,260 |
| Close-up of the collision | 41 | 15 | 1 | 615 |
| Other shots | 424 | 10 | 1 | 4,240 |
| Full short | 564 | | | 6,547 |

The 5,917 exposure samples ran on two hosts. The four-worker host started
first and had 17 finished plates when the 32-worker host launched. The remote
host worked backwards through the shot list. The receiving host checked
each transfer against its SHA-256 digest and checked the PNG chunks. It
accepted 510 plates, totaling 1.284 GB. Local workers finished 58 plates,
including four that were still in flight when the remote copies arrived.
The local versions of those four reached the final cut. The interval from
the launch request to the termination request was 662.6 seconds.

With the plates cached, four local workers composited the film and the
exporter wrote both versions in 126.89 seconds. A separate decode verified
all 564 RGB frame hashes and 1,128,000 stereo PCM sample pairs in the
1,354,384,292-byte MOV. The 95,206,720-byte MP4 used quantizer 14, with a
global luma PSNR of 43.55 dB and a minimum of 43.00 dB. The decoded AAC
had zero samples of delay against the original mix.

The output AVC stream averaged 32.20 Mbit/s. This exceeds the 25 Mbit/s
High Profile level 4.0 allowance. A second MP4 export verified that setting
level 4.1 in the configuration record and sequence parameter set changed
only those two bytes, preserving every encoded video and audio packet.

### What changed

- Each worker evaluates one frame at a time. Shared vertices are projected once per view.
- A conservative depth snapshot rejects fully hidden triangles. Eligible AVX-512 CPUs evaluate sixteen coverage tests or shadow taps together, masking out-of-bounds lanes.
- A bounding volume hierarchy tests four boxes at once on SSE2 and eight on AVX2. AVX2 also tests the triangles of a leaf together. Traversal respects the original order at coincident hits.
- The lens and shadow filters share precomputed spiral patterns. The bloom filter processes adjacent columns together, reuses scratch memory and preserves the accumulation order.
- Tapered eyebrow hairs and eyelashes are swept in batches. The rig uses continuous slices for dense joint influences and indexed lists for sparse ones. Flag emblems and solid torch parts are reused.
- Triangle bounds are computed once at ray hierarchy leaves. Each parent receives the union of its children's bounds.

The benchmark requires the separately licensed [Test 663 material](../examples/test663/LICENSE). The benchmark code itself is covered by the [engine license](../LICENSE).

## Frame cache and compositing

The same machine also ran two isolated checks outside the 3D benchmark.

- The native lossless encoder took 0.137 s of median CPU time to encode an RGB plate, versus 0.286 s with Pillow at PNG compression level 2. This was a single-threaded test of five 1080 × 1920 plates (frames 0, 116, 193, 240 and 454) with five timed runs per image. All decoded pixels matched the inputs. The PNG files can differ in size and metadata.
- Compositing a selection of 42 full-resolution plates took 27.455 s in the previous serial implementation, 22.902 s with cached card orientations and 11.052 s with those caches and four processes. This was a single timing per configuration. Each run read the same plates and pre-rendered card artwork, applied the finish and graphics and hashed the resulting RGB frames in order. All three digests matched. The test excluded generating the card artwork and encoding a movie.

These stages run once per output frame. The main 3D benchmark measures individual samples, of which the film uses 10 to 32 per frame.

## Container and codec comparison

A separate export test started with 24 already composited 1080 × 1920 RGB frames in memory and one second of 48 kHz stereo audio. The frames sampled different shots, with many more cuts than a normal second of the film. The four CPU cores were free for the test. The table shows wall-clock medians of three trials per format, including pixel conversion, audio encoding, packaging and buffered writes. Times exclude 3D rendering, compositing and independent playback checks.

| Container | Video and audio | Time | File size |
| --- | --- | ---: | ---: |
| MP4 | OpenH264 High QP 18, AAC LC | 1.230 s | 4.45 MB |
| MP4 | OpenH264 Constrained Baseline QP 18, AAC LC | 0.979 s | 4.93 MB |
| 3GP | OpenH264 Constrained Baseline QP 18, AAC LC | 0.960 s | 4.93 MB |
| AVI | Uncompressed BGR24, PCM16 | 0.121 s | 149.49 MB |
| WebM | libvpx VP9 realtime, speed 5, quantizer 18, Opus | 2.113 s | 2.91 MB |

The matched Baseline streams were byte-identical after the file type box. The two containers added effectively the same cost. The uncompressed AVI reproduced every RGB byte and PCM sample. Its size would reach about 3.8 GB for 25.5 seconds. The lossy encoders use different quantizer scales. Decoded luma PSNR was 43.0 dB for H.264 and 41.5 dB for VP9 on this sample.

In a second three-run test using the same inputs, the lossless RGB/PCM MOV writer took 1.149 s and the High Profile MP4 writer took 1.160 s. Writing both formats sequentially from a shared stream took 2.306 s. Both files matched their respective individual exports byte for byte.

### Writing both files concurrently

A follow-up used the same 24 RGB frames with High Profile QP 16, AAC LC and a lossless MOV. The test alternated the order of the two implementations with the 3D queue paused. Each row lists five timings after warm-up.

| Schedule | Elapsed seconds | Median |
| --- | --- | ---: |
| Encode MP4 then MOV per frame | 2.566, 2.875, 3.096, 2.891, 2.948 | 2.891 s |
| Overlap MP4 and MOV per frame | 1.487, 1.468, 2.402, 2.234, 1.952 | 1.952 s |

Overlapping the encoders reduced median export time by 32.5% for this pair of outputs. Both files matched the sequential versions byte for byte in every trial. The native PNG encoder works on the current RGB buffer while the other thread processes H.264 and AAC. Both writers finish each frame before the next arrives. This avoids an extra queue of full-sized images. A single-format export uses the original path. The gain applies to encoding alone and depends on how much CPU time is also needed by compositing.

The CLI supports the High Profile MP4 and the lossless MOV outputs. The other configurations were experimental timing probes. File sizes and timings for the lossy codecs depend on shot content and encoder settings.

### Full 25.5-second export

A second comparison used all 612 frames in order, read into memory from the finished RGB master before timing. Each writer received the same 1,224,000 stereo PCM sample pairs. The 3D queue was idle. Three runs varied the writer order. Elapsed times include buffered writes to temporary files. File sizes use decimal MB.

| Container | Video and audio | Three runs in seconds | Median | MB |
| --- | --- | --- | ---: | ---: |
| MP4 | OpenH264 High QP 16, AAC LC | 35.40, 23.91, 32.75 | 32.75 s | 73.12 |
| MP4 | OpenH264 Constrained Baseline QP 16, AAC LC | 21.54, 28.63, 27.33 | 27.33 s | 80.90 |
| 3GP | OpenH264 Constrained Baseline QP 16, AAC LC | 20.40, 20.56, 22.53 | 20.56 s | 80.90 |
| AVI | Uncompressed BGR24, PCM16 | 7.81, 6.65, 8.18 | 7.81 s | 3,812.06 |
| WebM | libvpx VP9 realtime, speed 5, quantizer 6, Opus | 46.44, 56.26, 48.76 | 48.76 s | 76.64 |

The Baseline files matched byte for byte after the 32-byte file type box. An earlier pass with overlapping local work gave medians of 26.38 s for MP4 and 26.46 s for 3GP. Timing varied enough that the numbers do not establish a speed advantage for either container. The High Profile file matched the [published MP4](../films/Test-663.mp4) exactly. Decoding the AVI recovered the exact pixels and PCM audio. Luma PSNR over the complete sequence was 43.53 dB for the H.264 encodes and 43.77 dB for VP9, calculated from decoded RGB with Rec. 709 coefficients. These measurements cover the export stage only.

### Several MP4 deliveries from a single composite

The Dullahan uses a high-quality local MP4 and a smaller upload copy. A
short test encoded three files per passage at QP 14, 19 and 22, using
independent calls to the original exporter and a pass with two extra
`--also-mp4` destinations. Each file used 1080 × 1920, 24 fps and 48 kHz
stereo audio. The tests used the same prepared plates from `99bb5da`, one
compositor and a four-CPU Linux host with other renders in progress. The
first and third passages ran the shared version first. The middle passage
ran the individual exports first.

| Frames, stop excluded | Separate exports, CPU seconds | Shared export, CPU seconds |
| --- | ---: | ---: |
| 22–36 | 22.894 | 9.568 |
| 143–159 | 24.622 | 9.502 |
| 253–265 | 15.585 | 6.690 |

All nine pairs of MP4 files were byte identical. The total measured CPU
time fell from 63.101 to 25.760 seconds for this selection. The measurements
include compositing, encoders, container writing and the workers in the
process. They exclude 3D rendering. These are short individual trials, so
the results do not predict the savings for a complete film.

```sh
# Once the clean plates are available, time each export with time -p.
# Repeat with --frames 143 159 and --frames 253 265 for the other passages.
for qp in 14 19 22
do
    uv run --frozen python -m fableframe examples.dullahan "renders/single-$qp.mp4" --qp "$qp" --frames 22 36
done
uv run --frozen python -m fableframe examples.dullahan renders/group-14.mp4 --qp 14 --frames 22 36 \
  --also-mp4 19 renders/group-19.mp4 --also-mp4 22 renders/group-22.mp4
for qp in 14 19 22
do
    cmp "renders/single-$qp.mp4" "renders/group-$qp.mp4"
done
```

### Repeated mesh placement

`OPENBLAS_NUM_THREADS=1 uv run --frozen python -m benchmarks.instances` alternates
a Python loop of `place` calls followed by `merge` with `Mesh.instances`. It checks
all vertex attributes and triangle indices first. Median of ten runs in
milliseconds on the four-CPU Linux host above, with one OpenBLAS thread.

| Copies | Sides | Loop and merge | Batch |
| ---: | ---: | ---: | ---: |
| 3,600 | 7 | 130.63 | 10.06 |
| 768 | 12 | 27.41 | 4.27 |
| 128 | 24 | 5.86 | 2.08 |
| 32 | 40 | 2.08 | 1.38 |

These measurements cover building geometry only. The batch still expands
every triangle. Cache static sets and use batching for foliage, crowds or
props that need to move independently.

### Ambient occlusion tap spacing

The screen-space contact filter stores its 9, 12 and 24 squared sample
fractions at compile time. The radius still follows the surface distance.
A comparison against `b464258` alternated the two native renderers on a
single pinned CPU, using the same mesh, camera, lights and jitter
(0.15, −0.3) for each pair. The timings cover rendering into a linear
float buffer. They exclude scene construction, shutter integration and
video export.

| Mode | Pairs | Original total | With table | Median time ratio |
| --- | ---: | ---: | ---: | ---: |
| 1080 × 1920, 12 indirect rays | 48 | 167.172 s | 161.268 s | 0.971 |
| 540 × 960 draft, no indirect rays | 48 | 32.334 s | 31.891 s | 1.011 |
| 540 × 960 portable, 12 indirect rays | 24 | 68.067 s | 65.990 s | 1.001 |

All 120 pairs matched exactly. The full-size run was faster in 37 of 48
pairs. The other modes showed no consistent timing advantage. The samples
use story times in seconds from The Bridge Upgrade (2.4, 19.4, 12.5, 21.5,
4.0), Test 663 (6.37, 3.35, 21.88), The Sliding Boot (13.3) and The Firefly
(0.86, 5.2, 4.353). Stacked views use the first pane at half height.

## Finishing prepared frames

```sh
OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 uv run --frozen python -m benchmarks.composite --jobs 4 --fps 3 --rounds 4
```

[This benchmark](composite.py) samples each entire edit at three frames per
second. It uses the same deterministic, textured 1080 × 1920 test plate under
each title to isolate PNG decoding, finishing, overlays and ordered RGB
delivery. Use `--plate PATH` for another background or `--film test663` to
limit the test. Timings include worker startup and hashing each RGB stream.
They exclude preparation, compilation and encoding. Each trial starts in a
fresh interpreter and the order alternates. The OS may cache file reads.

On a four-CPU quota on a Xeon Platinum 8573C, medians in seconds were as
follows. Each row produced one identical RGB digest across all eight trials.

| Edit | Frames | Isolated processes | Shared compositor |
| --- | ---: | ---: | ---: |
| The Firefly | 22 | 2.431 | 2.104 |
| The Sliding Boot | 76 | 6.479 | 6.729 |
| The Bridge Upgrade | 70 | 6.092 | 6.253 |
| Test 663 | 76 | 29.063 | 16.966 |

The largest reduction comes from building the two 3D card reliefs once per
run. The last process trial for Test 663 overlapped a test run. Even the
fastest process trial took 28.459 s. Short title-only work can be slower
with threads. The shared path also keeps the loaded compositor available if
the source changes between preparation and export. These are finishing
times for sampled frames, not estimates of total render time.

### Fitting the moving heads

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --frozen python -m benchmarks.portrait
```

The [portrait benchmark](portrait.py) takes twelve poses of Brin from
Encore and twelve of Tavi from the rehearsal. It alternates the order of
the two implementations separately for each knight. The baseline deforms
all vertices together. The second version processes at most 16,384 points
per call and fits Brin’s rigid ears and studs just once. Both versions
include the final transformation of the head into the scene.

| Run | Baseline CPU seconds | Batched CPU seconds | Reduction |
| --- | ---: | ---: | ---: |
| 1 | 8.788 | 7.340 | 16.48% |
| 2 | 8.793 | 7.192 | 18.21% |
| 3 | 8.090 | 6.692 | 17.28% |
| 4 | 7.941 | 6.656 | 16.18% |

On the Xeon Platinum 8573C, those 96 paired comparisons used 17.1% less
CPU time in aggregate. The fitted vertices and triangle indices matched
byte for byte every time. Runs shared the machine with another render.
These measurements cover building the head mesh only. The skeleton,
hair groom, clothing, scenery, lighting and movie export are outside
the timed section.

## Projecting a brow guide onto posed skin

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m benchmarks.pins
```

[The pin benchmark](pins.py) projects 61 roots onto 122,880 face
triangles with a shared ray direction. It checks all triangle indices
and barycentric weights against 61 independent casts. On the Xeon
Platinum 8573C, six alternating pairs gave a median CPU time of
640.683 ms for individual Python casts and 1.860 ms for one native
batch, including hierarchy construction and the Python pin objects.
The factor of 344 applies solely to this binding step. Guide creation,
the rest of the animation, rendering and encoding are outside the timer.
