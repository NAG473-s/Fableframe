# Fableframe

Fableframe is a scriptable 3D animation studio. An author writes a scene in Python, poses its characters and specifies camera moves in seconds. A custom C++17 CPU rasterizer renders the geometry. Fableframe writes its own lossless MOV masters and compact MP4 movies. It runs without Blender, FFmpeg, a display or a GPU.

## License

The **Fableframe engine**, tools, tests and documentation are available under
[Apache 2.0](LICENSE). The production material for [Test 663](examples/test663/LICENSE),
[The Sliding Boot](examples/sliding_boot/LICENSE), [The Bridge Upgrade](examples/hay_bridge/LICENSE),
[The Firefly](examples/firefly/LICENSE), [Sparring](examples/sparring/LICENSE),
[The Dullahan](examples/dullahan/LICENSE) and the [finished films](films/LICENSE)
are separately reserved. See the
[licensing guide](LICENSING.md) for the scope of each notice.

## The Dullahan

[Shorts cover](films/The-Dullahan-Cover.jpg) · [English subtitles](examples/dullahan/The-Dullahan.en.srt) · [Shot list](examples/dullahan/shots.py) · [Stereo soundtrack](examples/dullahan/soundtrack.wav)

The horse stops. A headless rider calls out a name. Nora Flynn has one gold
coin and two narrow escapes. On the third night, the bridge gives way.
This is an original dark fairy tale inspired by the Irish Dullahan. Nora,
Éamon, their conversations and the ending belong to this telling.

The 90-second portrait film opens on a 36-frame teaser. Its 54 shots run at
24 fps and 1080 × 1920. The shutter integrates 24,390 moving poses, including
the hoof strike, the spinning coin and the outstretched hands. During the
rescue, [Nora](examples/dullahan/nora.py) and [the rider](examples/dullahan/rider.py)
follow one grip point across three cameras. Dialogue follows separate mouth
tracks. The voice-over leaves Nora free to react in silence. The final pass
adds the title, 42 English captions and a 48 kHz stereo mix of synthetic
voices, effects and an original instrumental score made with Sound.

```sh
# Render the portrait, inspect a moment or produce the whole film locally.
uv run --frozen python -m fableframe examples.dullahan.cover renders/The-Dullahan-Cover.jpg --time 0
uv run --frozen python -m fableframe examples.dullahan renders/coin.png --time 37.31
uv run --frozen python -m fableframe examples.dullahan renders/The-Dullahan.mp4 --jobs 4 --qp 22
```

The [cover scene](examples/dullahan/cover.py) pairs Nora's first defence
with the rider's call. A separate still camera frames their faces around
the empty collar. The coin, sparks and light trails have real depth.
The film master and its timing are independent of this shot.

For any scene, `--time` can write a lossless PNG or a JPEG (`.jpg` or
`.jpeg`). JPEG uses quality 95 and full colour resolution for sharp
lettering. The intermediate images stay lossless in both cases.

Install Open Sans Bold and DejaVu Serif Condensed Bold for the original
typography. For parallel rendering on [AWS Lambda](#prepare-frames-on-aws-lambda),
use the same scene, frame settings and cache root locally and remotely.
Only the local process handles the soundtrack, subtitles and movie export.
See [the six-shot Lambda trial](benchmarks/README.md#preparing-six-shots-of-the-dullahan-on-lambda)
for measured compute time, transfer sizes and pixel comparisons.

## Test 663

[Watch the finished short](films/Test-663.mp4) · [Shorts cover](films/Test-663-Cover.jpg) · [Read the shot plan](examples/test663/scene.py)

All 662 tests passed. A knight has one hit point left and two overlapping cards. Which one heals the knight?

The 25.5-second short opens on the **Heal** button for 1.5 seconds before the full 24-second story. The knight blocks a hammer blow, counters and ducks while the cards are on screen. The scene keeps moving during the final test report.

Fableframe renders 612 frames at 1080 × 1920 and 24 fps. Each frame integrates 10 to 32 poses across the open shutter. The MP4 and lossless master use those frames and the same 48 kHz stereo mix.

The code creates the characters, props, set and card reliefs procedurally. The cards use a rendered enamel flask, the king's portrait and an inlaid shield. The Block card covers the other card's target until the click. Screen graphics are composited after the 3D pass. The original instrumental score, two English voice performances and sound effects were generated with OpenAI Sound, then trimmed, timed and mixed into the included 48 kHz stereo WAV.

### Sparring

[Brin and King Mallow](examples/sparring/) rehearse a new six-shot duel.
The 6.5-second performance is silent. The released cut of Test 663 stays
unchanged. Brin reads the swing, gives ground under a block and counters.
After a duck, Mallow checks the hammer before looking back at Brin.

```bash
uv run --frozen python -m examples.sparring.check
uv run --frozen python -m fableframe examples.sparring renders/sparring.mp4 --size 360x640 --draft --jobs 4
```

The check samples 625 poses at 96 Hz, including the end mark. It tests eye
lines, hand grips, wrist angles, foot placement and the two impact marks.
It checks the actual triangles of the sword, hammer and shield against
one another, the shield against its bracer and the hammer against Mallow’s
face and beard. A tenth of a millimetre separates the rounded striking
surfaces. Camera shake, sparks and both actors follow the same impact times.

Brin’s two loose scarf ends trail behind the moving knot. At 120 Hz the
cloth follows eight moving contact spheres on his arm, shoulder and back.
The check then tests the pleated strips against each other, his costume
and the weapons. Only the sewn ends are allowed inside the knot.

### Test 663 with the new cast

[Encore](examples/test663/encore.py) puts the new actors into the original
25.5-second edit. It shares the final mix, card graphics and all nine shots
with the release. The released MP4 and the original scene entry point stay
unchanged.

[Brin](examples/test663/closeups.py) looks up from the Heal button in the
teaser. During the reveal, the letters move with the card. The eyes follow
the changing position of the word “Enemy” before looking back at Mallow.
The two actors’ pupils narrow a fraction of a second after each flash
and widen as the glow fades. Only the iris pigment moves, keeping the
reflections on the cornea and the outer rim of the iris steady.
[Mallow](examples/test663/gratitude.py) checks the source of the spell,
meets the viewer’s gaze and waves from the shoulder. The jaw, lips and
tongue follow speech cues timed to the two recorded voices. The duel uses
the same cloth motion as Sparring. Each close-up starts its own simulation
so a camera cut never pulls the scarf across the courtyard.

```bash
uv run --frozen python -m fableframe examples.test663.encore renders/encore.mp4 --size 360x640 --draft --jobs 4
```

## The Sliding Boot

[Watch the finished short](films/The-Sliding-Boot.mp4) · [Shorts cover](films/The-Sliding-Boot-Cover.jpg) · [English subtitles](examples/sliding_boot/The-Sliding-Boot.en.srt) · [Shot plan](examples/sliding_boot/scene.py)

Same inputs, two replays. Can you spot the sliding boot?

Brin and Tavi perform the same lunge in a training courtyard. After a 1.5-second teaser, the viewer sees each replay at full speed, then both at once. A slow-motion close-up reveals what happened at the chalk line. The final comparison holds the geometry still while a ruler measures the slip.

The [motion script](examples/sliding_boot/motion.py) drives both rigs from one clock. The slow-motion shot evaluates that motion at one fifth speed. The [stacked cameras](fableframe/exposure.py) share shutter times, with lighting and focus rendered separately for each view. A single clean plate supplies all 63 frames of the hold, [saving 1,116 exposure samples](benchmarks/README.md#the-sliding-boot-and-the-cost-of-a-freeze-frame).

The film runs for 25.5 seconds at 1080 × 1920 and 24 fps. Its English narration, original score, ambience and effects were generated with OpenAI Sound and mixed in stereo at 48 kHz. The puzzle was inspired by [Matthew Lawson’s game development test](https://x.com/MatthewLaw96717/status/2139099695301763277).

### Brin and Tavi in close-up

In a separate [4.75-second acting rehearsal](examples/sliding_boot/rehearsal.py)
Brin glances across the yard. Tavi notices, raises an eyebrow, then breaks
into a grin. A second later they are back on guard. The original film and
its performance stay available under `examples.sliding_boot`.

The [new fittings](examples/sliding_boot/players.py) keep the two knights'
colours and armour. Brin has pronounced jaw angles, a longer nasal bridge,
a slight difference in resting lid height and chestnut waves. Tavi is taller
and has a broader face, higher cheeks and short coils tucked beneath the
helmet. They share Mira's lid and lip construction.
The two faces use different rest shapes and freckle patterns. Each follows
moving points on the other actor's face, with independently timed blinks,
breathing, lip closures and laughs.

```bash
uv run --frozen python -m fableframe examples.sliding_boot.rehearsal renders/rehearsal.mp4 --size 360x640 --draft --jobs 4
```

### A second performance of The Sliding Boot

[Rematch](examples/sliding_boot/rematch.py) runs for the same 612 frames
as the original. The taller knights exchange a look before the drill.
In the last 57 frames, two close-ups show Brin trying to keep a straight
face as Tavi looks down at the boot and slowly joins in.

The same [drill](examples/sliding_boot/motion.py) sets the foot targets.
The red boot slides 15 cm and the blue boot stays on the mark. Both
performers use the same camera and clock for each replay. The boot inserts,
chalk, freeze frame, voice track and subtitles come from the original take.

A straight sword forced the wrist to bend as the arm extended. Each
[practice foil](examples/sliding_boot/fencing.py) has a grip angled
away from the blade. The guard follows the knuckles and the shield has a
two-point strap to clear the glove. To reuse a lunge, call
`k = rematch.drill(t, second)` with a time from zero to three seconds and
pass the result to `fencing.fencer(k, t, rematch.drill, 3.0)`. Use
`second=False` for Brin and `second=True` for Tavi.

The [scarf](examples/sliding_boot/silk.py) follows the actual shoulder
motion. Its two ends leave the knot at different angles and trail the body
through the lunge and recovery. Each simulation uses five steps per film
frame. The replays share the same trajectories, even when individual
frames render out of order. Calling `fencing.fencer(k, t)` without a
continuous take keeps the original bone animation.

```bash
uv run --frozen python -m fableframe examples.sliding_boot.rematch renders/rematch.mp4 --size 360x640 --draft --jobs 4
```

## The Bridge Upgrade

[Watch the finished short](films/The-Bridge-Upgrade.mp4) · [Shorts cover](films/The-Bridge-Upgrade-Cover.jpg) · [English subtitles](examples/hay_bridge/The-Bridge-Upgrade.en.srt)

*I asked AI to make this bridge prettier. Which wagon won’t make it across?*

Pip and Maple pull two loads of hay across a plain grey slab. A single click adds a stone gate. Both wagons get the same lens and the same stretch of road for the audience vote. The story is fictional, inspired by [@yourfavbuilder’s bridge prototype](https://x.com/yourfavbuilder/status/2139133573072326977).

The [trot](examples/hay_bridge/ponies.py) and [wheel rotation](examples/hay_bridge/wagons.py) follow distance along the road. The upper bale can stop independently of the axle, compress against the keystone and shed loose stems. The [river](examples/hay_bridge/brook.py) uses the engine’s water shader for sky and local reflections. Individual stems and a directional straw shader give the bales their texture.

The 1.5-second teaser and 22-second story make 564 distinct frames at 1080 × 1920 and 24 fps. Each frame integrates 10 to 15 shutter samples, for [5,917 samples across the film](benchmarks/README.md#the-bridge-upgrade-and-the-cost-of-the-comparison). The English narration, original score, ambience and effects were generated with OpenAI Sound, then edited and mixed in stereo at 48 kHz.

The covers for Test 663, The Sliding Boot and The Bridge Upgrade are separate illustrations made with OpenAI ImageGen using rendered frames from the respective films as references. Fableframe renders the cover for The Dullahan directly from its character models.

## The Firefly

Mira stops on a garden path and offers her hand to a passing firefly. This
[silent acting study](examples/firefly) runs for 7.5 seconds at 24 fps. Five
shots follow one uninterrupted performance. Try shot 3 for the landing and
shot 4 for the shift in focus from the insect to her eyes.

- [Performance](examples/firefly/performance.py) blends a distance-driven walk
  into a two-arm reach. Both soles settle before Mira leans in. Lumbar,
  thoracic and cervical joints share the turn. Her right fingertips rest on
  a satchel that swings from the belt with the thigh. The gaze leads the
  head. Both eyes converge on a [point on her palm](examples/firefly/hands.py)
  before picking up the insect again. Smaller glances follow the shell,
  wing base and light as they turn with the beetle.
  Mira holds her breath as it lands. Her shoulders, head and palm respond
  to her breathing at slightly different times. The wrist arcs out beside
  her cheek on takeoff, leaving the eyes and smile clear of the fingertips.
- [Portrait](examples/firefly/portrait.py) sculpts the face in head space.
  Curved corneas share one edge with the fleshy inner corners of the eyes.
  Both fold away under a blink. Short lower lashes and a longer upper fan
  follow the moving margins. Each eyebrow uses 61 surface pins to follow
  the forehead and the top of the eye socket. The outer lid and lip rings
  share their positions and normals with the moving face. A dental arch,
  tongue and recessed mouth become visible as the jaw opens. A continuous
  neck surface joins the jaw to the collar as the last camera rises with
  the firefly.
- [Costume](examples/firefly/costume.py) binds the coat to the moving torso,
  shoulder girdle and hips. Each sleeve bends as a single piece, gathering
  on the inside of the elbow. The [hand model](examples/firefly/hands.py)
  joins the fingers to the palm with three curved webs. Each nail follows
  the bent finger surface from cuticle to tip. Individual finger cues
  ripple through the hand as the beetle settles. Spring tracks drive the
  loose hair, hanging earrings and two scarf ends. The ribbons bend at
  constant centreline length.
- [Firelight](examples/firefly/firelight.py) moves a warm lamp with the
  beetle's abdomen. Alternating sets of three feet move between
  [surface pins](#keeping-a-point-on-the-skin) as the insect turns.
  The [garden](examples/firefly/garden.py) batches the foliage, stones,
  flowers and lanterns and caches the stationary geometry.

## Render on Linux

The tested setup uses Python 3.11 and GCC with OpenMP. The film captions use the Open Sans and DejaVu Sans Mono system fonts. Compact MP4 delivery additionally uses the system development packages for OpenH264 and VisualOn AAC. The first call compiles a shared library into `.cache/`. Only run scene modules you trust, as the renderer imports them as Python code.

```sh
# Debian 13. Only the second command is specific to MP4.
sudo apt install g++ fonts-open-sans fonts-dejavu-core
sudo apt install libopenh264-dev libvo-aacenc-dev
uv sync --frozen --python 3.11
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=4
export OMP_WAIT_POLICY=PASSIVE

# Render the Apache-licensed human armature study without the film assets.
uv run --frozen python -m fableframe examples.pose_study renders/pose.png --time 1

# Check the acting study, then inspect a single portrait with full lighting.
uv run --frozen python -m fableframe examples.firefly renders/study.mp4 --size 270x480 --draft --jobs 4
uv run --frozen python -m fableframe examples.firefly renders/mira.png --time 5.32

# Inspect the opening frame, or a shot without screen graphics.
uv run --frozen python -m fableframe examples.test663 renders/teaser.png --time 0
uv run --frozen python -m fableframe examples.test663 renders/brin.png --time 4.5 --clean-plate

# Check pacing at low resolution, then export both formats at the film settings.
uv run --frozen python -m fableframe examples.test663 renders/draft.mp4 --size 360x640 --fps 12 --draft --jobs 4
uv run --frozen python -m fableframe examples.test663 renders/Test-663.mp4 --master renders/Test-663.mov --jobs 4 --qp 16
uv run --frozen python -m fableframe examples.sliding_boot renders/The-Sliding-Boot.mp4 --master renders/The-Sliding-Boot.mov --jobs 4 --qp 16
uv run --frozen python -m fableframe examples.hay_bridge renders/The-Bridge-Upgrade.mp4 --master renders/The-Bridge-Upgrade.mov --jobs 4 --qp 14

# Export the lossless version alone, without any external codecs.
uv run --frozen python -m fableframe examples.test663 renders/Test-663.mov --jobs 4

# Run the renderer, character, timing and export tests.
uv run --frozen python -m unittest discover -s tests -v
```

The renderer caches lossless 3D frames under `renders/plates/`. Repeat the same command after an interruption to reuse completed frames. Changes to shared geometry, the renderer, frame size or sampling settings invalidate the affected plates. Test 663 tracks camera performances by shot. Editing [Brin's final reaction](examples/test663/reaction.py) reuses the first 514 frames and renders only the last 98. Title and audio changes can reuse the entire 3D pass. A still that appears repeatedly through the time map is scheduled once per distinct plate. Motion exposures keep their own subframe times. The encoder writes to a temporary file before replacing the requested output.

### Render controls

| Option | Effect |
| --- | --- |
| `--jobs 4` | Prepare plates with four processes and finish cached frames with up to four workers. Longer exposures start first. A bounded queue passes frames to the encoder in timeline order. The default is one job. |
| `--ss 2` | Render at twice the width and height for four spatial samples per output pixel. |
| `--samples 12` | Integrate twelve samples in linear RGB, each with its own subpixel offset and shutter time. |
| `--shutter 90` | Set a 90° shutter for one quarter of a frame of motion blur. Zero freezes the motion within each exposure. |
| `--indirect 12` | Trace twelve diffuse rays per nearby lighting probe and enable local glossy reflections. Zero uses the environment and screen-space occlusion. |
| `--draft` | Use a single pose, cheaper shadows and fewer lens samples. Explicit sampling options still apply. |
| `--shot 2` | Render only the second shot using the module's `CUTS`. Shot numbers start at one. |
| `--frames 48 72` | Render frames 48 through 71. Frame indices start at zero and the end is exclusive. |
| `--silent` | Omit the audio track. |
| `--cache DIR` | Choose the cache root. |

For a four-core budget, the commands above use one OpenMP thread per worker. Reduce `--jobs` on memory-constrained machines. A single still uses OpenMP directly. Parallel compositing requires an importable function whose output depends only on the current frame and time. Use one job for effects that rely on earlier frames. Fableframe compiles for the local x86 CPU by default. Set `FABLEFRAME_PORTABLE=1` before starting Python to turn off CPU-specific intrinsics. See the [benchmark](benchmarks/README.md) for a reproducible timing comparison. The [capacity probe](benchmarks/README.md#estimate-the-cost-of-a-new-render) estimates time and optional compute cost from full-resolution samples across all nine shots on the current machine.

Use `@thread_safe` from `fableframe.finish` on a compositor that can run
concurrently in one interpreter. The included films opt in. When all plates
in the requested range are ready, readers open separate images, keep the
already loaded compositor and pass RGB frames directly to the encoder.
This also works for clean plates. Avoid mutating shared caches or reading
changing files in a callback. For example, each title worker owns its own
FreeType faces. A missing plate during this pass stops the export.

Rendering new plates still uses isolated workers that verify source hashes
at startup. Unmarked overlays keep their separate processes. Start a new
production for source edits and pin the scene, audio and assets for the
duration of each run. See the [finishing measurements](benchmarks/README.md#finishing-prepared-frames).

### Review a cut

A partial render uses the same plate cache, shutter instants, animation and
title times as the full film. Both movie formats start at the corresponding
sample in the soundtrack. To check the wagon vote with its original sound,
use either command below. Both select the same 63 frames at 24 fps.

```sh
uv run --frozen python -m fableframe examples.hay_bridge renders/vote.mp4 --shot 8 --jobs 4
uv run --frozen python -m fableframe examples.hay_bridge renders/vote.mov --frames 276 339 --jobs 4
```

The [edit module](fableframe/edit.py) also maps a sequence of named shots
to source times. Expose `DURATION` and `CUTS` so that shutter samples stay
within each shot. In this example, `scene(t)` receives the original animation
time. The overlay and soundtrack follow the finished edit.

```python
from fableframe import Shot, Timeline

edit = Timeline(
    Shot("approach", duration=2),
    Shot("replay", duration=2, source=2, rate=-0.5),
    Shot("hold", duration=1, source=1, rate=0),
)
DURATION, CUTS = edit.duration, edit.cuts


def scene_time(t):
    return edit.at(t).source
```

For a camera that continues moving over a frozen character, call
`cue = edit.at(t)` inside `scene(t)` and skip the `scene_time` hook. Animate
the camera with `cue.local` and the character with `cue.source`.

### Share render work across machines

Use the same trusted scene, source revision, dependencies and render settings
on each machine. Run one of the first two commands on each worker. The two
machines can have independent caches. Copy the completed ZIPs to the finishing
machine and run the third command there.

```sh
uv run --frozen python -m fableframe examples.test663 renders/one.zip --part 1/2 --jobs 4
uv run --frozen python -m fableframe examples.test663 renders/two.zip --part 2/2 --jobs 4
uv run --frozen python -m fableframe examples.test663 renders/short.mp4 --jobs 4 --master renders/short.mov --from-parts renders/one.zip renders/two.zip
```

Each worker takes a share of the shutter samples. More expensive frames are
assigned first. Repeating the same command after an interruption reuses that
worker's finished plates. Keep the cache on persistent storage when a worker
can be interrupted. Workers only need the 3D dependencies. They produce
lossless PNGs and a manifest of SHA-256 checksums. The program performs no
network transfer and provisions no infrastructure.

Supply each part once, in any order. The finishing machine checks the complete
set, source and shot identifiers, PNG dimensions, decoding and checksums before
adding new plates to the cache. Use archives from trusted workers. A checksum
can detect a damaged transfer but cannot authenticate the sender. A conflicting
local plate is left in place. Use a fresh `--cache` directory to isolate a
different render. The final pass applies graphics in edit order and adds the
soundtrack once. Compare several complete exposures before combining renders.
Even two x86-64 hosts can produce [small differences in individual pixels](benchmarks/README.md#finishing-test-663-across-two-hosts).

### Prepare frames on AWS Lambda

The [optional worker](fableframe/lambda_frames) targets synchronous Python 3.12
Event Functions on Linux x86-64 in Stockholm. A request selects a single frame
in the packaged take. The function returns an RGB PNG directly. Graphics,
audio and final encoding stay on the local machine. Planning uses no AWS API.

```sh
# Local only. Check which frames in the first second are missing.
uv run --frozen python -m fableframe.lambda_frames examples.pose_study --frames 0 24
```

On an x86-64 Linux checkout with Git, uv and g++, add `--package renders/worker.zip`
to prepare a private ZIP without deploying it. The packager reads the pinned
Python 3.12 wheels, compiles the AVX2 renderer and PNG encoder without OpenMP,
and includes the selected production's tracked Python sources and dependencies.
Keep the ZIP private. Check [production rights](LICENSING.md) and review all
included source before uploading. The example above uses only the engine study.
An event cannot supply Python code, a scene name to import or a destination.

**A live run may incur charges.** Check [Lambda pricing](https://aws.amazon.com/lambda/pricing/),
the project's shared free tier and current outbound transfer rates before use.
The command below creates temporary resources. It needs a named, authenticated
profile with Lambda, IAM role creation and passing, cleanup, Free Tier read
and IAM Access Analyzer validation permissions. The worker itself has no attached
policies, public endpoint, triggers, provisioned capacity or bucket. It uses
2,048 MB of RAM and the included 512 MB of temporary storage. The 210-second
timeout accommodates complex full-HD exposures. A single reservation, including
initialization time and transfer, is under one US cent at the rates below.

```sh
# Live example. Replace the profile name. Reserve at most 5 US cents in this local journal.
uv run --frozen --with 'boto3[crt]>=1.42' python -m fableframe.lambda_frames examples.pose_study \
    --frames 0 24 --limit 4 --jobs 3 --run --profile YOUR_PROFILE \
    --ledger renders/study.cost --cents 5

# Reuse successful responses. Fill gaps and finish the edit locally.
uv run --frozen python -m fableframe examples.pose_study renders/study.mov --frames 0 24
```

Reuse the same local ledger for every batch under one allowance, even after
changing render settings. The dispatcher reserves a full invocation before
sending it. After a response, it uses billed milliseconds from the Lambda
report and the encoded response size, including a transport margin. A lost
response or missing report consumes the reservation. Automatic invocation
retries are disabled. The first call runs alone. An oversized PNG stays on
the local work list. Completed responses enter the normal cache only after
checking the take, frame, filename, digest, size, mode and PNG stream.

After a successful run the launcher prints the number of responses, total
payload bytes and billed GB-seconds for this batch, including its initial
test. These figures exclude any previous runs. A missing or ambiguous report
counts against the allowance at the full reservation and is excluded from
the measured compute time. The separate dollar estimate includes every run
that reused this journal. No raw Lambda reports are stored in the ledger.

The [cost model](fableframe/lambda_frames/dispatch.py) uses conservative
December 2026 Stockholm prices without free allowances or credits. This is
a local estimate before tax. AWS rates can change and this journal cannot
limit other activity or cap an AWS invoice. Keep a margin. The launcher
deletes the function and role and checks for their absence on normal exit
and handled failures. If the machine loses power or connectivity, verify
cleanup of the exact temporary name printed before launch.

## Check a soundtrack

The [peak meter](fableframe/media/peaks.py) checks 48 kHz, 16-bit mono or
stereo PCM WAV files without changing them. It reports the largest stored
sample in dBFS and estimates the peak between samples in dBTP by interpolating
at four times the original rate. A bright metallic hit can overload a player
even when every stored sample has headroom.

```sh
uv run --frozen python -m fableframe.media.peaks examples/dullahan/soundtrack.wav

# To protect a new mix, choose a fresh WAV destination.
uv run --frozen python -m fableframe.media.peaks renders/mix.wav \
    --output renders/mix-protected.wav --ceiling -2.1
```

With `--output` the limiter applies the same gain to both channels and
keeps the original timing. Quiet sections outside the gain envelope stay
unchanged. It measures the rounded copy again before saving and refuses
to overwrite an existing file. Set the scene's `AUDIO` to the new path
to use it. A lossy encode can raise peaks, so check the decoded result too.

## Movie export

The [native RGB encoder](fableframe/media/master.cpp) implements adaptive PNG prediction, LZ77 matching, canonical Huffman codes and checksums. The same encoder writes the renderer’s RGB plate cache. Every MOV frame is independently decodable, with 8 bits per RGB channel and no chroma subsampling. The audio track carries uncompressed stereo PCM. This path has no external video or audio codec dependency. It preserves the final composited RGB pixels and the prepared PCM samples. Expect large files.

To make a high-quality MP4 and a smaller upload copy together, use
`--also-mp4 QP PATH`. For example, render a single shot from The Dullahan with
the same mix and captions at both quality levels.

```sh
uv run --frozen python -m fableframe examples.dullahan renders/ward.mp4 \
  --shot 2 --jobs 4 --qp 14 --also-mp4 22 renders/ward-small.mp4
```

The exporter composites each picture once and feeds the same RGB bytes to
independent video encoders. It encodes the audio once, including trims and
encoder delay. Up to three extra MP4 destinations can share this pass and
an optional MOV master. Choose a distinct path and quantizer for each MP4.
A quantizer controls quality, so the file size depends on the shot. Use a
higher value to reduce the size. In Python the equivalent keyword argument
to `Production.video` is `copies=[(22, "renders/ward-small.mp4")]`.

The [compact encoder](fableframe/media/compact.cpp) converts RGB to limited-range Rec. 709 YUV 4:2:0 and calls OpenH264 for AVC High Profile and VisualOn for AAC LC. Use `--qp 18` for the default quality. Lower settings increase quality and file size. The exporter checks the finished AVC data rate and bursts against High Profile limits and raises the declared level when necessary. The codec libraries are separate dependencies with their own licensing terms. For headers in a custom installation, set `FABLEFRAME_CODEC_PREFIX` to its prefix and make both libraries available to the system linker.

Both formats use Fableframe's [movie writer](fableframe/media/isobmff.py). It interleaves audio and video, builds seek tables and accounts for AAC encoder delay. Use a 16-bit mono or stereo PCM WAV as `AUDIO`. The exporter converts it to 48 kHz stereo, adding silence or trimming to the frame count as needed. Supply a 48 kHz stereo file at the target duration for sample-exact master audio. Omit `AUDIO` or pass `--silent` for a video-only file.

## Author another shot

Create a Python module such as `orbit.py` in the project root.

```python
from math import cos, sin, tau

from fableframe import Camera, Lighting, Material, merge
from fableframe.geometry import ball, hoop

DURATION = 4
FPS = 24
SIZE = (1280, 720)


def scene(t):
    angle = tau * t / DURATION
    orb = ball((0, 0, 1), .52, "076fa9", Material.GEM, n=48)
    ring = hoop((0, 0, 1), .76, .05, "ffb933", Material.METAL,
                rot=(25, 30, 360 * t / DURATION))
    ground = ball((0, 0, -.26), (3, 3, .25), "495069", Material.STONE)
    camera = Camera((4 * sin(angle), -4 * cos(angle), 1.65), (0, 0, 1), lens=48)
    return merge([orb, ring, ground]), camera, Lighting()
```

Render it with `uv run --frozen python -m fableframe orbit renders/orbit.mp4`.

- Coordinates use Z up. Characters face negative Y. Rotations use degrees. The camera lens uses millimeters on a 36 mm long sensor dimension. Focus defaults to the target distance.
- Scatter repeated geometry with `leaf.instances(positions, rotations, scales, colors=tints)`. Supply an N × 3 array of world positions. Euler rotations in degrees, XYZ scales and linear RGB tints may be shared or individual rows. An N × 1 scale gives one size per copy. The result is a normal mesh, so each copy can cast shadows, reflect in water and receive a different tint. The batch reduces construction time while keeping every triangle.
- Use `surface`, `tube`, `rings`, `ball` and `hoop` to build meshes. Use `tubes` for a batch of identically subdivided sweeps with individual paths, thicknesses and colors. Hex colors are sRGB. Numeric lighting and color arrays use linear RGB. With `Material.WATER`, the tint describes the riverbed and the supplied normals steer reflections. Set indirect samples above zero for nearby geometry to appear in the surface. For `Material.STRAW`, align the V coordinate with the stalks.
- Use `track`, `ease` and `blink` from `fableframe.animation` for time-dependent poses. Each frame should be independently reproducible.
- Define `exposure(t)` to return a per-shot `Exposure(samples, shutter, indirect)`. List cut times in increasing order in `CUTS`. Both use output seconds. The integrator clamps shutter samples at each camera cut before applying the edit's time map.
- Optional module hooks include `scene_time(t)` to map the edit to shot time, `composite(image, t)` to draw overlays and `AUDIO` to supply a local audio file. List shared geometry dependencies in `SOURCES` as paths relative to the scene module.
- For independent shots, declare `SHOT_SOURCES` as one list of additional files per shot, including the first. Use an empty list for a shot with no extra inputs. A file can appear in several lists. For instance, `CUTS = (2.5,)` and `SHOT_SOURCES = (("wide.py",), ("close.py",))` put the frame at 2.5 seconds in the close-up. The [shot plan](examples/test663/scene.py) shows a longer edit. Include every dependency that can change the underlying 3D image. The cache reads declared files and does not infer dependencies from Python imports.
- The example separates [face animation](examples/test663/brin.py), [character geometry](examples/test663/cast.py), [environment](examples/test663/garden.py), [cards](examples/test663/cards.py) and [titles](examples/test663/titles.py).

## Camera moves

The [camera helpers](fableframe/camera.py) use the same lens and screen axes
as the native renderer. `orbit` takes the length of the long image side at
the subject in metres. Holding that length fixed while changing focal length
creates a dolly zoom. The subject can follow a moving joint.

```python
from fableframe import CameraTrack, orbit, project, pull_focus
from fableframe.animation import ease

size = (1080, 1920)
eyes, letter = (0, 0, 1.65), (0.18, -0.5, 1.42)
start = orbit(eyes, 1.5, -12, 4, lens=42, screen=(0.44, 0.35), size=size)
end = orbit(eyes, 0.85, 8, 2, lens=58, screen=(0.38, 0.34), size=size)
move = CameraTrack((0, start), (2, end))


def framing(t):
    camera = pull_focus(move.at(t), eyes, letter, ease(t, 0.8, 1.7))
    x, y, depth = project(camera, letter, size)
    return camera, (x, y, depth)
```

A camera track interpolates the eye and target with a continuous velocity,
takes the shortest roll between keys and interpolates lens and aperture on
a logarithmic scale. A camera with no focus setting follows its target.
Focus pulls use distance along the optical axis, interpolated in dioptres.
`project` and `unproject` convert between world positions and triples of
pixel X, pixel Y and axial depth. Pixel (0, 0) is at the centre of the top
left pixel. These functions also accept arrays of points.

## Character animation

The [human armature](fableframe/biped.py) has 179 joints. The film rigs extend it to 194 joints for Brin and 199 for King Mallow. Each actor has a spine, arm and leg twist controls, articulated hands and feet, facial controls and secondary motion for hair and costume pieces.

- Start with `human_skeleton(height=1.8).pose()`. Turn a joint with `turn` or solve a two-bone chain with `reach`. The [pose study](examples/pose_study.py) demonstrates planted feet, wrist tracking and a visible skeleton.
- Use `weight=0.0` through `1.0` on `reach` and `orient` to transition from a walk or a keyed pose. The two joints turn along their shortest local arcs. Bone lengths stay constant. The endpoint follows a curved path and reaches a feasible goal at full weight. Sample the starting pose afresh each frame for deterministic previews.
- For a planted foot or a hand holding a prop, call `pose.swivel("shoulder.R", "elbow.R", "wrist.R", -12)` after solving the limb. This turns the elbow around the shoulder-to-wrist axis by a relative angle in degrees. The wrist keeps its position and orientation, including the pose of every finger. The endpoints must be distinct.
- Let individual fingers lead or follow a gesture. With `fingers(pose, "R", 0.63, curls={"index": 0.0, "thumb": 0.2})`, three fingers close while the index points. Curls range from 0 to 1.
- Bind vertices to weighted joints with `skeleton.skin(mesh, weights)`, then call `deform(pose)`. Attach rigid equipment to `pose.matrix(joint)`.
- `mesh.deformed(mapping, mask=selection)` applies a smooth 3D deformation to a copy and carries each normal through the local inverse transpose. Supply a function that maps N × 3 coordinates to coordinates of the same shape. An optional boolean mask selects individual vertices. Choose a central difference `step` in mesh units smaller than the features being shaped. The default is 0.00001. Use nonsingular maps and cache static results. Mira's hair uses this to fit the curls under her headband.
- Use `mesh.deformed(mapping, chunk_size=16384)` when the mapping of one point is independent of every other point. Each call then sees at most 16,384 vertices. Keep the default for functions that use a global centre, per-vertex indices or precomputed arrays covering the entire selection. The [portrait benchmark](benchmarks/portrait.py) checks the fitted heads byte for byte.
- [Hair guides](fableframe/groom.py) carry the fiber frame along curved paths. The film also uses procedural eyelids, lips and an articulated jaw synchronized to the dialogue.

### Transfer a performance to another build

Create a skeleton with the new measurements. Fit each piece of clothing
once. Transfer the pose on every frame, then solve foot and hand contacts
at their world targets. For example, a longer arm should still grasp the
same hilt.

```python
from fableframe import Anatomy

tall = Anatomy(hip=0.98, knee=0.51, shoulder=1.54, neck=1.62, head=1.75).skeleton()
coat = original_coat.refit(tall)
pose = original_pose.retarget(tall)
pose.reach("shoulder.R", "elbow.R", "wrist.R", grip, elbow_guide)
frame = coat.deform(pose)
```

`Pose.retarget` matches names and preserves world rotations through different
parent chains. The root name must match. Added joints keep their local rest
orientation. The optional `travel` factor scales the root displacement from
its bind position. `Skin.refit` requires every skin anchor on the target rig.
Its optional `scale` multiplies each vertex's offset from its anchors, useful
for refitting hair to a smaller head. Both rigs must use Fableframe's model
axes. Inspect folds and volume after major changes in proportions. Refit
keeps the original shading normals.

### Contact with a tool

To plant a hammer face on a shield, express the point on the hammer in
wrist coordinates. The solver works back from that point to the wrist,
keeping the prop and fingers attached throughout the swing.

```python
contact = pose.reach_offset(
    "shoulder.R", "elbow.R", "wrist.R",
    shield_center, elbow_guide, offset=(0.08, -0.02, -0.42),
)
```

The target and elbow guide use world coordinates. The wrist keeps its
world orientation unless you pass a rotation matrix with `axes=`. A partial
`weight` blends the two arm joints locally and the wrist in world space.
The result is the actual point on the tool. Compare it with the requested
position to detect an unreachable target before placing sparks or decals.

### Fitted sleeves and joint folds

Use `fableframe.geometry.bend(points, direction, span=0.018, clearance=0.006)`
on a grid of 3D points in the parent bone's frame. Place the hinge at the
origin, with the upper arm along positive Z and the forearm along negative
Z. Supply the new forearm direction in that frame. The straight sections
meet a circular arc with a common tangent. The inside of the elbow gathers
along a shorter path than the outside. Pass the result to `surface` to
recompute the normals.

`span` sets the minimum distance from the joint to the straight sections
and `clearance` allows room for the inner fold. Both are positive lengths
in model units. Leave extra length on each side for thick fabric and tight
bends. The function handles swing only. Apply axial twist separately and
avoid a full 180-degree reversal where the fold plane is undefined.

`pose.axial_twist("wrist.L")` isolates local roll around +Z in degrees
even while the wrist bends. Use `reference=180` for gestures that cross
180 degrees, or the default zero for a palm moving through its neutral
position. An exact reversal of Z makes the twist ambiguous.
[Mira's sleeves](examples/firefly/costume.py) use the forearm twist
bone to turn the cuff and the fabric folds. The sampling rings stay
in place to avoid pulling triangles across the elbow crease.

### Follow-through

`SpringTrack` follows a target that moves in straight lines between timing
keys. Start with a low damping ratio for a loose ornament and raise it
towards 1 to reduce overshoot. The last target stays put while the spring
settles. Frequency is in Hz and key times are in seconds.

```python
from fableframe import SpringTrack

swing = SpringTrack((0, (0, 0)), (0.25, (8, -5)), (0.4, (0, 0)),
                    frequency=3.0, damping=0.37)
pitch, roll = swing.at(0.56)
angular_speed = swing.velocity(0.56)
```

Position and velocity are continuous through each target change. The
closed-form response supports scalar and vector keys. Each sample depends
only on the keys and time, so parallel workers can start on any frame.

### Loose fabric and pinned ribbons

Use a [`RibbonTrack`](fableframe/drape.py) for a scarf, a loose strap or
a plait. Supply equally spaced knot positions from one continuous take.
The native solver advances a chain under gravity, damping and bending
resistance, holding the first link against a guide. Build once outside
the frame loop. Shutter samples can arrive in any order.

```python
import numpy as np
from fableframe import RibbonTrack
from fableframe.geometry import tube, Material

t = np.arange(361) / 120
pins = np.column_stack((0.08 * np.sin(3*t), -0.14*t, 1.4 + 0.02*np.cos(5*t)))
tail = RibbonTrack(pins, (-0.6, 1, 0), rate=120, length=0.65,
                   acceleration=(-1, 2, -9.81), bend=0.44, drag=4.2)
path = tail.at(1.153)
cord = tube(path, 0.006, "9e2940", Material.FABRIC)
```

Rate is in samples per second. Length is in metres. Both the guide and
acceleration can vary per sample. Use `origin=` when sampling to pin the
strip to an exact animated point between input times. Its length stays
constant even when the directions change. Set `settle=0` for a straight
initial pose. The track describes a centreline. Shape the fabric around
it and check clearance against other objects in the shot.

Pass `spheres=[(x, y, z, radius), ...]` to keep free particles away from
a body. For moving shoulders, sample one set per knot position, giving
an array of shape `(samples, bodies, 4)`. Use the same coordinates as the
knot. Pad each radius for fabric width and solver error. The two points
at the knot remain fixed. These contacts are discrete and approximate.
Check the finished strips against the actual costume, especially during
fast turns and where two loose ends can cross.

### Walking with planted feet

```python
from fableframe import Walk, human_skeleton

rig = human_skeleton(1.72)
walk = Walk(rig, step=0.48, lift=0.07)


def blocking(t):
    distance = 1.12 * t
    pose = walk.at(distance, origin=(-0.5, 1, 0), heading=22)
    feet = walk.feet(distance, origin=(-0.5, 1, 0), heading=22)
    return pose, feet["R"].contact
```

[Walk](fableframe/walk.py) takes metres along a straight, level path. One
step advances half a cycle. The ankle rolls about the planted heel or toe.
Both legs share a pelvis height constrained by their reach. Sample any frame
independently, even in reverse. For each foot, `contact` is `"heel"`, `"flat"`,
`"toe"` or `None` in the air. Use a distance curve to vary speed and pause
during double support. Add upper-body acting after solving the walk.

At a stop, animate `plant` from 0 to 1 in both `walk.at` and `walk.feet`.
The heel and toe stay put as the rest of each sole rolls onto the floor.
Return it to zero before lifting a foot again. For weight transfer, pass
`balance=(0.035, 0.07)` to `walk.at` to move the hips 35 mm towards the
actor's left and 70 mm forward. The legs solve again with the same foot
targets, including on rotated paths.

### Rolling a modeled shoe

For a lunge or a stagger, set both foot marks directly. Build a `Sole`
from each rigid shoe in ankle coordinates. Hold the mark and yaw
constant during contact. A positive pitch rolls forward onto the toe.
A negative pitch rocks back onto the heel. Lift is the gap between the
lowest point of the rotated shoe and the level floor, in metres.

```python
from fableframe import Sole, Walk

legs = Walk(rig)
shoe = Sole(boot)
feet = {
    "R": shoe.at((-0.15, 0.21, 0), pitch=17, yaw=-13),
    "L": shoe.at((0.13, -0.28, 0), yaw=7),
}
legs.place(pose, feet, crouch=0.06)
```

`Sole` follows the lower outline of the actual tread as the support
changes. It assumes no sideways roll. `Walk.place` adjusts the existing
pose, lowering the root to keep both legs within reach. Do this before
solving hand contacts or aiming the eyes.

### Keeping a point on the skin

Use a [surface pin](fableframe/contact.py) to attach a small prop to a
triangle on a hand or costume. Cast once on the selected mesh in the
contact pose. Keep its vertex order when you skin it or change its shape.

```python
from fableframe import SurfacePin

pin = SurfacePin.cast(hand, fingertip, (0, 0, -1), reach=0.03)
if pin is not None:
    contact = pin.point(hand_in_next_pose)
```

The ray starts at `fingertip` in the same space as `hand`. It can hit
either side. The closest hit within `reach` supplies the three vertex
indices and their barycentric weights. The pin follows the original
surface point as the mesh bends. Use a new pin for each new footfall.

When binding a row of points, use a single native hierarchy for all the rays.

```python
roots = SurfacePin.cast_many(skin, follicle_starts, (0, 1, 0), reach=0.025)
hairline = [pin.point(posed_skin) for pin in roots if pin is not None]
```

Pass an N × 3 array of origins and either one direction or one per point.
The result keeps the input order, including a `None` for each miss.
A short reach lets Fableframe skip triangles outside the whole group's bounds.

### Checking for contact between props

```python
from fableframe import surface_contact

hit = surface_contact(hammer.moved(right_hand), shield.moved(left_hand))
if hit is not None:
    print("Contact in world space", hit)
```

Pass two meshes in the same space. The native check builds bounds over
the original triangles, including small details. It returns one shared
point, which can be a touch along an edge or an overlap of coplanar faces.
It skips zero-area triangles. A completely enclosed mesh can leave both
surfaces separate. Sample several times per frame for fast actions.
An impact between samples can still be missed.

### Face acting and dialogue

```python
from fableframe import Expression, VisemeTrack
from fableframe.animation import blink

speech = VisemeTrack((0, "rest"), (0.12, "MBP"), (0.20, "EE"), (0.36, "rest"))


def act(pose, t, target):
    lids = blink(t, 0.42, 2.71, duration=0.19, closing=0.36, hold=0.025)
    face = Expression(smile=0.5, brows=0.3, blink_left=lids,
                      blink_right=lids, mouth=speech.at(t))
    return face.apply(pose, target)
```

[Expression](fableframe/acting.py) turns each eye toward a world-space
target within a limited range. It also controls lids, brows, cheeks, jaw,
tongue and lip joints. Set the head pose first. The blink times mark the
first full closure. `hold` is part of `duration` in seconds. `closing` is
the fraction of the remaining time used for the downstroke.

Facial movements can overlap. Let `asymmetry` lift one brow and give
`smile_bias` a separate cue between −1 and 1. Positive values favour the
actor's left. Without a separate mouth cue the corners follow the brow
bias as before. Set `squint`, `furrow` and `flare` between 0 and 1 to
tighten both lids, bring the inner brows together and open the nostrils.
A full blink overrides the squint at both lid margins.

The [rehearsal](examples/sliding_boot/rehearsal.py) times Tavi's raised
brow before the suppressed smile. One mouth corner rises while the lips
stay sealed. In [Mira's performance](examples/firefly/performance.py) an
intake of breath moves the wings of the nose. These gestures drive the
joints and the deformed face. The ear shell has a recessed concha and a
rolled rim, with a clear path for each pendant.

Each speech cue supplies the time
of a mouth shape, in seconds. Use a named shape from `VISEMES` or a custom
`Mouth`. Speech timing is supplied by the animator.

For a sculpted expression, build `BlendShapes(neutral, smile=happy, blink=closed)`
from meshes with identical topology and vertex order. Call
`deform(smile=0.7, blink=0.2)` on that object. The new mesh interpolates
positions and normals while keeping the neutral UVs, colours and materials.

### Following another actor

If an actor already has a keyed expression, call `aim_eyes(pose, target)`
after the head turn to redirect only the two eyes. This preserves the
existing eyelid, brow, cheek and dialogue animation. With `None`, the eyes
look straight ahead relative to the head.

Use `GazeTrack` to choreograph quick changes of attention between moving
targets. Each cue gives the arrival time and target name. The optional third
value sets the travel time in seconds. The default is 0.085 seconds. Give
the head its own slower keys so the eyes can lead the turn.

```python
from fableframe import Expression, GazeTrack

look = GazeTrack((0, "grip"), (0.62, "partner", 0.104), (1.72, "grip"))
midpoint = (pose.point("eye.R") + pose.point("eye.L")) / 2
target = look.at(t, midpoint, {"grip": prop_position, "partner": other.point("eye.L")})
Expression(smile=0.36).apply(pose, target)
```

All positions must be in the same space. The eyes follow the current target
until the next transition starts. A smooth angular sweep and a change of
inverse distance move both eyes toward the same new point. Overlapping moves
are rejected. Place a third target along the way for opposite directions.
The face rig still limits rotations, so turn the head for large changes.

### Skin in close-up

Use `Material.COMPLEXION` to paint a face with two additional values per
vertex. Supply them as the `uv` argument of `surface`. The first value is
GGX roughness (0.08 to 0.85). A moist lip can use 0.18 while a cheek might
use 0.46. The second value controls transmission (0 to 1). Raise it over
the thin edges of an ear. Both values interpolate across the triangle.
Diffuse colour stays in linear RGB.

Key and sun shadow depths estimate the distance from the illuminated side
to the camera-facing surface. Thicknesses above 65 mm reject transmitted
light. This approximation cannot distinguish two very close objects from
one solid. Local lamps affect highlights and diffuse light. Skin diffusion
keeps the reflection and part of the outer colour sharp. The
[portrait](examples/firefly/portrait.py) carries these values and freckles
through expressions and matches the entire vertex at stitched seams.
`Material.SKIN` retains its existing procedural texture.

### Eye reflections

Use `Material.CORNEA` for a moving reflection. Set the iris centre to UV
`(0, 0)` and the outer rim to radius 1. Roll the optical normals across
the eye to control where highlights appear. Key, sun, point and local
lamps contribute separate highlights with the corresponding tint and
apparent size. A local lamp with shadow rays respects occluders. The
[portrait](examples/firefly/portrait.py) also compresses the inner UVs
to animate both pupils while keeping the iris rim fixed. `Material.EYE`
retains its fixed studio catchlights for existing shots.

## Local light and colour

```python
from fableframe import Lamp, Lighting, blackbody

lantern = Lamp((0.2, -0.5, 1.15), blackbody(2300, 0.41),
               radius=0.075, reach=1.9, shadow_rays=6)
window = Lamp((-2.0, -0.5, 2.8), (0.25, 0.48, 1.5),
              target=(0, 0, 1), beam=36, feather=0.45)
light = Lighting(ambient=0.45, lamps=(lantern, window))
```

Attach up to eight [local lamps](fableframe/lamps.py) to a lighting setup.
The radius softens the inverse-square falloff and sets the apparent size of
specular highlights. Reach fades illumination smoothly to zero. A target
turns the lamp into a spotlight. Beam is the full outer angle in degrees.
`blackbody(kelvin, power)` approximates a thermal emitter in linear sRGB and
scales its brightest channel to `power`.

Use zero shadow rays for fill light, one for a hard shadow or up to sixteen
to sample a disk facing the receiver. Shadowed lamps trace the full scene
even when diffuse bounce is off. This can add substantial time and memory.
Lamps contribute direct light and specular highlights. Their geometry and
visible glow are authored separately with emissive materials.

## Rendering model

The CPU renderer clips triangles at the near plane, interpolates attributes in perspective and tests each pixel against a depth buffer. Conservative 8 × 8 depth tiles let the rasterizer skip hidden surfaces. Two filtered shadow maps, screen-space occlusion, material shaders and optional local ray tracing light the scene. The ray hierarchy batches bounds and triangle tests where supported.

Skin diffusion, fiber highlights, mist, moving point lights and depth-tested emissive geometry are evaluated before the lens pass. The renderer integrates the shutter samples in linear light and applies the tone curve once. Reflections, skin scattering and optical blur are approximations. New characters and actions still require modeling and animation code.
