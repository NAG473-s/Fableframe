# Fableframe

Fableframe is a scriptable 3D animation studio. An author writes a scene in Python, poses its characters and specifies camera moves in seconds. A custom C++17 CPU rasterizer renders the geometry. FFmpeg encodes the resulting frames and audio. No Blender installation, display or GPU is required.

## License

The **Fableframe engine**, tools, tests and documentation are available under
[Apache 2.0](LICENSE). The [Test 663 production files](examples/test663/LICENSE)
and [finished films](films/LICENSE) are separately reserved. See the
[licensing guide](LICENSING.md) for the scope of each notice.

## Test 663

[Watch the finished short](films/Test-663.mp4) · [Read the shot plan](examples/test663/scene.py)

All 662 tests passed. A knight has one hit point left and two overlapping cards. Which one heals the knight?

The vertical short has a 1.5-second cold open and a 24-second story. The master is 810 × 1440 at 24 fps with 48 kHz stereo audio. The code creates the characters, props, set and card art procedurally. The cursor and captions are composited after the 3D pass. The original instrumental score, two English voice performances and sound effects were generated with OpenAI Sound, then trimmed, timed and mixed into the included FLAC.

## Render on Linux

The tested setup uses Python 3.11, GCC with OpenMP, FFmpeg with libx264 and AAC, and the Open Sans and DejaVu Sans Mono system fonts. The first call compiles a shared library into `.cache/`. Only run scene modules you trust, as the renderer imports them as Python code.

```sh
uv sync --frozen --python 3.11
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=4

# Render the Apache-licensed human armature study without the film assets.
uv run --frozen python -m fableframe examples.pose_study renders/pose.png --time 1

# Inspect the opening frame, or a shot without screen graphics.
uv run --frozen python -m fableframe examples.test663 renders/teaser.png --time 0
uv run --frozen python -m fableframe examples.test663 renders/brin.png --time 4.5 --clean-plate

# Check pacing at low resolution, then produce the master.
uv run --frozen python -m fableframe examples.test663 renders/draft.mp4 --size 360x640 --fps 12 --draft
uv run --frozen python -m fableframe examples.test663 renders/Test-663.mp4

# Run the renderer, character, timing and export tests.
uv run --frozen python -m unittest discover -s tests -v
```

The renderer caches lossless 3D frames under `renders/plates/`. Repeat the same command after an interruption to reuse completed frames. Changing the camera or model sources, sampling or resolution starts a new cache. Title and audio changes can reuse the same 3D frames. The encoder writes to a temporary file before replacing the requested output.

Use `--ss 2` for four subpixel samples per output pixel. Larger frames and more samples increase memory use and render time. `--silent` omits audio and `--cache` selects a different cache root.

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
- Use `surface`, `tube`, `rings`, `ball` and `hoop` to build meshes. Hex colors are sRGB. Numeric lighting and color arrays use linear RGB.
- Use `track`, `ease` and `blink` from `fableframe.animation` for time-dependent poses. Each frame should be independently reproducible.
- Optional module hooks include `scene_time(t)` to map the edit to shot time, `composite(image, t)` to draw overlays and `AUDIO` to supply a local audio file. List geometry dependencies in `SOURCES` as paths relative to the scene module when a project spans multiple files.
- The example separates [face animation](examples/test663/brin.py), [character geometry](examples/test663/cast.py), [environment](examples/test663/garden.py), [cards](examples/test663/cards.py) and [titles](examples/test663/titles.py).

## Rendering model

The engine clips triangles at the near plane, interpolates attributes in perspective and tests each pixel against a depth buffer. Two filtered shadow maps, screen-space ambient occlusion, dedicated material shaders, a depth-dependent lens blur, bloom and tone mapping produce the final lighting. These are real-time graphics techniques implemented on the CPU. Reflections, skin scattering and optical blur are approximations. Character rigs use procedural poses and facial surfaces. New characters and actions require modeling and animation code.
