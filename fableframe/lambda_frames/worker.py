# SPDX-License-Identifier: Apache-2.0
"""One synchronous invocation returns one clean, lossless frame.

The trusted scene and settings are fixed at packaging time. An event can
select a frame, never a module, path, output location or sample count.
"""

import base64
import json
import tempfile
from dataclasses import fields
from functools import lru_cache
from hashlib import sha256
from importlib import import_module
from pathlib import Path

from ..media.encoders import pack_rgb
from ..production import Production, Take

# Allow space for JSON, metadata and runtime escaping under the sync 6 MB limit.
MAX_PNG = 4_400_000
MAX_RESPONSE = 6_000_000
VERSION = "fableframe-lambda-v1"


def configuration(take):
    options = {f.name: getattr(take, f.name) for f in fields(take) if f.init and f.name != "scene"}
    return {"scene": take.scene.__name__, "take": take.cache_key(), "options": options}


def request(production, index):
    if type(index) is not int or not 0 <= index < production.take.count:
        raise ValueError("Invalid frame index")
    path = production.path(production.take.at(index))
    return {
        "version": VERSION,
        "scene": production.take.scene.__name__,
        "frame": index,
        "take": production.cache.name,
        "plate": path.name,
    }


def render(production, event):
    """Render without writing into the function package or retaining PNGs across requests."""
    if not isinstance(event, dict) or event != request(production, event.get("frame")):
        raise ValueError("The frame request does not match the packaged scene and settings")
    take = production.take
    t = take.at(event["frame"])
    frame = take.exposure(t).integrate(take, t)
    data = pack_rgb(frame.tobytes(), take.size)
    if len(data) > MAX_PNG:
        return {"request": event, "local": "oversize"}
    return {
        "request": event,
        "sha256": sha256(data).hexdigest(),
        "png": base64.b64encode(data).decode("ascii"),
    }


@lru_cache(maxsize=1)
def _production():
    # The package builder writes this file. No event-controlled imports.
    config = json.loads(Path(__file__).with_name("take.json").read_text())
    options = config["options"]
    options["size"] = tuple(options["size"])
    take = Take(import_module(config["scene"]), **options)
    # Only the empty directory is created. Encoding takes place in memory.
    production = Production(take, Path(tempfile.gettempdir()) / "fableframe")
    if production.cache.name != config["take"]:
        raise ValueError("The bundled source no longer matches the take")
    return production


def handler(event, context):
    """AWS handler name: fableframe.lambda_frames.worker.handler."""
    return render(_production(), event)
