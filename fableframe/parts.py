# SPDX-License-Identifier: Apache-2.0
"""Split a take across machines without a shared filesystem or a network service."""

import heapq
import json
import os
import tempfile
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_STORED, BadZipFile, ZipFile, ZipInfo

from PIL import Image

MANIFEST = "manifest.json"


def assignments(production, count):
    """Balance by shutter samples. A plate has the same owner on every host."""
    take = production.take
    unique = {}
    for i in range(take.count):
        t = take.at(i)
        unique.setdefault(production.path(t).name, (take.exposure(t).samples, i))
    if type(count) is not int or not 1 <= count <= len(unique):
        raise ValueError(f"Choose between 1 and {len(unique)} parts")
    # Ignore machine-local cache hits during scheduling. Otherwise two hosts
    # could both skip a frame, or both render it, after an interruption.
    available = [(0, i) for i in range(count)]
    groups = [[] for _ in range(count)]
    for samples, index in sorted(unique.values(), key=lambda item: -item[0]):
        load, slot = available[0]
        groups[slot].append(index)
        heapq.heapreplace(available, (load + samples, slot))
    return groups


def _header(production, number, count):
    return {
        "format": "fableframe-plates-v1",
        "take": production.cache.name,
        "part": number,
        "parts": count,
    }


def _paths(production, group):
    return [production.path(production.take.at(i)) for i in group]


def verify_plate(data, size):
    try:
        with Image.open(BytesIO(data), formats=["PNG"]) as image:
            if image.mode != "RGB" or image.size != size:
                raise ValueError("Plate format or dimensions do not match the take")
            image.verify()
        # A correct container checksum does not guarantee a decodable stream.
        with Image.open(BytesIO(data), formats=["PNG"]) as image:
            image.load()
    except (OSError, SyntaxError, Image.DecompressionBombError) as err:
        raise ValueError("Invalid PNG plate") from err


def write_part(production, destination, number, count, jobs=1):
    """Resume one part locally, then publish an ordinary, self-contained ZIP."""
    destination = Path(destination)
    if destination.suffix.lower() != ".zip":
        raise ValueError("A part needs a .zip destination")
    groups = assignments(production, count)
    if type(number) is not int or not 1 <= number <= count:
        raise ValueError(f"Part number must be between 1 and {count}")
    if type(jobs) is not int or jobs < 1:
        raise ValueError("Use a positive number of parallel jobs")
    group = groups[number - 1]
    plates = _paths(production, group)
    pending = [i for i, p in zip(group, plates, strict=True) if not p.is_file()]
    print(f"Part {number}/{count}, {len(plates)} plates, {len(pending)} to render", flush=True)
    if pending:
        work = production._render_pending(pending, min(jobs, len(pending)))
        for done, i in enumerate(work, start=1):
            if done % 12 == 0 or done == len(pending) or done == 1:
                print(f"Prepared {done}/{len(pending)} new plates (frame {i})", flush=True)
    destination.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        path = Path(temp) / "part.zip"
        with ZipFile(path, "w") as archive:
            checks = {}
            for plate in plates:
                data = plate.read_bytes()
                verify_plate(data, production.take.size)
                checks[plate.name] = sha256(data).hexdigest()
                # ZIP_STORED keeps the native PNG data. A fresh ZipInfo has
                # a fixed timestamp and no local directory or user metadata.
                archive.writestr(ZipInfo(plate.name), data)
            manifest = dict(_header(production, number, count), sha256=checks)
            archive.writestr(ZipInfo(MANIFEST), json.dumps(manifest, sort_keys=True))
        os.replace(path, destination)


def _read(archive, name, maximum):
    try:
        entry = archive.getinfo(name)
    except KeyError:
        raise ValueError(f"Missing part member {name}") from None
    if entry.compress_type != ZIP_STORED or entry.flag_bits & 1 or entry.file_size > maximum:
        raise ValueError("Expected bounded, unencrypted, stored ZIP entries")
    if entry.file_size != entry.compress_size:
        raise ValueError("Inconsistent part member size")
    return archive.read(entry)


def _receive(production, archive, groups, seen, staged):
    count = len(groups)
    limit = 1024 + 256 * max(map(len, groups))
    meta = json.loads(_read(archive, MANIFEST, limit))
    if not isinstance(meta, dict):
        raise ValueError("Invalid part manifest")
    number = meta.get("part")
    if type(number) is not int or not 1 <= number <= count or number in seen:
        raise ValueError("Missing or repeated part number")
    checks = meta.pop("sha256", None)
    if meta != _header(production, number, count) or not isinstance(checks, dict):
        raise ValueError("Incomplete set of parts or incompatible take")
    seen.add(number)
    paths = _paths(production, groups[number - 1])
    expected = {p.name for p in paths}
    names = archive.namelist()
    if set(checks) != expected or set(names) != {MANIFEST, *expected} or len(names) != len(paths) + 1:
        raise ValueError("Wrong plate list for this shot revision or part")
    width, height = production.take.size
    for target in paths:
        # Only the local take supplies file paths. Never extract archive names.
        raw = _read(archive, target.name, 65536 + 9 * width * height)
        if sha256(raw).hexdigest() != checks[target.name]:
            raise ValueError(f"Plate checksum mismatch for {target.name}")
        verify_plate(raw, production.take.size)
        if target.is_file():
            if target.read_bytes() != raw:
                raise ValueError(f"Conflicting local plate {target.name}. Choose a fresh --cache.")
        else:
            (staged / target.name).write_bytes(raw)


def receive_parts(production, sources):
    """Validate all parts before adding any plates to the local cache."""
    sources = tuple(sources)
    groups = assignments(production, len(sources))
    seen = set()
    with tempfile.TemporaryDirectory(dir=production.cache) as temp:
        staged = Path(temp)
        for path in sources:
            try:
                with ZipFile(path) as archive:
                    _receive(production, archive, groups, seen, staged)
            except (BadZipFile, TypeError, ValueError, RecursionError) as err:
                raise ValueError(f"Invalid frame archive {path}: {err}") from err
        for plate in staged.iterdir():
            # A concurrent producer must never lose a completed local plate.
            target = production.cache / plate.name
            try:
                os.link(plate, target)
            except FileExistsError:
                if target.read_bytes() != plate.read_bytes():
                    raise ValueError(f"Conflicting concurrent plate {target.name}") from None
    print(f"Verified {sum(map(len, groups))} plates from {len(sources)} parts", flush=True)
