# SPDX-License-Identifier: Apache-2.0
"""Build a private, source-restricted Python 3.12 Lambda ZIP on Linux x86-64."""

import json
import os
import platform
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from .worker import configuration

ROOT = Path(__file__).resolve().parents[2]
CAST = ("test663", "sliding_boot", "firefly", "sparring")
# Never upload the checkout. The film packages have different rights.
SCENES = {
    "examples.pose_study": (),
    "examples.firefly": ("firefly",),
    "examples.hay_bridge": ("hay_bridge", "test663"),
    "examples.dullahan": ("dullahan", "firefly", "hay_bridge", "test663"),
    "examples.test663": ("test663",),
    "examples.sliding_boot": ("sliding_boot", "test663"),
    "examples.test663.encore": CAST,
    "examples.sliding_boot.rehearsal": CAST,
    "examples.sliding_boot.rematch": CAST,
    "examples.sparring": CAST,
}


def sources(scene):
    """Allow tracked source files from just the selected production and its dependencies."""
    packages = SCENES[scene]
    patterns = [
        "LICENSE",
        "NOTICE",
        "LICENSING.md",
        "fableframe/*.py",
        "fableframe/media/*.py",
        "fableframe/native/*.cpp",
        "fableframe/native/*.hpp",
        "examples/__init__.py",
    ]
    if scene == "examples.pose_study":
        patterns.append("examples/pose_study.py")
    for package in packages:
        patterns.extend((f"examples/{package}/*.py", f"examples/{package}/LICENSE"))
    files = subprocess.check_output(
        ["git", "ls-files", "-z", "--", *(":(glob)" + p for p in patterns)], cwd=ROOT
    )
    paths = {Path(os.fsdecode(f)) for f in files.split(b"\0") if f}
    paths.update(Path("fableframe/lambda_frames") / f for f in ("__init__.py", "worker.py"))
    for path in sorted(paths):
        source = ROOT / path
        if source.resolve() != source or not source.is_file():
            raise ValueError(f"Expected a regular source file: {path}")
        yield path


def dependencies(temp, target):
    """Resolve the target wheels against the project's pinned hashes, never the host environment."""
    requirements = temp / "requirements.txt"
    subprocess.run(
        [
            "uv",
            "export",
            "--frozen",
            "--no-emit-project",
            "--no-dev",
            "--format",
            "requirements-txt",
            "--output-file",
            requirements,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        cwd=ROOT,
    )
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--python-version",
            "3.12",
            "--python-platform",
            "x86_64-manylinux_2_28",
            "--target",
            target,
            "--only-binary=:all:",
            "--no-deps",
            "--require-hashes",
            "-r",
            requirements,
        ],
        check=True,
        cwd=ROOT,
    )


def native(target):
    # A worker renders one frame on a single CPU. Avoid host-specific ISA flags,
    # an OpenMP dependency and compiling inside the read-only Lambda runtime.
    flags = ["-std=c++17", "-shared", "-fPIC", "-O3", "-mavx2", "-s", "-Wl,-z,defs"]
    engine = target / "fableframe/native"
    media = target / "fableframe/media"
    compiler = os.environ.get("CXX", "g++")
    subprocess.run(
        [
            compiler,
            *flags,
            "-ffp-contract=off",
            "-fno-math-errno",
            "-fno-trapping-math",
            engine / "engine.cpp",
            "-o",
            engine / "renderer.so",
        ],
        check=True,
    )
    subprocess.run(
        [compiler, *flags, ROOT / "fableframe/media/master.cpp", "-o", media / "master.so"],
        check=True,
    )


def archive(root, dest):
    """Create a reproducible file order, with mode bits suitable for a non-owner runtime."""
    total = 0
    with ZipFile(dest, "x", compression=ZIP_DEFLATED) as out:
        for path in sorted(root.rglob("*")):
            name = path.relative_to(root)
            if path.is_symlink():
                raise ValueError("Unexpected symlink in the package")
            if not path.is_file() or name.parts[0] == "bin" or "__pycache__" in name.parts:
                continue
            total += path.stat().st_size
            if total > 250_000_000:
                raise ValueError("Package exceeds the uncompressed Lambda limit")
            info = ZipInfo(name.as_posix())
            info.external_attr = (stat.S_IFREG | 0o644) << 16
            out.writestr(info, path.read_bytes(), compress_type=ZIP_DEFLATED)
    if dest.stat().st_size > 50_000_000:
        raise ValueError("Package exceeds the direct Lambda upload limit")
    return total


def bundle(take, dest):
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("Use a Linux x86-64 build host for this worker")
    if dest.suffix.lower() != ".zip":
        raise ValueError("Expected a .zip package destination")
    dest.parent.mkdir(parents=True, exist_ok=True)
    spec = configuration(take)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        temp = Path(tmp).resolve()
        root = temp / "worker"
        dependencies(temp, root)
        for name in sources(spec["scene"]):
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, root / name)
        (root / "fableframe/lambda_frames/take.json").write_text(json.dumps(spec, sort_keys=True))
        native(root)
        path = temp / "worker.zip"
        total = archive(root, path)
        if configuration(take) != spec:
            raise RuntimeError("Sources changed during packaging")
        path.chmod(0o600)
        os.link(path, dest)
    return total
