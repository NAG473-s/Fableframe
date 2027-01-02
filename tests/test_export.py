# SPDX-License-Identifier: Apache-2.0
"""Read back sample tables and independently decode lossless frames."""

import struct
import tempfile
import unittest
import wave
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

from fableframe import FrameRange
from fableframe.media import export, soundtrack
from fableframe.media.encoders import Compact, high_profile_level, nal_units, pack_rgb
from fableframe.media.isobmff import Track
from fableframe.production import Take


def atoms(blob, kind):
    result = []
    cursor = 0
    while cursor < len(blob):
        length, tag = struct.unpack_from(">I4s", blob, cursor)
        header = 8
        if length == 1:
            length = struct.unpack_from(">Q", blob, cursor + 8)[0]
            header = 16
        if length < header or cursor + length > len(blob):
            raise ValueError(f"Bad atom size for {tag!r}")
        if tag == kind:
            result.append(blob[cursor + header : cursor + length])
        cursor += length
    return result


def locate(blob, *path):
    for tag in path:
        (blob,) = atoms(blob, tag)
    return blob


def table(track):
    return locate(track, b"mdia", b"minf", b"stbl")


def entries(blob, fmt="I"):
    n = struct.unpack_from(">I", blob, 4)[0]
    return struct.unpack(">" + fmt * n, blob[8:])


def frames(count, size):
    rng = np.random.default_rng(42)
    for _ in range(count):
        yield Image.fromarray(rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8))


def make_wave(path, n=12000):
    x = np.arange(n * 2, dtype="<i2").tobytes()
    with wave.open(str(path), "wb") as w:
        w.setparams((2, 2, 48000, n, "NONE", "NONE"))
        w.writeframes(x)
    return x


class Master(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.src = self.root / "test.wav"
        self.pcm = make_wave(self.src)
        self.take = Take(SimpleNamespace(DURATION=0.25), (96, 64), 12)
        self.pictures = list(frames(3, self.take.size))

    def test_jpeg_and_png_cli_deliveries_share_a_lossless_plate(self):
        from PIL.JpegImagePlugin import get_sampling

        from fableframe.__main__ import main

        target = self.root / "stills"
        cache = self.root / "plates"
        for name in ("first.JPEG", "second.jpg", "last.png"):
            path = target / name
            args = [
                "fableframe",
                "examples.pose_study",
                str(path),
                "--time",
                "0.5",
                "--size",
                "96x64",
                "--draft",
                "--cache",
                str(cache),
            ]
            with patch("sys.argv", args), patch("sys.stdout"):
                main()
            (plate,) = cache.rglob("*.png")
            with Image.open(plate) as source, Image.open(path) as output:
                self.assertEqual(source.format, "PNG")
                self.assertEqual(output.size, (96, 64))
                output.load()
                if path.suffix == ".png":
                    self.assertEqual(output.format, "PNG")
                    self.assertEqual(source.tobytes(), output.tobytes())
                else:
                    self.assertEqual(output.format, "JPEG")
                    self.assertEqual(get_sampling(output), 0)
                    error = np.abs(np.asarray(source, dtype=int) - np.asarray(output))
                    self.assertLess(float(error.mean()), 5)
        self.assertEqual((target / "first.JPEG").read_bytes(), (target / "second.jpg").read_bytes())

    def test_jpeg_rejects_transparency_and_preserves_a_previous_cover_on_failure(self):
        from fableframe.__main__ import write_still

        path = self.root / "existing.jpg"
        path.write_bytes(b"previous")
        with self.assertRaisesRegex(ValueError, "RGB"):
            write_still(path, self.pictures[0].convert("RGBA"))
        with self.assertRaisesRegex(ValueError, "jpeg"):
            write_still(path.with_suffix(".gif"), self.pictures[0])
        with patch.object(Image.Image, "save", side_effect=OSError), self.assertRaises(OSError):
            write_still(path, self.pictures[0])
        self.assertEqual(path.read_bytes(), b"previous")
        self.assertEqual(set(self.root.iterdir()), {self.src, path})

    def test_png_filters_and_blocks(self):
        # Include flat images, long runs, a gradient and uncompressible data
        # crossing multiple independent compression slices.
        data = [
            np.full((1, 1, 3), 255, np.uint8),
            np.zeros((768, 128, 3), np.uint8),
            np.arange(600 * 700 * 3, dtype=np.uint8).reshape((600, 700, 3)),
            np.array(next(frames(1, (471, 312)))),
        ]
        for picture in data:
            h, w, _ = picture.shape
            compressed = pack_rgb(picture.tobytes(), (w, h))
            with Image.open(BytesIO(compressed)) as independent:
                independent.verify()
            with Image.open(BytesIO(compressed)) as decoded:
                self.assertEqual(decoded.tobytes(), picture.tobytes())

    def test_scanline_and_code_boundaries(self):
        # Exercise first rows, all short channel tails and overlapping
        # back-references near the 32 KiB dictionary boundary.
        rng = np.random.default_rng(349)
        for width, height in [
            (1, 257),
            (2, 31),
            (11, 1),
            (74, 321),
            (10923, 8),
            (32770, 2),
        ]:
            with self.subTest(width=width, height=height):
                data = rng.integers(0, 256, (height, width * 3), dtype=np.uint8)
                if width > 32768:
                    for src, length, distance in (
                        (0, 258, 32768),
                        (512, 257, 32767),
                        (1024, 228, 24577),
                    ):
                        dest = src + distance
                        data[0, dest : dest + length] = data[0, src : src + length]
                if height > 2:
                    data[1] = data[0]
                    data[2] = np.roll(data[0], -2)
                    data[3] = 0
                packet = pack_rgb(data.tobytes(), (width, height))
                with Image.open(BytesIO(packet)) as decoded:
                    self.assertEqual(decoded.size, (width, height))
                    self.assertEqual(decoded.tobytes(), data.tobytes())

    def test_master_round_trip(self):
        location = self.root / "show.mov"
        with patch("fableframe.media.Compact", side_effect=AssertionError):
            export(self.take, self.pictures, location, self.src)
        data = location.read_bytes()
        self.assertLess(data.index(b"moov"), data.index(b"mdat"))
        video, audio = atoms(locate(data, b"moov"), b"trak")
        v, a = table(video), table(audio)
        self.assertIn(b"png ", locate(v, b"stsd"))
        self.assertIn(b"sowt", locate(a, b"stsd"))
        self.assertEqual(entries(locate(v, b"stts"), "II"), (3, 1000))
        self.assertEqual(entries(locate(a, b"stts"), "II"), (12000, 1))
        offsets = entries(locate(v, b"stco"))
        sizes = entries(locate(v, b"stsz")[4:])
        for off, size, im in zip(offsets, sizes, self.pictures, strict=True):
            with Image.open(BytesIO(data[off : off + size])) as decoded:
                self.assertEqual(decoded.tobytes(), im.tobytes())
        pcm = b"".join(data[p : p + 16000] for p in entries(locate(a, b"stco")))
        self.assertEqual(pcm, self.pcm)

    def test_trimmed_master_preserves_original_samples(self):
        location = self.root / "tail.mov"
        span = FrameRange(1, 3)
        export(self.take, self.pictures[1:], location, self.src, span=span)
        data = location.read_bytes()
        video, audio = atoms(locate(data, b"moov"), b"trak")
        v, a = table(video), table(audio)
        self.assertEqual(entries(locate(v, b"stts"), "II"), (2, 1000))
        self.assertEqual(entries(locate(a, b"stts"), "II"), (8000, 1))
        offsets = entries(locate(a, b"stco"))
        self.assertEqual(b"".join(data[start : start + 16000] for start in offsets), self.pcm[16000:])

    def test_adjacent_edits_preserve_pcm_at_fractional_sample_boundaries(self):
        take = Take(SimpleNamespace(DURATION=1), self.take.size, 29)
        source = make_wave(self.src, n=48000)
        pieces = []
        for n in range(29):
            dest = self.root / "frame.mov"
            export(take, self.pictures[:1], dest, self.src, span=FrameRange(n, n + 1))
            blob = dest.read_bytes()
            _, audio = atoms(locate(blob, b"moov"), b"trak")
            (start,) = entries(locate(table(audio), b"stco"))
            count, tick = entries(locate(table(audio), b"stts"), "II")
            self.assertEqual(tick, 1)
            pieces.append(blob[start : start + 4 * count])
        self.assertEqual(b"".join(pieces), source)

    def test_audio_seek_matches_non_integral_resampling(self):
        for rate in (8000, 44100, 48000, 96000, 192000):
            with wave.open(str(self.src), "wb") as w:
                w.setparams((1, 2, rate, 0, "NONE", "NONE"))
                w.writeframes(
                    np.random.default_rng(rate).integers(-900, 900, rate // 3, dtype="<i2").tobytes()
                )
            full = soundtrack(self.src, 24000)
            for start in (0, 13, 7267, 15768, 20947):
                actual = soundtrack(self.src, 3053, start=start)
                self.assertEqual(actual, full[4 * start : 4 * (start + 3053)])

    def test_transactional_output(self):
        dst = self.root / "show.mov"
        dst.write_bytes(b"old")
        with self.assertRaises(ValueError):
            export(self.take, self.pictures[:1], dst)
        self.assertEqual(dst.read_bytes(), b"old")
        with self.assertRaises(ValueError):
            export(self.take, self.pictures, dst, master=dst)
        with self.assertRaises(ValueError):
            export(self.take, [Image.new("RGBA", self.take.size)], dst)
        self.assertEqual(dst.read_bytes(), b"old")

    def test_level_follows_bitrate_and_preserves_picture_constraints(self):
        self.assertEqual(high_profile_level(9, [100] * 24, 24), 9)
        self.assertEqual(high_profile_level(10, [600] * 24, 24), 9)
        # 32 Mbit/s at 25 fps exceeds the High Profile level 4.0 rate.
        self.assertEqual(high_profile_level(40, [160000] * 25, 25), 41)
        self.assertEqual(high_profile_level(40, [125000] * 25, 25), 40)
        self.assertEqual(high_profile_level(42, [1024] * 120, 60), 42)
        # Three big frames cannot share the smaller coded picture buffer.
        self.assertEqual(high_profile_level(40, [1500000] * 3 + [100] * 100, 24), 41)
        self.assertEqual(high_profile_level(40, ([1500000] + [100] * 33) * 3, 24), 40)
        with self.assertRaises(ValueError):
            high_profile_level(40, [10000000], 30)

    def test_configuration_updates_both_level_fields(self):
        encoder = Compact.__new__(Compact)
        encoder.fps = 25
        encoder.sps = bytes.fromhex("67 64 0c 28 ac 2b")
        encoder.pps = bytes.fromhex("68 ce 0f c8")
        original = encoder.config()
        config = encoder.config([160000] * 25)
        self.assertEqual(config[3], 41)
        self.assertEqual(config[8:12], bytes.fromhex("67 64 0c 29"))
        self.assertEqual([i for i, (a, b) in enumerate(zip(original, config)) if a != b], [3, 11])
        self.assertEqual(encoder.config([50000] * 25), original)

    def test_compact_and_master_share_a_pass(self):
        mp4, mov = self.root / "compact.mp4", self.root / "master.mov"
        export(self.take, iter(self.pictures), mp4, self.src, master=mov)
        data = mp4.read_bytes()
        self.assertIn(b"avc1", locate(data, b"ftyp"))
        video, audio = atoms(locate(data, b"moov"), b"trak")
        v, a = table(video), table(audio)
        self.assertIn(b"avcC", locate(v, b"stsd"))
        self.assertIn(b"mp4a", locate(a, b"stsd"))
        self.assertEqual(entries(locate(v, b"stts"), "II"), (3, 1000))
        units, tick = entries(locate(a, b"stts"), "II")
        self.assertEqual((units, tick), (14, 1024))
        edit = locate(audio, b"edts", b"elst")
        self.assertEqual(struct.unpack_from(">QQ", edit, 8), (12000, 1600))
        for i, (p, n) in enumerate(
            zip(entries(locate(v, b"stco")), entries(locate(v, b"stsz")[4:]), strict=True)
        ):
            types = {kind for kind, _ in nal_units(data[p : p + n])}
            self.assertIn(1 if i else 5, types)
        self.assertEqual(len(atoms(locate(mov.read_bytes(), b"moov"), b"trak")), 2)

    def test_combined_matches_independent_movies(self):
        for audio in (self.src, None):
            with self.subTest(audio=bool(audio)):
                pair = self.root / "together.mp4", self.root / "together.mov"
                export(self.take, iter(self.pictures), pair[0], audio, master=pair[1], qp=16)
                for path in pair:
                    single = self.root / ("single" + path.suffix)
                    export(self.take, iter(self.pictures), single, audio, qp=16)
                    self.assertEqual(path.read_bytes(), single.read_bytes())

    def test_mp4_copies_share_the_composite_and_aac_clock(self):
        for audio in (self.src, None):
            with self.subTest(audio=bool(audio)):
                events = []

                def once():
                    for i, picture in enumerate(self.pictures):
                        events.append(i)
                        yield picture

                primary = self.root / "hq.mp4"
                copies = [(20, self.root / "small.MP4"), (27, self.root / "review.mp4")]
                lossless = self.root / "source.mov"
                calls = []
                real = Compact.access_unit

                def access_unit(codec, unit):
                    calls.append(codec)
                    return real(codec, unit)

                with patch.object(Compact, "access_unit", access_unit):
                    export(self.take, once(), primary, audio, qp=18, copies=copies, master=lossless)
                self.assertEqual(events, [0, 1, 2])
                self.assertEqual(len(calls), 14 if audio else 0)
                self.assertLessEqual(len(set(calls)), 1)
                for q, path in [(18, primary), *copies, (18, lossless)]:
                    one = self.root / ("separate" + path.suffix)
                    export(self.take, iter(self.pictures), one, audio, qp=q)
                    self.assertEqual(one.read_bytes(), path.read_bytes())

    def test_mp4_copies_keep_trim_and_padding_synchronized(self):
        span = FrameRange(1, 3)
        primary, second = self.root / "original.mp4", self.root / "copy.mp4"
        export(self.take, self.pictures[1:], primary, self.src, copies=((25, second),), span=span)
        independent = self.root / "single.mp4"
        export(self.take, self.pictures[1:], independent, self.src, qp=25, span=span)
        self.assertEqual(second.read_bytes(), independent.read_bytes())
        for path in (primary, second):
            _, audio = atoms(locate(path.read_bytes(), b"moov"), b"trak")
            self.assertEqual(
                struct.unpack_from(">QQ", locate(audio, b"edts", b"elst"), 8), (8000, 1600)
            )

    def test_reject_conflicting_outputs_before_reading_any_frames(self):
        primary = self.root / "main.mp4"
        small = self.root / "review.mp4"
        alias = self.root / "link.mp4"
        alias.symlink_to(primary)

        def unopened():
            raise AssertionError("Unexpected frame read")
            yield

        for copies in (
            [(19, primary)],
            [(19, alias)],
            [(20, small), (19, small)],
            [(18, small)],
            [(0, small)],
            [(52, small)],
            [(True, small)],
            [(2.5, small)],
            [(22, self.root / "other.mov")],
            [(19, small), (19, self.root / "another.mp4")],
            [(i + 20, self.root / f"{i}.mp4") for i in range(4)],
            [(19,)],
            "x",
        ):
            with self.subTest(copies=copies), self.assertRaises(ValueError):
                export(self.take, unopened(), primary, copies=copies)
        with self.assertRaises(ValueError):
            export(self.take, unopened(), self.root / "one.mov", copies=[(20, small)])
        with self.assertRaises(ValueError):
            export(self.take, unopened(), primary, small, copies=[(20, small)])
        self.assertFalse(primary.exists())
        self.assertFalse(small.exists())

    def test_failed_secondary_encoder_preserves_every_previous_movie(self):
        primary = self.root / "main.mp4"
        extra = self.root / "review.mp4"
        master = self.root / "main.mov"
        files = (primary, extra, master)
        for file in files:
            file.write_bytes(file.name.encode())
        original = Compact.picture

        def fail_in_copy(codec, rgb):
            if codec.audio is None:
                raise RuntimeError("secondary encoder failed")
            return original(codec, rgb)

        with (
            patch.object(Compact, "picture", fail_in_copy),
            self.assertRaisesRegex(RuntimeError, "secondary encoder failed"),
        ):
            export(
                self.take, iter(self.pictures), primary, self.src, copies=[(24, extra)], master=master
            )
        self.assertEqual(set(self.root.iterdir()), {self.src, *files})
        for file in files:
            self.assertEqual(file.read_bytes(), file.name.encode())

    def test_cli_copies_validate_before_render_and_reach_the_writer(self):
        from fableframe.__main__ import main

        args = [
            "fableframe",
            "examples.pose_study",
            str(self.root / "take.mp4"),
            "--also-mp4",
            "24",
            str(self.root / "take.mp4"),
        ]
        with (
            patch("sys.argv", args),
            patch("fableframe.__main__.Production") as cls,
            patch("sys.stderr"),
            self.assertRaises(SystemExit) as exc,
        ):
            main()
        self.assertEqual(exc.exception.code, 2)
        cls.return_value.prepare.assert_not_called()
        args[-1] = str(self.root / "preview.mp4")
        with patch("sys.argv", args), patch("fableframe.__main__.Production") as cls:
            main()
        self.assertEqual(
            cls.return_value.video.call_args.kwargs["copies"], [(24, self.root / "preview.mp4")]
        )

    def test_failed_background_master_keeps_both_previous_files(self):
        mp4, mov = self.root / "saved.mp4", self.root / "saved.mov"
        mp4.write_bytes(b"old delivery")
        mov.write_bytes(b"old master")
        with (
            patch("fableframe.media.pack_rgb", side_effect=RuntimeError("test failure")),
            self.assertRaisesRegex(RuntimeError, "test failure"),
        ):
            export(self.take, self.pictures, mp4, self.src, master=mov)
        self.assertEqual(mp4.read_bytes(), b"old delivery")
        self.assertEqual(mov.read_bytes(), b"old master")
        self.assertEqual(set(self.root.iterdir()), {mp4, mov, self.src})

    def test_audio_padding_and_trimming(self):
        self.assertEqual(soundtrack(self.src, 12003), self.pcm + bytes(12))
        self.assertEqual(soundtrack(self.src, 37), self.pcm[:148])
        with wave.open(str(self.src), "wb") as w:
            w.setparams((1, 2, 24000, 3, "NONE", "NONE"))
            w.writeframes(struct.pack("<hhh", 0, 16, 32))
        expected = np.repeat(np.array([0, 8, 16, 24, 32, 32, 0], "<i2"), 2)
        self.assertEqual(soundtrack(self.src, 7), expected.tobytes())

    def test_large_offsets_and_invalid_packets(self):
        track = Track(24, 1, offsets=[2**33], chunks=[1], sizes=[32], count=1)
        self.assertEqual(entries(locate(track.index(b""), b"stbl", b"co64"), "Q"), (2**33,))
        for data in (b"\x00", bytes(4), b"\x00\x00\x00\x05\x61"):
            with self.assertRaises(ValueError):
                list(nal_units(data))
