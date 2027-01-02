# SPDX-License-Identifier: Apache-2.0
"""Streaming QuickTime and ISO BMFF writer for constant-cadence animation.

One packet per display frame, without picture reordering. Chunks interleave
audio with pictures. The tables and offset types are finalized at close.
"""

from dataclasses import dataclass, field
from functools import partial
from itertools import groupby
from math import lcm
from struct import pack

u16 = partial(pack, ">H")
u32 = partial(pack, ">I")
u64 = partial(pack, ">Q")
MATRIX = pack(">9I", 65536, 0, 0, 0, 65536, 0, 0, 0, 1 << 30)
RATE = 48000
CHANNELS = 2
FRAME_BYTES = CHANNELS * 2


def box(tag, *parts):
    if len(tag) != 4:
        raise ValueError(f"Invalid movie atom {tag!r}")
    return b"".join((u32(8 + sum(map(len, parts))), tag, *parts))


def full(tag, *parts, flags=0, version=0):
    return box(tag, u32((version << 24) | flags), *parts)


def table(tag, values):
    return full(tag, u32(len(values)), b"".join(values))


def descriptor(tag, payload):
    """Variable-length MPEG-4 Systems descriptor."""
    n = len(payload)
    head = [n & 127]
    while n > 127:
        n >>= 7
        head.insert(0, 128 | (n & 127))
    return bytes([tag, *head]) + payload


def audio_entry(master):
    common = pack(">6xH8xHH4xI", 1, CHANNELS, 16, RATE << 16)
    if master:
        return box(b"sowt", common)
    # AAC LC, 48 kHz, stereo, 1024 samples per access unit.
    config = descriptor(5, u16((2 << 11) | (3 << 7) | (CHANNELS << 3)))
    decoder = descriptor(4, b"\x40\x15\x00\x18\x00" + pack(">II", 192000, 192000) + config)
    stream = descriptor(3, b"\x00\x02\x00" + decoder + descriptor(6, b"\x02"))
    return box(b"mp4a", common, full(b"esds", stream))


def video_entry(size, avcc=None):
    master = avcc is None
    brand = b"Fableframe RGB" if master else b"Fableframe AVC"
    common = pack(
        ">6xH16xHHIIIH32sHH", 1, *size, 72 << 16, 72 << 16, 0, 1, bytes([len(brand)]) + brand, 24, 65535
    )
    aspect = box(b"pasp", u32(1), u32(1))
    if master:
        # sRGB primaries, sRGB transfer, identity matrix for RGB.
        return box(b"png ", common, aspect, box(b"colr", b"nclc", pack(">HHH", 1, 13, 0)))
    return box(
        b"avc1", common, box(b"avcC", avcc), aspect, box(b"colr", b"nclx", pack(">HHHB", 1, 1, 1, 0))
    )


def header(tag, clock, duration, body):
    if duration < 2**32:
        return full(tag, pack(">IIII", 0, 0, clock, duration), body)
    return full(tag, pack(">QQIQ", 0, 0, clock, duration), body, version=1)


@dataclass
class Track:
    clock: int
    tick: int
    sample_bytes: int = 0
    priming: int = 0
    offsets: list = field(default_factory=list)
    chunks: list = field(default_factory=list)
    sizes: list = field(default_factory=list)
    keys: list = field(default_factory=list)
    count: int = 0

    def append(self, file, packets, key=True):
        if not packets:
            return
        if self.sample_bytes:
            if len(packets) % self.sample_bytes:
                raise ValueError("Partial PCM sample")
            n = len(packets) // self.sample_bytes
        else:
            n = len(packets)
        self.offsets.append(file.tell())
        self.chunks.append(n)
        if self.sample_bytes:
            file.write(packets)
        else:
            for packet in packets:
                if not packet:
                    raise ValueError("An encoded packet is empty")
                file.write(packet)
                self.sizes.append(len(packet))
            if key:
                self.keys.append(self.count + 1)
        self.count += n

    def index(self, entry):
        n = self.count
        if not n:
            raise ValueError("A movie track is empty")
        sizes = full(b"stsz", u32(self.sample_bytes), u32(n), b"".join(map(u32, self.sizes)))
        timing = table(b"stts", [pack(">II", n, self.tick)])
        changes = []
        first = 1
        for amount, group in groupby(self.chunks):
            changes.append(pack(">III", first, amount, 1))
            first += sum(1 for _ in group)
        large = self.offsets[-1] >= 2**32
        offsets = table(b"co64" if large else b"stco", list(map(u64 if large else u32, self.offsets)))
        keys = b""
        if self.keys and len(self.keys) != self.count:
            keys = table(b"stss", list(map(u32, self.keys)))
        return box(
            b"stbl", full(b"stsd", u32(1), entry), timing, keys, table(b"stsc", changes), sizes, offsets
        )

    def atom(self, entry, duration, size=None):
        video = size is not None
        width, height = size or (0, 0)
        track_id = 1 if video else 2
        long = duration >= 2**32
        front = (
            pack(">QQIIQ", 0, 0, track_id, 0, duration)
            if long
            else pack(">IIIII", 0, 0, track_id, 0, duration)
        )
        tkhd = full(
            b"tkhd",
            front,
            pack(">8xHHHH", 0, 0, 0 if video else 256, 0),
            MATRIX,
            pack(">II", width << 16, height << 16),
            flags=7,
            version=int(long),
        )
        mdhd = header(b"mdhd", self.clock, self.count * self.tick, pack(">HH", 0x55C4, 0))
        hdlr = full(
            b"hdlr",
            u32(0),
            b"vide" if video else b"soun",
            bytes(12),
            b"Fableframe Video\x00" if video else b"Fableframe Sound\x00",
        )
        media = full(b"vmhd", bytes(8), flags=1) if video else full(b"smhd", bytes(4))
        url = full(b"url ", flags=1)
        dinf = box(b"dinf", full(b"dref", u32(1), url))
        minf = box(b"minf", media, dinf, self.index(entry))
        edit = b""
        if self.priming:
            # Remove encoder lookahead and stop at the exact end of the video.
            elst = full(b"elst", u32(1), u64(duration), u64(self.priming), u32(65536), version=1)
            edit = box(b"edts", elst)
        return box(b"trak", tkhd, edit, box(b"mdia", mdhd, hdlr, minf))


class Movie:
    def __init__(self, file, size, fps, frames, *, master, has_audio, priming=0, first_frame=0):
        self.file = file
        self.master = master
        self.size = size
        self.fps = fps
        self.frames = frames
        self.first_frame = first_frame
        self.video = Track(fps * 1000, 1000)
        self.audio = None
        if has_audio:
            self.audio = Track(RATE, 1, FRAME_BYTES) if master else Track(RATE, 1024, priming=priming)
        self.avcc = None
        if master:
            file.write(box(b"ftyp", b"qt  ", u32(512), b"qt  "))
        else:
            file.write(box(b"ftyp", b"isom", u32(512), b"isomiso2avc1mp41"))
        # Leave room for offset, size, sync and sample-to-chunk tables. Only
        # the small index is rewritten. Encoded media is streamed exactly once.
        self.start = file.tell()
        expected_audio = (frames * RATE // fps + 4095) // 1024 if has_audio and not master else 0
        self.reserve = 8192 + frames * 48 + expected_audio * 8
        self.data = self.start + self.reserve
        file.seek(self.data)
        file.write(u32(1) + b"mdat" + u64(0))

    def append(self, picture, key=True, sound=None):
        if self.video.count >= self.frames:
            raise ValueError("Too many video frames")
        self.video.append(self.file, [picture], key)
        if self.audio is not None:
            self.audio.append(self.file, sound, key=False)

    def finish(self):
        if self.video.count != self.frames:
            raise ValueError("Incomplete video track")
        if not self.master and not self.avcc:
            raise ValueError("Missing AVC configuration")
        scale = lcm(self.fps, RATE)
        duration = self.frames * (scale // self.fps)
        mvhd = header(
            b"mvhd",
            scale,
            duration,
            pack(">IH10x", 65536, 256) + MATRIX + bytes(24) + u32(3 if self.audio else 2),
        )
        video = self.video.atom(video_entry(self.size, self.avcc), duration, self.size)
        sound = b""
        if self.audio:
            needed = round((self.first_frame + self.frames) * RATE / self.fps) - round(
                self.first_frame * RATE / self.fps
            )
            actual = self.audio.count * self.audio.tick - self.audio.priming
            if not needed <= actual < needed + self.audio.tick:
                raise ValueError("Audio and video tracks have different durations")
            sound = self.audio.atom(audio_entry(self.master), duration)
        moov = box(b"moov", mvhd, video, sound)
        end = self.file.tell()
        self.file.seek(self.data + 8)
        self.file.write(u64(end - self.data))
        self.file.seek(self.start)
        gap = self.reserve - len(moov)
        if gap >= 8:
            self.file.write(moov)
            self.file.write(u32(gap) + b"free")
            self.file.seek(end)
        else:
            # Very large parameter sets can exhaust the reserved header.
            self.file.write(u32(self.reserve) + b"free")
            self.file.seek(end)
            self.file.write(moov)
