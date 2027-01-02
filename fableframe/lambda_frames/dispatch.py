# SPDX-License-Identifier: Apache-2.0
"""Receive synchronous frame responses with a rolling, persisted gross cost allowance."""

import base64
import json
import os
import re
import tempfile
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from threading import Lock

from ..parts import verify_plate
from .worker import MAX_PNG, MAX_RESPONSE, request

# Conservative ceilings above Stockholm x86 on-demand prices (December 2026).
# Use integer nanodollars, even when AWS would apply credits or a free tier.
# 2048 MB, 210s timeout for full-HD shutter integration, 10s first init
# plus slack for billing boundaries.
MEMORY = 2048
TIMEOUT = 210
MAX_MS = (TIMEOUT + 15) * 1000
WIRE_LIMIT = MAX_RESPONSE + 64_000


def cost(ms, size):
    """18 microdollars per GB-s, 0.25 per million calls, $0.10 per GB outbound."""
    if type(ms) is not int or ms < 0 or type(size) is not int or size < 0:
        raise ValueError("Invalid invocation measurement")
    return 250 + (ms * MEMORY * 18 + 1023) // 1024 + (size + 9) // 10


RESERVE = cost(MAX_MS, WIRE_LIMIT)


def billed_ms(log):
    """Extract one complete report without recording identifiers or log output."""
    try:
        tail = base64.b64decode(log, validate=True)
    except (ValueError, TypeError):
        return None
    if len(re.findall(rb"^REPORT RequestId:", tail, re.MULTILINE)) != 1:
        return None
    reports = re.findall(
        rb"^REPORT RequestId:[^\n]*?Billed Duration:[ \t]*(\d{1,9}) ms[ \t]+Memory Size:[ \t]*(\d{1,6}) MB",
        tail,
        re.MULTILINE,
    )
    if len(reports) != 1 or int(reports[0][1]) != MEMORY or int(reports[0][0]) <= 0:
        return None
    return int(reports[0][0])


def _debit(ms, size):
    return RESERVE if ms is None else cost(ms, size + 64_000)


def charge(log, size):
    """Unknown execution times consume a whole reservation, including output."""
    return _debit(billed_ms(log), size)


class Meter:
    """Only numeric totals for this batch. The journal separately enforces the allowance."""

    def __init__(self):
        self._lock = Lock()
        self.responses = self.missing = self.ms = self.payload = 0

    def add(self, ms, size):
        with self._lock:
            self.responses += 1
            self.payload += size
            if ms is None:
                self.missing += 1
            else:
                self.ms += ms

    def summary(self):
        with self._lock:
            usage = Decimal(self.ms * MEMORY) / 1_024_000
            return (
                f"Batch responses {self.responses}, {self.payload} payload bytes, "
                f"{usage:.3f} GB-s from {self.responses - self.missing} reports, "
                f"{self.missing} unverified reports at full reservation."
            )


def pending(production, span=None):
    """Deduplicate time-remapped stills, honor local results and start long exposures first."""
    take = production.take
    unique = {}
    indices = range(take.count) if span is None else span.indices(take)
    for i in indices:
        t = take.at(i)
        path = production.path(t)
        if path not in unique and not path.exists():
            unique[path] = (take.exposure(t).samples, i)
    return [i for _, i in sorted(unique.values(), key=lambda item: -item[0])]


def receive(production, index, reply):
    """Validate measurements, take identity, content and dimensions before an atomic cache insert."""
    expected = request(production, index)
    if not isinstance(reply, dict) or reply.get("request") != expected:
        raise ValueError("Unexpected frame response")
    if reply.get("local") == "oversize":
        return False
    encoded = reply.get("png")
    if not isinstance(encoded, str) or len(encoded) > MAX_RESPONSE:
        raise ValueError("Missing or oversized plate")
    raw = base64.b64decode(encoded, validate=True)
    if len(raw) > MAX_PNG or sha256(raw).hexdigest() != reply.get("sha256"):
        raise ValueError("Frame integrity check failed")
    verify_plate(raw, production.take.size)
    target = production.path(production.take.at(index))
    with tempfile.TemporaryDirectory(dir=production.cache) as temp:
        path = Path(temp) / "plate.png"
        path.write_bytes(raw)
        try:
            os.link(path, target)
        except FileExistsError:
            if target.read_bytes() != raw:
                raise ValueError("A different local plate already exists") from None
    return True


def invoke(client, name, event, *, meter=None):
    """One synchronous request. The caller must disable automatic SDK retries."""
    result = client.invoke(
        FunctionName=name,
        InvocationType="RequestResponse",
        LogType="Tail",
        Payload=json.dumps(event).encode(),
    )
    stream = result["Payload"]
    try:
        data = stream.read(MAX_RESPONSE + 1)
    finally:
        stream.close()
    if result.get("FunctionError") or result["StatusCode"] != 200 or len(data) > MAX_RESPONSE:
        raise RuntimeError("Renderer invocation failed or exceeded its response limit")
    reply = json.loads(data)
    ms = billed_ms(result.get("LogResult"))
    if meter is not None:
        meter.add(ms, len(data))
    return reply, _debit(ms, len(data))


class Allowance:
    """Reserve before sending. On crash or uncertain completion the full debit remains.

    Open the same local file on resume. A nonblocking lock rejects a second
    concurrent dispatcher using this allowance. The journal only contains costs.
    """

    def __init__(self, path, cents):
        import fcntl

        if type(cents) is not int or not 1 <= cents <= 100:
            raise ValueError("Choose an allowance from 1 to 100 cents")
        self.limit = cents * 10_000_000
        self.journal = Path(path)
        self.journal.parent.mkdir(parents=True, exist_ok=True)
        self.file = self.journal.open("a+", encoding="ascii")
        try:
            fcntl.flock(self.file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.file.seek(0)
            self.spent = 0
            for line in self.file:
                if not line.endswith("\n") or not re.fullmatch(r"-?\d+\n", line):
                    raise ValueError("Incomplete cost journal")
                self.spent += int(line)
                if self.spent < 0:
                    raise ValueError("Invalid cost journal")
        except BaseException:
            self.file.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.file.close()

    def _record(self, delta):
        self.file.write(f"{delta}\n")
        self.file.flush()
        os.fsync(self.file.fileno())
        self.spent += delta

    def reserve(self):
        if self.spent + RESERVE > self.limit:
            return False
        self._record(RESERVE)
        return True

    def settle(self, actual):
        if type(actual) is not int or actual < 0:
            raise ValueError("Invalid cost")
        if actual != RESERVE:
            self._record(actual - RESERVE)
        if actual > RESERVE:
            raise RuntimeError("Execution exceeded reservation, stopping")


def dispatch(production, indices, call, allowance, jobs=3, progress=None):
    """Bound in-flight work. Collect successful frames on a peer failure, then stop."""
    if type(jobs) is not int or not 1 <= jobs <= 8:
        raise ValueError("Choose one to eight concurrent workers")
    done = 0
    queue = iter(indices)
    exhausted = False
    failure = None
    active = {}
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        while True:
            while not exhausted and failure is None and len(active) < jobs:
                if allowance.spent + RESERVE > allowance.limit:
                    break
                index = next(queue, None)
                if index is None:
                    exhausted = True
                    break
                event = request(production, index)
                if not allowance.reserve():
                    break
                active[pool.submit(call, event)] = index
            if not active:
                break
            for future in wait(active, return_when=FIRST_COMPLETED).done:
                index = active.pop(future)
                try:
                    reply, actual = future.result()
                    allowance.settle(actual)
                    stored = receive(production, index, reply)
                    done += int(stored)
                    if progress:
                        progress(index, stored, actual, allowance.spent)
                except Exception as error:
                    if failure is None:
                        failure = error
    if failure:
        raise failure
    return done
