# SPDX-License-Identifier: Apache-2.0
"""Exercise the actual worker and the spending guard, entirely offline."""

import base64
import io
import json
import tempfile
import threading
import unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock, patch
from zipfile import ZipFile

from PIL import Image

from examples import pose_study, sliding_boot
from fableframe.edit import FrameRange
from fableframe.lambda_frames import dispatch as d
from fableframe.lambda_frames import package, remote, worker
from fableframe.production import Production, Take


class Error(Exception):
    def __init__(self, code):
        self.response = {"Error": {"Code": code}}


class LambdaFrames(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.take = Take(pose_study, (48, 72), 24, draft=True)
        self.p = Production(self.take, self.root / "local")
        self.ledger = self.root / "cost"
        self.event = worker.request(self.p, 2)

    def test_worker_matches_local_render_and_can_resume(self):
        result = worker.render(self.p, self.event)
        self.assertTrue(d.receive(self.p, 2, json.loads(json.dumps(result))))
        self.assertTrue(d.receive(self.p, 2, result))
        self.assertEqual(d.pending(self.p, FrameRange(1, 4)), [1, 3])
        actual = self.p.plate(self.take.at(2))
        reference = Production(self.take, self.root / "reference").plate(self.take.at(2))
        self.assertEqual(reference.tobytes(), actual.tobytes())

    def test_invoker_cannot_request_other_takes_or_code(self):
        for change in (
            {"scene": "os"},
            {"frame": False},
            {"frame": 2.0},
            {"frame": -1},
            {"frame": self.take.count},
            {"take": "modified"},
            {"plate": "../other.png"},
            {"filename": "/dev/null"},
            {"samples": 256},
        ):
            with self.assertRaises(ValueError):
                worker.render(self.p, dict(self.event, **change))

    def test_oversize_keeps_local_quality(self):
        with patch.object(worker, "MAX_PNG", 20):
            result = worker.render(self.p, self.event)
        self.assertFalse(d.receive(self.p, 2, result))
        self.assertEqual(d.pending(self.p, FrameRange(2, 3)), [2])

    def test_corruption_and_conflict_do_not_overwrite(self):
        result = worker.render(self.p, self.event)
        buffer = io.BytesIO()
        Image.new("RGB", (4, 6)).save(buffer, format="PNG")
        raw = buffer.getvalue()
        for change in (
            {"request": worker.request(self.p, 1)},
            {"sha256": "wrong"},
            {"png": "!"},
            {"png": base64.b64encode(raw).decode(), "sha256": sha256(raw).hexdigest()},
        ):
            with self.assertRaises(ValueError):
                d.receive(self.p, 2, dict(result, **change))
        self.assertFalse(list(self.p.cache.iterdir()))
        file = self.p.path(self.take.at(2))
        file.write_bytes(b"existing")
        with self.assertRaises(ValueError):
            d.receive(self.p, 2, result)
        self.assertEqual(file.read_bytes(), b"existing")

    def test_freeze_deduplication(self):
        take = Take(sliding_boot, sliding_boot.SIZE, 24)
        first = int(sliding_boot.FREEZE * 24) + 1
        self.assertEqual(d.pending(Production(take, self.root), FrameRange(first, first + 8)), [first])

    def test_log_parsing_and_no_retry_on_function_error(self):
        log = base64.b64encode(
            b"START\nREPORT RequestId: q\tDuration: 913 ms\tBilled Duration: 1544 ms\tMemory Size: 2048 MB\tMax Memory Used: 456 MB\n"
        )
        self.assertEqual(d.charge(log, 1300), d.cost(1544, 65300))
        for bad in (None, "bad log!", "", base64.b64encode(b"over")):
            self.assertEqual(d.charge(bad, 10), d.RESERVE)
        api = Mock()
        api.invoke.return_value = {
            "FunctionError": "Handled",
            "StatusCode": 200,
            "Payload": io.BytesIO(b"{}"),
        }
        with self.assertRaises(RuntimeError):
            d.invoke(api, "film", self.event)
        self.assertEqual(api.invoke.call_count, 1)
        self.assertTrue(api.invoke.return_value["Payload"].closed)

    def test_batch_meter_tracks_billed_time_and_wire_length_without_changing_the_debit(self):
        api = Mock()
        report = b"REPORT RequestId: private-key\tBilled Duration: 1544 ms\tMemory Size: 2048 MB"
        payload = b'{"ok":   true}'
        meter = d.Meter()
        for log in (report, report + b"\n" + report, b"missing"):
            api.invoke.return_value = {
                "StatusCode": 200,
                "LogResult": base64.b64encode(log),
                "Payload": io.BytesIO(payload),
            }
            result, debit = d.invoke(api, "film", self.event, meter=meter)
            self.assertEqual(result, {"ok": True})
            self.assertEqual(debit, d.cost(1544, len(payload) + 64000) if log == report else d.RESERVE)
        summary = meter.summary()
        self.assertIn(f"3, {len(payload) * 3} payload bytes", summary)
        self.assertIn("3.088 GB-s", summary)
        self.assertIn("2 unverified reports", summary)
        self.assertNotIn("private-key", summary)

    def test_invalid_or_partial_reports_never_release_funds(self):
        for body in (
            b"0 ms Memory Size: 2048 MB",
            b"510 ms Memory Size: 1024 MB",
            b"98 ms\nMemory Size: 2048 MB",
            b"1" * 5000 + b" ms Memory Size: 2048 MB",
            b"13 ms Memory Size: 2048",
            b"13 ms Memory Size: 2048 MB\nREPORT RequestId: q unrecognised",
        ):
            log = base64.b64encode(b"REPORT RequestId: xyz\tBilled Duration: " + body)
            self.assertIsNone(d.billed_ms(log))
            self.assertEqual(d.charge(log, 1000), d.RESERVE)
        overrun = f"REPORT RequestId: xyz Billed Duration: {d.MAX_MS + 1} ms Memory Size: 2048 MB"
        self.assertGreater(d.charge(base64.b64encode(overrun.encode()), worker.MAX_RESPONSE), d.RESERVE)

    def test_batch_meter_concurrent_responses(self):
        from concurrent.futures import ThreadPoolExecutor

        meter = d.Meter()
        with ThreadPoolExecutor(7) as pool:
            list(pool.map(meter.add, [92108, 80011, 130202, None] * 40, [70213] * 160))
        self.assertEqual((meter.responses, meter.missing, meter.payload), (160, 40, 70213 * 160))
        self.assertEqual(meter.ms, (92108 + 80011 + 130202) * 40)
        self.assertIn("24185.680 GB-s", meter.summary())

    def test_batch_summary_keeps_the_pilot_and_resume_costs_separate(self):
        from fableframe.lambda_frames.__main__ import main

        root = self.root / "cli"
        args = [
            "fableframe.lambda_frames",
            "examples.pose_study",
            "--draft",
            "--size",
            "48x72",
            "--frames",
            "0",
            "3",
            "--jobs",
            "2",
            "--profile",
            "local-test",
            "--run",
            "--ledger",
            str(self.ledger),
            "--cents",
            "3",
            "--cache",
            str(root),
        ]
        client = Mock()
        report = b"REPORT RequestId: example\tBilled Duration: 1544 ms\tMemory Size: 2048 MB"
        sizes = []

        def response(**options):
            event = json.loads(options["Payload"])
            payload = json.dumps(worker.render(self.p, event)).encode()
            sizes.append(len(payload))
            return {
                "StatusCode": 200,
                "LogResult": base64.b64encode(report),
                "Payload": io.BytesIO(payload),
            }

        client.invoke.side_effect = response
        with (
            patch("fableframe.lambda_frames.__main__.clients", return_value={"lambda": client}),
            patch("fableframe.lambda_frames.__main__.bundle"),
            patch("fableframe.lambda_frames.__main__.temporary_worker") as deploy,
            patch("sys.stdout", new_callable=io.StringIO) as out,
        ):
            with patch("sys.argv", [*args, "--limit", "1"]):
                main()
            self.assertIn("Batch responses 1,", out.getvalue())
            self.assertIn("3.088 GB-s", out.getvalue())
            out.truncate(0)
            out.seek(0)
            with patch("sys.argv", args):
                main()
                main()
        self.assertEqual(deploy.call_count, 2)
        self.assertEqual(client.invoke.call_count, 3)
        self.assertIn("Batch responses 2,", out.getvalue())
        self.assertIn("6.176 GB-s", out.getvalue())
        total = sum(d.cost(1544, size + 64000) for size in sizes)
        self.assertIn(f"USD 0.{total:09}", out.getvalue())
        self.assertNotIn("RequestId", out.getvalue())
        self.assertNotIn("local-test", out.getvalue())
        self.assertEqual(sum(map(int, self.ledger.read_text().splitlines())), total)

    def test_reservations_persist_and_block_double_spending(self):
        with d.Allowance(self.ledger, 1) as budget:
            self.assertTrue(budget.reserve())
            with self.assertRaises(BlockingIOError):
                d.Allowance(self.ledger, 1)
            budget.settle(174)
            self.assertTrue(budget.reserve())
        with d.Allowance(self.ledger, 1) as budget:
            self.assertEqual(budget.spent, d.RESERVE + 174)
            while budget.reserve():
                self.assertLessEqual(budget.spent, 10_000_000)
            self.assertLess(budget.limit - budget.spent, d.RESERVE)
        with self.ledger.open("a") as out:
            out.write("-1")
        with self.assertRaises(ValueError):
            d.Allowance(self.ledger, 1)

    def test_out_of_order_calls_are_bounded_by_available_allowance(self):
        arrivals = threading.Barrier(3)

        def local(event):
            arrivals.wait(timeout=10)
            return worker.render(self.p, event), d.RESERVE

        # Give the barrier exactly three full-timeout reservations.
        cents = (3 * d.RESERVE + 9_999_999) // 10_000_000
        self.assertEqual(cents * 10_000_000 // d.RESERVE, 3)
        with d.Allowance(self.ledger, cents) as budget:
            n = d.dispatch(self.p, range(10), local, budget, jobs=7)
            self.assertEqual(n, 3)
            self.assertEqual(budget.spent, 3 * d.RESERVE)
        self.assertEqual(d.pending(self.p, FrameRange(0, 6)), [3, 4, 5])

    def test_unknown_completion_spends_full_reservation(self):
        with d.Allowance(self.ledger, 1) as budget:
            call = Mock(side_effect=TimeoutError)
            with self.assertRaises(TimeoutError):
                d.dispatch(self.p, range(5), call, budget, jobs=1)
            self.assertEqual(call.call_count, 1)
            self.assertEqual(budget.spent, d.RESERVE)
        self.assertFalse(list(self.p.cache.iterdir()))

    def resources(self):
        path = self.root / "mock.zip"
        with ZipFile(path, "w") as file:
            file.writestr(
                "fableframe/lambda_frames/take.json", json.dumps(worker.configuration(self.take))
            )
        aws = {k: Mock() for k in ("lambda", "iam", "accessanalyzer", "freetier")}
        aws["freetier"].get_account_plan_state.return_value = {
            "accountPlanType": "PAID",
            "accountPlanStatus": "ACTIVE",
        }
        aws["accessanalyzer"].validate_policy.return_value = {"findings": []}
        lm = aws["lambda"]
        iam = aws["iam"]
        lm.get_account_settings.return_value = {"AccountLimit": {"UnreservedConcurrentExecutions": 8}}
        iam.create_role.return_value = {"Role": {"Arn": "temporary"}}
        iam.get_role.side_effect = Error("NoSuchEntity")
        state = {
            "Role": "temporary",
            "CodeSha256": base64.b64encode(sha256(path.read_bytes()).digest()).decode(),
            "Timeout": d.TIMEOUT,
            "MemorySize": d.MEMORY,
            "EphemeralStorage": {"Size": 512},
        }
        lm.create_function.return_value = state
        lm.get_function_configuration.side_effect = [state, Error("ResourceNotFoundException")]
        return path, aws

    def test_no_deployment_after_failed_preflight(self):
        path, aws = self.resources()
        aws["accessanalyzer"].validate_policy.return_value = {"findings": [{"findingType": "ERROR"}]}
        with self.assertRaises(RuntimeError), remote.temporary_worker(aws, path, self.take, 2):
            self.fail()
        aws["iam"].create_role.assert_not_called()
        aws["lambda"].create_function.assert_not_called()

    def test_cleanup_after_interruption(self):
        path, aws = self.resources()
        with (
            self.assertRaises(KeyboardInterrupt),
            remote.temporary_worker(aws, path, self.take, 2) as name,
        ):
            raise KeyboardInterrupt
        aws["lambda"].delete_function.assert_called_once_with(FunctionName=name)
        aws["iam"].delete_role.assert_called_once_with(RoleName=name)
        aws["iam"].get_role.assert_called_once_with(RoleName=name)

    def test_zip_permissions_and_scope(self):
        root = self.root / "files"
        root.mkdir()
        (root / "worker.py").write_text("pass")
        (root / "__pycache__").mkdir()
        (root / "__pycache__/bad.pyc").write_bytes(b"bad")
        dest = self.root / "worker.zip"
        self.assertEqual(package.archive(root, dest), 4)
        with ZipFile(dest) as z:
            self.assertEqual(z.namelist(), ["worker.py"])
            self.assertEqual(z.getinfo("worker.py").external_attr >> 16 & 0o777, 0o644)
        with self.assertRaises(FileExistsError):
            package.archive(root, dest)
