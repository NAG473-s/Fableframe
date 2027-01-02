# SPDX-License-Identifier: Apache-2.0
"""Intersample peaks, gain timing and safe WAV delivery."""

import io
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np

from fableframe.media import peaks


class PeakTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.mix = self.root / "mix.wav"
        self.copy = self.root / "delivery.wav"

    def write(self, pcm, rate=48000):
        with wave.open(str(self.mix), "wb") as w:
            w.setparams((pcm.shape[1], 2, rate, len(pcm), "NONE", "uncompressed"))
            w.writeframes(pcm.astype("<i2").tobytes())

    def read(self):
        with wave.open(str(self.copy)) as w:
            return np.frombuffer(w.readframes(w.getnframes()), "<i2").reshape(-1, w.getnchannels())

    def test_silence_quiet_and_full_scale_mono(self):
        for val in (0, 27, -2911):
            audio = np.full((7, 1), val)
            self.write(audio)
            before, after = peaks.protect(self.mix, self.copy)
            self.assertEqual(before, after)
            self.assertEqual(after.samples, len(audio))
            if val == 0:
                self.assertEqual(after.true_db, -float("inf"))
            np.testing.assert_array_equal(self.read(), audio)
            self.copy.unlink()
        self.write(np.array([[-32768]]))
        before, after = peaks.protect(self.mix, self.copy, -6.0)
        self.assertAlmostEqual(before.sample_db, 0)
        self.assertAlmostEqual(after.true_db, -6, places=3)

    def test_three_filter_phases_match_direct_fourfold_interpolation(self):
        pcm = np.random.default_rng(8149).integers(-32768, 32768, (1501, 2), dtype=np.int16)
        direct = np.zeros(4 * len(pcm))
        for channel in pcm.T:
            upsampled = np.zeros_like(direct)
            upsampled[::4] = channel
            interp = np.convolve(upsampled, peaks._TAPS, mode="same")
            interp[::4] = channel
            np.maximum(direct, np.abs(interp), out=direct)
        actual = peaks._peaks(pcm)
        np.testing.assert_allclose(actual, direct.reshape(-1, 4).max(axis=1), atol=1e-8)

    def test_window_extrema_and_means(self):
        rng = np.random.default_rng(815)
        for n in (1, 38, 125):
            values = rng.normal(size=n)
            for before, after in ((0, 0), (1, 5), (9, 2), (25, 40)):
                segments = np.lib.stride_tricks.sliding_window_view(
                    np.pad(values, (before, after), mode="edge"), before + after + 1
                )
                np.testing.assert_allclose(peaks._maximum(values, before, after), segments.max(axis=1))
                np.testing.assert_allclose(peaks._mean(values, before, after), segments.mean(axis=1))

    def test_linked_stereo_transient_crosses_block_without_pumping_the_rest(self):
        audio = np.full((40000, 2), (1000, -500))
        # A quarter-sample-rate tone at 45 degrees has a much larger
        # intersample peak than any of its stored samples.
        audio[19800:20200, 0] = np.tile([27300, 27300, -27300, -27300], 100)
        audio[19800:20200, 1] = -audio[19800:20200, 0] // 2
        self.write(audio)
        with patch.object(peaks, "_BLOCK", 20000):
            before, after = peaks.protect(self.mix, self.copy)
        self.assertLess(before.sample_db, -1)
        self.assertGreater(before.true_db, 1)
        self.assertTrue(0.40 < before.peak_seconds < 0.43)
        self.assertAlmostEqual(after.true_db, -2.1, places=2)
        out = self.read().astype(int)
        self.assertEqual(out.shape, audio.shape)
        np.testing.assert_array_equal(out[:10000], audio[:10000])
        np.testing.assert_array_equal(out[-10000:], audio[-10000:])
        self.assertLessEqual(np.abs(out[:, 0] + 2 * out[:, 1]).max(), 1)
        self.copy.unlink()
        peaks.protect(self.mix, self.copy)
        np.testing.assert_array_equal(self.read(), out)
        self.assertEqual(peaks.measure(self.mix), before)

    def test_never_overwrite_an_original_or_partial_file(self):
        self.write(np.array([[12000], [13550]]))
        data = self.mix.read_bytes()
        with self.assertRaises(FileExistsError):
            peaks.protect(self.mix, self.mix)
        self.assertEqual(self.mix.read_bytes(), data)
        for value in (10, -400, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                peaks.protect(self.mix, self.copy, value)
        self.mix.write_bytes(data[:-2])
        with self.assertRaisesRegex(ValueError, "Truncated"):
            peaks.protect(self.mix, self.copy)
        self.assertEqual(list(self.root.iterdir()), [self.mix])

    def test_measurement_only_and_invalid_inputs(self):
        self.write(np.array([[1111, 2222]]))
        args = ["peaks", str(self.mix)]
        with patch("sys.argv", args), patch("sys.stdout", new_callable=io.StringIO) as stdout:
            peaks.main()
        self.assertIn("dBTP", stdout.getvalue())
        with (
            patch("sys.argv", [*args, "--ceiling", "-2"]),
            patch("sys.stderr"),
            self.assertRaises(SystemExit),
        ):
            peaks.main()
        for pcm, rate in (
            (np.zeros((1, 1)), 44100),
            (np.zeros((10, 3)), 48000),
            (np.zeros((0, 1)), 48000),
        ):
            self.write(pcm, rate)
            with self.assertRaises(ValueError):
                peaks.protect(self.mix, self.copy)
        self.assertEqual(list(self.root.iterdir()), [self.mix])
