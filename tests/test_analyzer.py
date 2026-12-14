import math
import os
import tempfile
import unittest
import wave

import numpy as np
from scipy.io import wavfile

import analyzer


def _make_sine(freq_hz: float, sr: int = 44100, duration: float = 0.1, amplitude: float = 0.5):
    t = np.arange(int(sr * duration), dtype=np.float64) / sr
    return amplitude * np.sin(2.0 * np.pi * freq_hz * t)


class TestPitchScoring(unittest.TestCase):
    def test_pitch_difference_cents_standard_intervals(self):
        self.assertAlmostEqual(analyzer.pitch_difference_cents(440.0, 440.0), 0.0, places=6)
        self.assertAlmostEqual(analyzer.pitch_difference_cents(440.0, 880.0), 1200.0, places=6)
        self.assertAlmostEqual(analyzer.pitch_difference_cents(440.0, 220.0), -1200.0, places=6)
        semitone_up = 440.0 * (2.0 ** (1.0 / 12.0))
        self.assertAlmostEqual(analyzer.pitch_difference_cents(440.0, semitone_up), 100.0, places=6)

    def test_pitch_difference_cents_rejects_invalid_values(self):
        invalid_values = [0, 0.0, -440.0, None, math.nan, math.inf, -math.inf, False, True, "440"]
        for bad in invalid_values:
            self.assertIsNone(analyzer.pitch_difference_cents(bad, 440.0))
            self.assertIsNone(analyzer.pitch_difference_cents(440.0, bad))

    def test_equal_pitches_score(self):
        pitches = [220.0, 330.0, 440.0, 550.0]
        result = analyzer.calculate_final_score(pitches, pitches)
        self.assertIsInstance(result, analyzer.PitchScoreResult)
        self.assertTrue(result.has_valid_comparisons)
        self.assertAlmostEqual(result.accuracy_percent, 100.0, places=6)
        self.assertAlmostEqual(result.mean_abs_cents_deviation, 0.0, places=6)
        self.assertEqual(result.valid_comparisons, 4)
        self.assertEqual(result.accurate_comparisons, 4)
        self.assertEqual(result.total_frames, 4)
        self.assertEqual(result.ignored_frames, 0)
        self.assertEqual(result.tolerance_cents, analyzer.DEFAULT_CENTS_TOLERANCE)

    def test_within_and_outside_fifty_cent_threshold(self):
        ref = [440.0, 440.0, 440.0, 440.0]
        user = [
            440.0 * (2.0 ** (25.0 / 1200.0)),    # +25 cents (within)
            440.0 * (2.0 ** (-50.0 / 1200.0)),   # -50 cents exact boundary (within)
            440.0 * (2.0 ** (50.1 / 1200.0)),    # +50.1 cents (outside)
            440.0 * (2.0 ** (-75.0 / 1200.0)),   # -75 cents (outside)
        ]
        result = analyzer.calculate_final_score(ref, user)
        self.assertTrue(result.has_valid_comparisons)
        self.assertEqual(result.valid_comparisons, 4)
        self.assertEqual(result.accurate_comparisons, 2)
        self.assertAlmostEqual(result.accuracy_percent, 50.0, places=6)
        expected_mean = (25.0 + 50.0 + 50.1 + 75.0) / 4.0
        self.assertAlmostEqual(result.mean_abs_cents_deviation, expected_mean, places=6)

    def test_different_musical_registers(self):
        # Low register: 100 Hz vs 110 Hz is only 10 Hz apart (<15 Hz), but ~165 cents (inaccurate).
        low = analyzer.calculate_final_score([100.0], [110.0])
        self.assertEqual(low.accurate_comparisons, 0)
        self.assertAlmostEqual(low.accuracy_percent, 0.0, places=6)
        self.assertGreater(low.mean_abs_cents_deviation, 150.0)

        # Mid register: 440 Hz vs 450 Hz is ~38.9 cents (accurate).
        mid = analyzer.calculate_final_score([440.0], [450.0])
        self.assertEqual(mid.accurate_comparisons, 1)
        self.assertAlmostEqual(mid.accuracy_percent, 100.0, places=6)
        self.assertLess(mid.mean_abs_cents_deviation, 50.0)

        # High register: 880 Hz vs 900 Hz is 20 Hz apart (>15 Hz), but ~38.9 cents (accurate).
        high = analyzer.calculate_final_score([880.0], [900.0])
        self.assertEqual(high.accurate_comparisons, 1)
        self.assertAlmostEqual(high.accuracy_percent, 100.0, places=6)
        self.assertLess(high.mean_abs_cents_deviation, 50.0)

        # Register invariance: identical cents offsets yield identical metrics across registers.
        for base_hz in (98.0, 261.63, 880.0):
            within_user = base_hz * (2.0 ** (30.0 / 1200.0))
            outside_user = base_hz * (2.0 ** (75.0 / 1200.0))
            res = analyzer.calculate_final_score([base_hz, base_hz], [within_user, outside_user])
            self.assertEqual(res.valid_comparisons, 2)
            self.assertEqual(res.accurate_comparisons, 1)
            self.assertAlmostEqual(res.accuracy_percent, 50.0, places=6)
            self.assertAlmostEqual(res.mean_abs_cents_deviation, 52.5, places=6)

    def test_invalid_and_missing_pitch_values_ignored(self):
        ref = [440.0, 0.0, -200.0, 440.0, None, math.nan, 440.0, True]
        user = [440.0, 0.0, 220.0, 0.0, 440.0, 440.0, math.inf, 440.0]
        result = analyzer.calculate_final_score(ref, user)
        self.assertTrue(result.has_valid_comparisons)
        self.assertEqual(result.total_frames, 8)
        self.assertEqual(result.valid_comparisons, 1)
        self.assertEqual(result.accurate_comparisons, 1)
        self.assertEqual(result.ignored_frames, 7)
        self.assertAlmostEqual(result.accuracy_percent, 100.0, places=6)
        self.assertAlmostEqual(result.mean_abs_cents_deviation, 0.0, places=6)

    def test_no_valid_comparisons(self):
        cases = [
            ([], []),
            ([0.0, 0.0], [0.0, 0.0]),
            ([440.0, 523.25], [0.0, 0.0]),
            ([0.0, 0.0], [440.0, 523.25]),
            ([math.nan, -100.0], [440.0, math.inf]),
        ]
        for ref, user in cases:
            result = analyzer.calculate_final_score(ref, user)
            self.assertFalse(result.has_valid_comparisons)
            self.assertEqual(result.valid_comparisons, 0)
            self.assertEqual(result.accurate_comparisons, 0)
            self.assertIsNone(result.accuracy_percent)
            self.assertIsNone(result.mean_abs_cents_deviation)

    def test_invalid_tolerance_raises(self):
        for bad_tol in [-1.0, math.nan, math.inf, False, "50"]:
            with self.assertRaises(ValueError):
                analyzer.calculate_final_score([440.0], [440.0], tolerance_cents=bad_tol)


class TestPitchDetection(unittest.TestCase):
    def test_detects_sine_waves_across_registers(self):
        sr = 44100
        for expected_hz in (110.0, 440.0, 880.0):
            signal = _make_sine(expected_hz, sr=sr, duration=0.1, amplitude=0.5)
            detected = analyzer.get_pitch_autocorr(signal, sr)
            self.assertGreater(detected, 0.0)
            cents_err = abs(analyzer.pitch_difference_cents(expected_hz, detected))
            self.assertLess(cents_err, 15.0)

    def test_int16_signal_and_extreme_negative_no_overflow(self):
        sr = 48000
        sine_f = _make_sine(440.0, sr=sr, duration=0.1, amplitude=0.5)
        sine_i16 = (sine_f * 32767.0).astype(np.int16)
        detected = analyzer.get_pitch_autocorr(sine_i16, sr)
        cents_err = abs(analyzer.pitch_difference_cents(440.0, detected))
        self.assertLess(cents_err, 15.0)

        # Low-level int16 noise/DC including -32768 must not overflow or trigger false pitch.
        quiet_i16 = np.full(4800, 10, dtype=np.int16)
        quiet_i16[0] = -32768
        self.assertEqual(analyzer.get_pitch_autocorr(quiet_i16, sr), 0.0)

    def test_empty_and_short_buffers(self):
        for empty in ([], np.array([], dtype=np.float64), None):
            self.assertEqual(analyzer.get_pitch_autocorr(empty, 44100), 0.0)

        for length in (1, 2, 10, 50):
            short_sig = np.ones(length, dtype=np.float64) * 0.5
            self.assertEqual(analyzer.get_pitch_autocorr(short_sig, 44100), 0.0)

    def test_silence_and_near_silence(self):
        sr = 44100
        self.assertEqual(analyzer.get_pitch_autocorr(np.zeros(4410), sr), 0.0)
        near_silent = _make_sine(440.0, sr=sr, duration=0.1, amplitude=0.005)
        self.assertEqual(analyzer.get_pitch_autocorr(near_silent, sr), 0.0)
        dc_only = np.full(4410, 0.5, dtype=np.float64)
        self.assertEqual(analyzer.get_pitch_autocorr(dc_only, sr), 0.0)
        single_spike = np.zeros(4410, dtype=np.float64)
        single_spike[100] = 0.8
        self.assertEqual(analyzer.get_pitch_autocorr(single_spike, sr), 0.0)

    def test_invalid_sample_rates(self):
        signal = _make_sine(440.0, sr=44100, duration=0.1)
        for bad_sr in (0, -44100, None, math.nan, math.inf, -math.inf, False, True, 50):
            self.assertEqual(analyzer.get_pitch_autocorr(signal, bad_sr), 0.0)

    def test_non_finite_signal_values(self):
        for bad_val in (math.nan, math.inf, -math.inf):
            sig = _make_sine(440.0, sr=44100, duration=0.1)
            sig[500] = bad_val
            self.assertEqual(analyzer.get_pitch_autocorr(sig, 44100), 0.0)

    def test_unexpected_shapes_and_dtypes(self):
        sr = 44100
        sine = _make_sine(440.0, sr=sr, duration=0.1)

        # Valid 2-D mono/stereo shapes are handled cleanly.
        valid_2d_shapes = (
            sine.reshape(-1, 1),
            sine.reshape(1, -1),
            np.column_stack([sine, sine * 0.1]),
        )
        for shaped in valid_2d_shapes:
            detected = analyzer.get_pitch_autocorr(shaped, sr)
            self.assertLess(abs(analyzer.pitch_difference_cents(440.0, detected)), 15.0)

        # Invalid shapes and non-numeric/complex inputs return 0.0.
        invalid_signals = [
            np.array(0.5),
            np.zeros((2, 2, 100), dtype=np.float64),
            np.zeros((0, 1), dtype=np.float64),
            np.array([True, False] * 2000),
            np.array(["a", "b"] * 100),
            sine.astype(np.complex128),
        ]
        for bad_sig in invalid_signals:
            self.assertEqual(analyzer.get_pitch_autocorr(bad_sig, sr), 0.0)


class TestLoadReference(unittest.TestCase):
    def test_load_reference_mono_and_stereo_and_empty_error(self):
        sr = 22050
        samples = (_make_sine(440.0, sr=sr, duration=0.2) * 32767).astype(np.int16)

        with tempfile.TemporaryDirectory() as tmpdir:
            mono_path = os.path.join(tmpdir, "mono.wav")
            stereo_path = os.path.join(tmpdir, "stereo.wav")
            empty_path = os.path.join(tmpdir, "empty.wav")

            wavfile.write(mono_path, sr, samples)
            fs_m, audio_m, dur_m = analyzer.load_reference(mono_path)
            self.assertEqual(fs_m, sr)
            self.assertEqual(audio_m.ndim, 1)
            self.assertAlmostEqual(dur_m, 0.2, places=3)

            stereo = np.column_stack([samples, samples // 2])
            wavfile.write(stereo_path, sr, stereo)
            fs_s, audio_s, dur_s = analyzer.load_reference(stereo_path)
            self.assertEqual(fs_s, sr)
            self.assertEqual(audio_s.ndim, 1)
            self.assertTrue(np.array_equal(audio_s, samples))
            self.assertAlmostEqual(dur_s, 0.2, places=3)

            with wave.open(empty_path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(b"")
            with self.assertRaises(ValueError):
                analyzer.load_reference(empty_path)


if __name__ == "__main__":
    unittest.main()
