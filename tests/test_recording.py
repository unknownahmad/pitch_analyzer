import os
import queue
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np
import sounddevice as sd
from scipy.io import wavfile

import analyzer
import gui


def _make_sine(freq_hz: float, sr: int, duration: float, amplitude: float = 0.5):
    t = np.arange(int(round(sr * duration)), dtype=np.float32) / float(sr)
    return (amplitude * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


class FakeInputStream:
    """Minimal mock of sounddevice.InputStream for hardware-free tests."""

    def __init__(self, chunks, read_error=None, read_delay=0.0):
        self._chunks = list(chunks)
        self._idx = 0
        self._read_error = read_error
        self._read_delay = read_delay
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.closed = True
        return False

    def read(self, frames):
        if self._read_delay > 0:
            time.sleep(self._read_delay)
        if self._read_error is not None:
            raise self._read_error
        if self._idx < len(self._chunks):
            chunk = self._chunks[self._idx]
            self._idx += 1
        else:
            chunk = np.zeros((frames, 1), dtype=np.float32)
        return chunk, False


class TestOpenInputStream(unittest.TestCase):
    def test_opens_at_target_sample_rate_without_fallback(self):
        fake_stream = FakeInputStream([])
        with patch.object(gui.sd, "InputStream", return_value=fake_stream) as mock_stream:
            stream, sr, chunk_size, used_fallback = gui.open_input_stream(44100)

        self.assertIs(stream, fake_stream)
        self.assertEqual(sr, 44100.0)
        self.assertEqual(chunk_size, 4410)
        self.assertFalse(used_fallback)
        mock_stream.assert_called_once_with(samplerate=44100.0, channels=1, blocksize=4410)

    def test_falls_back_to_device_default_sample_rate(self):
        fake_stream = FakeInputStream([])
        attempted_rates = []

        def fake_factory(samplerate, channels, blocksize):
            attempted_rates.append(samplerate)
            if samplerate == 22050.0:
                raise sd.PortAudioError("Invalid sample rate")
            return fake_stream

        with (
            patch.object(gui.sd, "InputStream", side_effect=fake_factory),
            patch.object(gui.sd, "query_devices", return_value={"default_samplerate": 48000.0}),
        ):
            stream, sr, chunk_size, used_fallback = gui.open_input_stream(22050)

        self.assertIs(stream, fake_stream)
        self.assertEqual(attempted_rates, [22050.0, 48000.0])
        self.assertEqual(sr, 48000.0)
        self.assertEqual(chunk_size, 4800)
        self.assertTrue(used_fallback)

    def test_raises_audio_input_error_when_no_device_or_all_rates_fail(self):
        with (
            patch.object(gui.sd, "InputStream", side_effect=sd.PortAudioError("No device")),
            patch.object(
                gui.sd,
                "query_devices",
                side_effect=sd.PortAudioError("No default input"),
            ),
        ):
            with self.assertRaises(gui.AudioInputError) as ctx:
                gui.open_input_stream(44100)
        self.assertIn("Microphone unavailable", str(ctx.exception))

        with (
            patch.object(gui.sd, "InputStream", side_effect=sd.PortAudioError("Unsupported")),
            patch.object(gui.sd, "query_devices", return_value={"default_samplerate": 48000.0}),
        ):
            with self.assertRaises(gui.AudioInputError) as ctx2:
                gui.open_input_stream(22050)
        self.assertIn("Could not open microphone", str(ctx2.exception))


class TestPitchAppRecording(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = gui.PitchApp()
        cls.app.withdraw()

    @classmethod
    def tearDownClass(cls):
        if cls.app.winfo_exists():
            cls.app.on_close()

    def setUp(self):
        self.app.is_recording = False
        self.app.fs = None
        self.app.ref_audio = None
        self.app.duration = 0
        self.app.ref_history = []
        self.app.user_history = []
        self.app.btn_load.configure(state="normal")
        self.app.btn_record.configure(state="disabled")
        self.app.btn_stop.configure(state="disabled")
        self.app.status.configure(text="Upload .wav to start")
        self.app.ax.clear()

    def _pump_until(self, predicate, timeout=3.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.app.update()
            if predicate():
                return True
            time.sleep(0.01)
        return False

    def test_normal_recording_completion_opens_report_and_restores_buttons(self):
        sr = 44100
        self.app.fs = sr
        self.app.ref_audio = _make_sine(440.0, sr, 0.3)
        self.app.duration = 0.3
        self.app.btn_record.configure(state="normal")

        chunk_len = int(sr * gui.CHUNK_DURATION_SEC)
        mic_chunks = [_make_sine(440.0, sr, 0.1).reshape(chunk_len, 1) for _ in range(3)]
        fake_stream = FakeInputStream(mic_chunks)

        with (
            patch.object(gui.sd, "InputStream", return_value=fake_stream),
            patch.object(gui.report_view, "ReportWindow") as mock_report,
        ):
            self.app.start_live()
            self.assertTrue(self.app.is_recording)
            self.assertEqual(self.app.btn_record.cget("state"), "disabled")
            self.assertEqual(self.app.btn_stop.cget("state"), "normal")
            self.assertEqual(self.app.btn_load.cget("state"), "disabled")

            done = self._pump_until(lambda: not self.app.is_recording)
            self.assertTrue(done, "Recording did not finish within timeout")

        self.assertTrue(fake_stream.closed)
        self.assertEqual(len(self.app.ref_history), 3)
        self.assertEqual(len(self.app.user_history), 3)
        self.assertEqual(self.app.btn_load.cget("state"), "normal")
        self.assertEqual(self.app.btn_record.cget("state"), "normal")
        self.assertEqual(self.app.btn_stop.cget("state"), "disabled")
        self.assertIn("Accuracy: 100.0%", self.app.status.cget("text"))
        mock_report.assert_called_once()
        score_result = mock_report.call_args.kwargs["score_result"]
        self.assertAlmostEqual(score_result.accuracy_percent, 100.0, places=6)

    def test_stop_recording_control_halts_early_and_restores_controls(self):
        sr = 44100
        self.app.fs = sr
        self.app.ref_audio = _make_sine(440.0, sr, 2.0)  # 20 chunks
        self.app.duration = 2.0
        self.app.btn_record.configure(state="normal")

        chunk_len = int(sr * gui.CHUNK_DURATION_SEC)
        mic_chunks = [_make_sine(440.0, sr, 0.1).reshape(chunk_len, 1) for _ in range(20)]
        fake_stream = FakeInputStream(mic_chunks, read_delay=0.04)

        with (
            patch.object(gui.sd, "InputStream", return_value=fake_stream),
            patch.object(gui.report_view, "ReportWindow") as mock_report,
        ):
            self.app.start_live()
            captured_two = self._pump_until(lambda: len(self.app.user_history) >= 2, timeout=2.0)
            self.assertTrue(captured_two)

            self.app.stop_live()
            self.assertEqual(self.app.btn_stop.cget("state"), "disabled")

            stopped = self._pump_until(lambda: not self.app.is_recording, timeout=2.0)
            self.assertTrue(stopped, "Stop recording did not complete cleanly")

        self.assertTrue(fake_stream.closed)
        self.assertGreater(len(self.app.user_history), 0)
        self.assertLess(len(self.app.user_history), 20)
        self.assertEqual(self.app.btn_load.cget("state"), "normal")
        self.assertEqual(self.app.btn_record.cget("state"), "normal")
        self.assertEqual(self.app.btn_stop.cget("state"), "disabled")
        self.assertTrue(self.app.status.cget("text").startswith("Stopped"))
        mock_report.assert_called_once()
        _, ref_arg, user_arg = mock_report.call_args.args
        score_result = mock_report.call_args.kwargs["score_result"]
        self.assertEqual(len(ref_arg), len(user_arg))
        self.assertGreater(len(user_arg), 0)
        self.assertLess(len(user_arg), 20)
        self.assertEqual(score_result.total_frames, len(user_arg))
        self.assertEqual(score_result.valid_comparisons, len(user_arg))

    def test_microphone_open_error_shows_message_and_allows_retry(self):
        sr = 44100
        self.app.fs = sr
        self.app.ref_audio = _make_sine(440.0, sr, 0.2)
        self.app.duration = 0.2
        self.app.btn_record.configure(state="normal")

        # First attempt fails because microphone is unavailable.
        with (
            patch.object(
                gui.sd,
                "InputStream",
                side_effect=sd.PortAudioError("Device unavailable"),
            ),
            patch.object(gui.sd, "query_devices", side_effect=sd.PortAudioError("No input")),
        ):
            self.app.start_live()
            failed = self._pump_until(lambda: not self.app.is_recording)
            self.assertTrue(failed)

        self.assertIn("Recording failed:", self.app.status.cget("text"))
        self.assertEqual(self.app.ref_history, [])
        self.assertEqual(self.app.user_history, [])
        self.assertEqual(self.app.btn_load.cget("state"), "normal")
        self.assertEqual(self.app.btn_record.cget("state"), "normal")
        self.assertEqual(self.app.btn_stop.cget("state"), "disabled")

        # Second attempt succeeds after microphone error.
        chunk_len = int(sr * gui.CHUNK_DURATION_SEC)
        mic_chunks = [_make_sine(440.0, sr, 0.1).reshape(chunk_len, 1) for _ in range(2)]
        fake_stream = FakeInputStream(mic_chunks)
        with (
            patch.object(gui.sd, "InputStream", return_value=fake_stream),
            patch.object(gui.report_view, "ReportWindow") as mock_report,
        ):
            self.app.start_live()
            recovered = self._pump_until(lambda: not self.app.is_recording)
            self.assertTrue(recovered)

        self.assertEqual(len(self.app.ref_history), 2)
        self.assertEqual(len(self.app.user_history), 2)
        self.assertIn("Accuracy: 100.0%", self.app.status.cget("text"))
        mock_report.assert_called_once()
        score_result = mock_report.call_args.kwargs["score_result"]
        self.assertEqual(score_result.valid_comparisons, 2)
        self.assertAlmostEqual(score_result.accuracy_percent, 100.0, places=6)

    def test_no_valid_pitch_comparisons_during_recording(self):
        sr = 44100
        self.app.fs = sr
        self.app.ref_audio = _make_sine(440.0, sr, 0.3)
        self.app.duration = 0.3
        self.app.btn_record.configure(state="normal")

        chunk_len = int(sr * gui.CHUNK_DURATION_SEC)
        silent_chunks = [np.zeros((chunk_len, 1), dtype=np.float32) for _ in range(3)]
        fake_stream = FakeInputStream(silent_chunks)

        with (
            patch.object(gui.sd, "InputStream", return_value=fake_stream),
            patch.object(gui.report_view, "ReportWindow") as mock_report,
        ):
            self.app.start_live()
            done = self._pump_until(lambda: not self.app.is_recording)
            self.assertTrue(done)

        self.assertTrue(fake_stream.closed)
        self.assertEqual(self.app.btn_load.cget("state"), "normal")
        self.assertEqual(self.app.btn_record.cget("state"), "normal")
        self.assertEqual(self.app.btn_stop.cget("state"), "disabled")
        self.assertIn("No valid pitch comparisons", self.app.status.cget("text"))
        self.assertEqual(self.app.ax.get_title(), "No valid pitch comparisons")
        mock_report.assert_called_once()
        score_result = mock_report.call_args.kwargs["score_result"]
        self.assertFalse(score_result.has_valid_comparisons)
        self.assertEqual(score_result.valid_comparisons, 0)
        self.assertIsNone(score_result.accuracy_percent)
        self.assertIsNone(score_result.mean_abs_cents_deviation)

    def test_reference_wav_shorter_than_one_chunk(self):
        sr = 44100
        short_samples = (_make_sine(440.0, sr, 0.05) * 32767).astype(np.int16)

        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = os.path.join(tmpdir, "short.wav")
            wavfile.write(wav_path, sr, short_samples)
            self.app.fs, self.app.ref_audio, self.app.duration = analyzer.load_reference(wav_path)
            self.app.btn_record.configure(state="normal")

            with (
                patch.object(gui.sd, "InputStream") as mock_stream,
                patch.object(gui.report_view, "ReportWindow") as mock_report,
            ):
                self.app.start_live()
                done = self._pump_until(lambda: not self.app.is_recording)
                self.assertTrue(done)

        mock_stream.assert_not_called()
        mock_report.assert_not_called()
        self.assertFalse(self.app.is_recording)
        self.assertEqual(
            self.app.status.cget("text"),
            "Recording failed: Reference audio is too short to record.",
        )
        self.assertEqual(self.app.btn_load.cget("state"), "normal")
        self.assertEqual(self.app.btn_record.cget("state"), "normal")
        self.assertEqual(self.app.btn_stop.cget("state"), "disabled")

    def test_mid_stream_read_error_recovers_cleanly(self):
        sr = 44100
        self.app.fs = sr
        self.app.ref_audio = _make_sine(440.0, sr, 0.3)
        self.app.duration = 0.3
        self.app.btn_record.configure(state="normal")

        fake_stream = FakeInputStream([], read_error=sd.PortAudioError("Stream disconnected"))
        with (
            patch.object(gui.sd, "InputStream", return_value=fake_stream),
            patch.object(gui.report_view, "ReportWindow") as mock_report,
        ):
            self.app.start_live()
            done = self._pump_until(lambda: not self.app.is_recording)
            self.assertTrue(done)

        self.assertTrue(fake_stream.closed)
        self.assertIn("Recording failed: Audio recording error", self.app.status.cget("text"))
        self.assertEqual(self.app.btn_record.cget("state"), "normal")
        self.assertEqual(self.app.btn_stop.cget("state"), "disabled")
        mock_report.assert_not_called()

    def test_sample_rate_fallback_end_to_end_scores_accurately(self):
        ref_sr = 22050
        mic_sr = 48000
        self.app.fs = ref_sr
        self.app.ref_audio = _make_sine(440.0, ref_sr, 0.3)
        self.app.duration = 0.3
        self.app.btn_record.configure(state="normal")

        mic_chunk_len = int(mic_sr * gui.CHUNK_DURATION_SEC)
        mic_chunks = [_make_sine(440.0, mic_sr, 0.1).reshape(mic_chunk_len, 1) for _ in range(3)]
        fake_stream = FakeInputStream(mic_chunks)

        def fake_factory(samplerate, channels, blocksize):
            if samplerate == float(ref_sr):
                raise sd.PortAudioError("22050 Hz unsupported on mic")
            return fake_stream

        with (
            patch.object(gui.sd, "InputStream", side_effect=fake_factory),
            patch.object(
                gui.sd,
                "query_devices",
                return_value={"default_samplerate": float(mic_sr)},
            ),
            patch.object(gui.report_view, "ReportWindow") as mock_report,
        ):
            self.app.start_live()
            done = self._pump_until(lambda: not self.app.is_recording)
            self.assertTrue(done)

        score_result = mock_report.call_args.kwargs["score_result"]
        self.assertEqual(score_result.valid_comparisons, 3)
        self.assertAlmostEqual(score_result.accuracy_percent, 100.0, places=6)

    def test_audio_worker_communicates_solely_via_queue_without_touching_widgets(self):
        ref_sr = 44100
        ref_audio = _make_sine(440.0, ref_sr, 0.2)
        stop_event = threading.Event()
        event_queue: queue.Queue = queue.Queue()
        fake_stream = FakeInputStream([_make_sine(440.0, ref_sr, 0.1).reshape(4410, 1)] * 2)

        # Replace widget references with sentinel objects that would fail if called by worker.
        with (
            patch.object(gui.sd, "InputStream", return_value=fake_stream),
            patch.object(self.app, "status", side_effect=AssertionError("Worker touched status")),
            patch.object(
                self.app,
                "btn_record",
                side_effect=AssertionError("Worker touched btn_record"),
            ),
            patch.object(
                self.app,
                "btn_stop",
                side_effect=AssertionError("Worker touched btn_stop"),
            ),
            patch.object(self.app, "canvas", side_effect=AssertionError("Worker touched canvas")),
        ):
            self.app._audio_worker(ref_sr, ref_audio, stop_event, event_queue)

        events = []
        while not event_queue.empty():
            events.append(event_queue.get_nowait())
        self.assertEqual([e[0] for e in events], ["sample", "sample", "finished"])


if __name__ == "__main__":
    unittest.main()
