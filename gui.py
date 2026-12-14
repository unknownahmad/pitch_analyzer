import math
import queue
import threading

import customtkinter as ctk
import matplotlib.pyplot as plt
import sounddevice as sd
from customtkinter import filedialog
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

import analyzer
import report_view

CHUNK_DURATION_SEC: float = 0.1
POLL_INTERVAL_MS: int = 50
FALLBACK_SAMPLE_RATES: tuple[float, ...] = (44100.0, 48000.0)

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


class AudioInputError(RuntimeError):
    """Raised when an audio input stream cannot be opened at any supported sample rate."""


def _is_valid_sample_rate(value) -> bool:
    """Return True if value is a finite positive real sample rate."""
    if value is None or isinstance(value, bool):
        return False
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(numeric) and numeric > 0.0


def open_input_stream(target_sr: float, chunk_duration_sec: float = CHUNK_DURATION_SEC):
    """Open a mono sounddevice InputStream, falling back to device-supported rates if needed."""
    if not _is_valid_sample_rate(target_sr):
        raise AudioInputError(f"Invalid target sample rate: {target_sr!r}")

    requested_sr = float(target_sr)
    target_chunk = max(1, int(round(requested_sr * chunk_duration_sec)))

    try:
        stream = sd.InputStream(samplerate=requested_sr, channels=1, blocksize=target_chunk)
        return stream, requested_sr, target_chunk, False
    except (sd.PortAudioError, ValueError, OSError) as primary_err:
        try:
            device_info = sd.query_devices(kind="input")
        except (sd.PortAudioError, ValueError, OSError, TypeError) as query_err:
            raise AudioInputError(f"Microphone unavailable: {primary_err}") from query_err

        candidates: list[float] = []
        default_sr = device_info.get("default_samplerate") if hasattr(device_info, "get") else None
        if _is_valid_sample_rate(default_sr):
            default_rate = float(default_sr)
            if default_rate != requested_sr:
                candidates.append(default_rate)

        for rate in FALLBACK_SAMPLE_RATES:
            if rate != requested_sr and rate not in candidates:
                candidates.append(rate)

        last_err: Exception = primary_err
        for cand_sr in candidates:
            cand_chunk = max(1, int(round(cand_sr * chunk_duration_sec)))
            try:
                stream = sd.InputStream(samplerate=cand_sr, channels=1, blocksize=cand_chunk)
                return stream, cand_sr, cand_chunk, True
            except (sd.PortAudioError, ValueError, OSError) as exc:
                last_err = exc

        raise AudioInputError(
            f"Could not open microphone at {requested_sr:.0f} Hz or fallback rates: {last_err}"
        ) from last_err


class PitchApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Real-Time Vocal Analyzer")
        self.geometry("1000x700")
        self.fs = None
        self.ref_audio = None
        self.duration = 0
        self.is_recording = False
        self.ref_history = []
        self.user_history = []
        self._stop_event = threading.Event()
        self._event_queue: queue.Queue = queue.Queue()
        self._worker_thread: threading.Thread | None = None
        self._poll_job = None
        self._is_closing = False
        self.setup_ui()
        self.protocol("WM_DELETE_WINDOW", self.on_close)

    def setup_ui(self):
        self.control_frame = ctk.CTkFrame(self)
        self.control_frame.pack(pady=20, padx=20, fill="x")
        self.btn_load = ctk.CTkButton(
            self.control_frame,
            text="Browse Reference",
            command=self.load_audio,
        )
        self.btn_load.pack(side="left", padx=20)
        self.btn_record = ctk.CTkButton(
            self.control_frame,
            text="Start Real-Time",
            command=self.start_live,
            state="disabled",
            fg_color="darkred",
        )
        self.btn_record.pack(side="left", padx=20)
        self.btn_stop = ctk.CTkButton(
            self.control_frame,
            text="Stop Recording",
            command=self.stop_live,
            state="disabled",
        )
        self.btn_stop.pack(side="left", padx=10)
        self.status = ctk.CTkLabel(
            self.control_frame,
            text="Upload .wav to start",
            font=("Helvetica", 14),
        )
        self.status.pack(side="right", padx=20)

        self.graph_frame = ctk.CTkFrame(self)
        self.graph_frame.pack(pady=10, padx=20, fill="both", expand=True)
        self.fig, self.ax = plt.subplots()
        self.fig.patch.set_facecolor('#2b2b2b')
        self.ax.set_facecolor('#2b2b2b')
        self.ax.tick_params(colors='white')
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.graph_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def load_audio(self):
        if self.is_recording:
            return
        path = filedialog.askopenfilename(filetypes=[("WAV Audio", "*.wav")])
        if not path:
            return
        try:
            self.fs, self.ref_audio, self.duration = analyzer.load_reference(path)
        except Exception as exc:
            self.status.configure(text=f"Failed to load WAV: {exc}")
            self.btn_record.configure(state="normal" if self.ref_audio is not None else "disabled")
            return

        self.status.configure(text=f"Ready: {self.duration:.1f}s ({self.fs} Hz)")
        self.btn_record.configure(state="normal")

    def start_live(self):
        if self.is_recording or self.ref_audio is None or self.fs is None:
            return

        self.ref_history = []
        self.user_history = []
        self._stop_event = threading.Event()
        self._event_queue = queue.Queue()
        self.is_recording = True

        self.btn_load.configure(state="disabled")
        self.btn_record.configure(state="disabled")
        self.btn_stop.configure(state="normal")
        self.status.configure(text="Recording...")

        self._worker_thread = threading.Thread(
            target=self._audio_worker,
            args=(self.fs, self.ref_audio, self._stop_event, self._event_queue),
            daemon=True,
        )
        self._worker_thread.start()
        self._poll_events()

    def stop_live(self):
        if not self.is_recording:
            return
        self._stop_event.set()
        self.btn_stop.configure(state="disabled")
        self.status.configure(text="Stopping recording...")

    def _audio_worker(self, ref_fs, ref_audio, stop_event, event_queue):
        """Capture microphone audio and push pitch samples or lifecycle events to the GUI queue."""
        try:
            ref_chunk_size = max(1, int(round(ref_fs * CHUNK_DURATION_SEC)))
            total_chunks = len(ref_audio) // ref_chunk_size
            if total_chunks == 0:
                event_queue.put(("error", "Reference audio is too short to record."))
                return

            stream, input_fs, input_chunk_size, used_fallback = open_input_stream(
                ref_fs,
                CHUNK_DURATION_SEC,
            )
            if used_fallback:
                event_queue.put(
                    ("status", f"Recording... (mic {input_fs:.0f} Hz, ref {ref_fs:.0f} Hz)")
                )

            with stream:
                for i in range(total_chunks):
                    if stop_event.is_set():
                        event_queue.put(("stopped",))
                        return
                    user_chunk, _ = stream.read(input_chunk_size)
                    if stop_event.is_set():
                        event_queue.put(("stopped",))
                        return

                    ref_chunk = ref_audio[i * ref_chunk_size : (i + 1) * ref_chunk_size]
                    ref_pitch = analyzer.get_pitch_autocorr(ref_chunk, ref_fs)
                    user_pitch = analyzer.get_pitch_autocorr(user_chunk, input_fs)
                    event_queue.put(("sample", ref_pitch, user_pitch))

            event_queue.put(("finished",))
        except AudioInputError as exc:
            event_queue.put(("error", str(exc)))
        except (sd.PortAudioError, OSError, ValueError) as exc:
            event_queue.put(("error", f"Audio recording error: {exc}"))
        except Exception as exc:
            event_queue.put(("error", f"Unexpected recording error: {exc}"))

    def _poll_events(self):
        self._poll_job = None
        if self._is_closing:
            return

        updated_plot = False
        terminal_handled = False

        while True:
            try:
                event = self._event_queue.get_nowait()
            except queue.Empty:
                break

            kind = event[0]
            if kind == "status":
                self.status.configure(text=event[1])
            elif kind == "sample":
                self.ref_history.append(event[1])
                self.user_history.append(event[2])
                updated_plot = True
            elif kind == "finished":
                self._finish_session(stopped_early=False)
                terminal_handled = True
                break
            elif kind == "stopped":
                self._finish_session(stopped_early=True)
                terminal_handled = True
                break
            elif kind == "error":
                self._handle_recording_error(event[1])
                terminal_handled = True
                break

        if terminal_handled:
            return

        if updated_plot and self.is_recording:
            self._redraw_live_plot()

        if self.is_recording and not self._is_closing:
            self._poll_job = self.after(POLL_INTERVAL_MS, self._poll_events)

    def _redraw_live_plot(self):
        self.ax.clear()
        self.ax.plot(self.ref_history[-50:], color="#00ff00", linewidth=3)
        self.ax.plot(self.user_history[-50:], color="#ff3333", linewidth=3)
        self.ax.set_ylim(50, 600)
        self.canvas.draw()

    def _restore_idle_controls(self):
        self.is_recording = False
        self.btn_load.configure(state="normal")
        self.btn_record.configure(state="normal" if self.ref_audio is not None else "disabled")
        self.btn_stop.configure(state="disabled")

    def _finish_session(self, stopped_early: bool):
        self._restore_idle_controls()
        if not self.user_history:
            msg = (
                "Recording stopped (no audio captured)"
                if stopped_early
                else "Recording finished (no audio captured)"
            )
            self.status.configure(text=msg)
            return

        score_result = analyzer.calculate_final_score(self.ref_history, self.user_history)
        self._redraw_live_plot()
        prefix = "Stopped" if stopped_early else "Done"
        if score_result.has_valid_comparisons:
            title = (
                f"Accuracy: {score_result.accuracy_percent:.1f}% | "
                f"Mean Dev: {score_result.mean_abs_cents_deviation:.1f} cents"
            )
            status_text = (
                f"{prefix} — Accuracy: {score_result.accuracy_percent:.1f}% "
                f"({score_result.mean_abs_cents_deviation:.1f} cents)"
            )
        else:
            title = "No valid pitch comparisons"
            status_text = f"{prefix} — No valid pitch comparisons"

        self.ax.set_title(title, color="white")
        self.canvas.draw()
        self.status.configure(text=status_text)
        report_view.ReportWindow(
            self,
            list(self.ref_history),
            list(self.user_history),
            score_result=score_result,
            chunk_duration_sec=CHUNK_DURATION_SEC,
        )

    def _handle_recording_error(self, message: str):
        self._restore_idle_controls()
        self.status.configure(text=f"Recording failed: {message}")

    def on_close(self):
        self._is_closing = True
        self._stop_event.set()
        if self._poll_job is not None:
            try:
                self.after_cancel(self._poll_job)
            except Exception:
                pass
            self._poll_job = None
        plt.close(self.fig)
        self.destroy()


if __name__ == "__main__":
    app = PitchApp()
    app.mainloop()
