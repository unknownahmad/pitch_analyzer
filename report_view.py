import math
import numbers

import customtkinter as ctk
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

import analyzer

DEFAULT_CHUNK_DURATION_SEC: float = 0.1
DEFAULT_TABLE_INTERVAL_SEC: float = 0.5


def _valid_pitch_or_none(value) -> float | None:
    """Return a finite positive pitch in Hz, or None for undetected/invalid readings."""
    if value is None or isinstance(value, (bool, np.bool_)):
        return None
    if not isinstance(value, (numbers.Real, np.number)):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric) or numeric <= 0.0:
        return None
    return numeric


def _validate_positive_duration(value: float, name: str) -> float:
    """Ensure a duration/interval parameter is a finite positive number."""
    if value is None or isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    if not isinstance(value, (numbers.Real, np.number)):
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric <= 0.0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return numeric


def build_session_summary(score_result: analyzer.PitchScoreResult) -> dict[str, str]:
    """Format session scoring metrics into clear display strings."""
    tolerance_text = f"±{score_result.tolerance_cents:.0f} cents"
    valid_text = str(score_result.valid_comparisons)
    ignored_text = str(score_result.ignored_frames)

    if score_result.has_valid_comparisons:
        accuracy_text = f"{score_result.accuracy_percent:.1f}%"
        deviation_text = f"{score_result.mean_abs_cents_deviation:.1f} cents"
        headline = (
            f"Accuracy ({tolerance_text}): {accuracy_text}  |  "
            f"Mean Abs Deviation: {deviation_text}"
        )
    else:
        accuracy_text = "N/A"
        deviation_text = "N/A"
        headline = f"No valid pitch comparisons  |  Tolerance: {tolerance_text}"

    details = f"Valid Comparisons: {valid_text}  |  Ignored Frames: {ignored_text}"
    return {
        "accuracy": accuracy_text,
        "tolerance": tolerance_text,
        "mean_deviation": deviation_text,
        "valid_comparisons": valid_text,
        "ignored_frames": ignored_text,
        "headline": headline,
        "details": details,
    }


def prepare_pitch_series(
    pitches,
    chunk_duration_sec: float = DEFAULT_CHUNK_DURATION_SEC,
) -> tuple[list[float], list[float]]:
    """Convert pitch readings to (times_sec, hz_with_nan_gaps) for plotting."""
    chunk_sec = _validate_positive_duration(chunk_duration_sec, "chunk_duration_sec")
    times = [i * chunk_sec for i in range(len(pitches))]
    values = []
    for pitch in pitches:
        valid = _valid_pitch_or_none(pitch)
        values.append(valid if valid is not None else math.nan)
    return times, values


def resolve_table_sampling(
    chunk_duration_sec: float = DEFAULT_CHUNK_DURATION_SEC,
    interval_sec: float = DEFAULT_TABLE_INTERVAL_SEC,
) -> tuple[int, float]:
    """Return (chunk_step, actual_interval_sec) achievable for the given chunk duration."""
    chunk_sec = _validate_positive_duration(chunk_duration_sec, "chunk_duration_sec")
    interval = _validate_positive_duration(interval_sec, "interval_sec")
    step = max(1, int(round(interval / chunk_sec)))
    return step, step * chunk_sec


def _format_seconds(seconds: float) -> str:
    """Format a time or interval in seconds cleanly without losing precision."""
    if abs(seconds) < 1e-12:
        return "0.0"
    rounded = float(f"{seconds:.12g}")
    if abs(rounded * 10.0 - round(rounded * 10.0)) < 1e-9:
        return f"{rounded:.1f}"
    return f"{rounded:.12f}".rstrip("0").rstrip(".")


def format_table_title(
    chunk_duration_sec: float = DEFAULT_CHUNK_DURATION_SEC,
    interval_sec: float = DEFAULT_TABLE_INTERVAL_SEC,
) -> str:
    """Build the data-table window title using the actual achievable sampling interval."""
    _, actual_interval_sec = resolve_table_sampling(chunk_duration_sec, interval_sec)
    return f"Time-Series Data ({_format_seconds(actual_interval_sec)}s Intervals)"


def build_time_series_rows(
    ref_history,
    user_history,
    chunk_duration_sec: float = DEFAULT_CHUNK_DURATION_SEC,
    interval_sec: float = DEFAULT_TABLE_INTERVAL_SEC,
) -> list[tuple[str, str, str, str]]:
    """Build formatted (time, target_hz, user_hz, diff_cents) rows for the data table."""
    chunk_sec = _validate_positive_duration(chunk_duration_sec, "chunk_duration_sec")
    step, _ = resolve_table_sampling(chunk_sec, interval_sec)
    pair_count = min(len(ref_history), len(user_history))
    rows: list[tuple[str, str, str, str]] = []

    for i in range(0, pair_count, step):
        time_text = _format_seconds(i * chunk_sec)
        ref_val = _valid_pitch_or_none(ref_history[i])
        user_val = _valid_pitch_or_none(user_history[i])
        cents = analyzer.pitch_difference_cents(ref_history[i], user_history[i])

        ref_text = f"{ref_val:.1f}" if ref_val is not None else "N/A"
        user_text = f"{user_val:.1f}" if user_val is not None else "N/A"
        diff_text = f"{cents:+.1f}" if cents is not None else "N/A"
        rows.append((time_text, ref_text, user_text, diff_text))

    return rows


class ReportWindow(ctk.CTkToplevel):
    def __init__(
        self,
        parent,
        ref_history,
        user_history,
        score_result=None,
        chunk_duration_sec: float = DEFAULT_CHUNK_DURATION_SEC,
        table_interval_sec: float = DEFAULT_TABLE_INTERVAL_SEC,
    ):
        super().__init__(parent)
        self.title("Post-Session Analysis Report")
        self.geometry("1100x800")
        self.attributes('-topmost', True)

        self.ref_history = ref_history
        self.user_history = user_history
        self.chunk_duration_sec = _validate_positive_duration(
            chunk_duration_sec,
            "chunk_duration_sec",
        )
        self.table_interval_sec = _validate_positive_duration(
            table_interval_sec,
            "table_interval_sec",
        )
        self.score_result = (
            score_result
            if score_result is not None
            else analyzer.calculate_final_score(ref_history, user_history)
        )
        self.summary = build_session_summary(self.score_result)

        btn_frame = ctk.CTkFrame(self, fg_color="transparent")
        btn_frame.pack(fill="x", pady=(20, 0), padx=20)

        summary_frame = ctk.CTkFrame(btn_frame, fg_color="transparent")
        summary_frame.pack(side="left")

        self.summary_headline_label = ctk.CTkLabel(
            summary_frame,
            text=self.summary["headline"],
            font=("Helvetica", 14, "bold"),
        )
        self.summary_headline_label.pack(anchor="w")

        self.summary_details_label = ctk.CTkLabel(
            summary_frame,
            text=self.summary["details"],
            font=("Helvetica", 12),
        )
        self.summary_details_label.pack(anchor="w")

        btn_table = ctk.CTkButton(
            btn_frame,
            text="Open Time-Series Data Table",
            command=self.open_data_table,
        )
        btn_table.pack(side="right")

        self.setup_graphs()

    def _style_axis(self, ax, title: str):
        ax.set_facecolor('#2b2b2b')
        ax.set_title(title, color="white")
        ax.set_xlabel("Time (s)", color="white")
        ax.set_ylabel("Pitch (Hz)", color="white")
        ax.tick_params(colors='white')
        ax.grid(True, color="#444444", alpha=0.5)

    def setup_graphs(self):
        ref_times, ref_values = prepare_pitch_series(self.ref_history, self.chunk_duration_sec)
        user_times, user_values = prepare_pitch_series(self.user_history, self.chunk_duration_sec)

        fig = plt.figure(figsize=(10, 6))
        fig.patch.set_facecolor('#2b2b2b')
        gs = gridspec.GridSpec(2, 2, figure=fig)

        ax1 = fig.add_subplot(gs[0, :])
        ax2 = fig.add_subplot(gs[1, 0])
        ax3 = fig.add_subplot(gs[1, 1])

        ax1.plot(ref_times, ref_values, label="Target (Hz)", color="#00ff00", linewidth=2)
        ax1.plot(
            user_times,
            user_values,
            label="User (Hz)",
            color="#ff3333",
            linestyle="--",
            linewidth=2,
        )
        self._style_axis(ax1, "Combined Pitch Comparison")
        ax1.legend(facecolor='#2b2b2b', labelcolor='white')

        ax2.plot(ref_times, ref_values, color="#00ff00", linewidth=2)
        self._style_axis(ax2, "Target Reference Pitch")

        ax3.plot(user_times, user_values, color="#ff3333", linewidth=2)
        self._style_axis(ax3, "User Recorded Pitch")

        plt.tight_layout()
        self.fig = fig
        self.axes = (ax1, ax2, ax3)
        canvas = FigureCanvasTkAgg(fig, master=self)
        canvas.get_tk_widget().pack(fill="both", expand=True, pady=10, padx=20)

    def open_data_table(self):
        table_window = ctk.CTkToplevel(self)
        table_window.title(
            format_table_title(self.chunk_duration_sec, self.table_interval_sec)
        )
        table_window.geometry("700x600")
        table_window.attributes('-topmost', True)

        frame = ctk.CTkScrollableFrame(table_window)
        frame.pack(fill="both", expand=True, padx=20, pady=20)

        headers = ["Time (s)", "Target (Hz)", "User (Hz)", "Diff (cents)"]
        for i, h in enumerate(headers):
            ctk.CTkLabel(
                frame,
                text=h,
                font=("Helvetica", 12, "bold"),
                width=140,
            ).grid(row=0, column=i, padx=5, pady=5)

        rows = build_time_series_rows(
            self.ref_history,
            self.user_history,
            chunk_duration_sec=self.chunk_duration_sec,
            interval_sec=self.table_interval_sec,
        )
        if not rows:
            ctk.CTkLabel(frame, text="No recorded pitch data available.").grid(
                row=1,
                column=0,
                columnspan=4,
                pady=10,
            )
            return table_window

        for row_idx, (time_text, ref_text, user_text, diff_text) in enumerate(rows, start=1):
            ctk.CTkLabel(frame, text=time_text, width=140).grid(row=row_idx, column=0, pady=2)
            ctk.CTkLabel(frame, text=ref_text, width=140).grid(row=row_idx, column=1, pady=2)
            ctk.CTkLabel(frame, text=user_text, width=140).grid(row=row_idx, column=2, pady=2)
            ctk.CTkLabel(frame, text=diff_text, width=140).grid(row=row_idx, column=3, pady=2)

        return table_window
