import math
import numbers
from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy.io import wavfile

DEFAULT_CENTS_TOLERANCE: float = 50.0
MIN_PITCH_HZ: float = 50.0
MAX_PITCH_HZ: float = 1000.0
SILENCE_PEAK_THRESHOLD: float = 0.01
SILENCE_RMS_THRESHOLD: float = 0.003
MIN_AUTOCORR_SAMPLES: int = 4


@dataclass(frozen=True)
class PitchScoreResult:
    """Structured pitch accuracy metrics derived from cents differences."""

    accuracy_percent: float | None
    mean_abs_cents_deviation: float | None
    valid_comparisons: int
    accurate_comparisons: int
    total_frames: int
    ignored_frames: int
    tolerance_cents: float = DEFAULT_CENTS_TOLERANCE

    @property
    def has_valid_comparisons(self) -> bool:
        return self.valid_comparisons > 0


def load_reference(filepath):
    """Load a reference WAV file and return (sample_rate, mono_audio, duration_seconds)."""
    fs, audio = wavfile.read(filepath)
    if fs <= 0:
        raise ValueError(f"Invalid WAV sample rate: {fs}")
    if audio.size == 0:
        raise ValueError("Reference WAV file contains no audio samples.")
    if audio.ndim > 1:
        audio = audio[:, 0]
    duration = len(audio) / float(fs)
    return int(fs), audio, duration


def _is_real_number(value) -> bool:
    """Return True if value is a finite real scalar (excluding booleans and strings)."""
    if value is None or isinstance(value, (bool, np.bool_)):
        return False
    if not isinstance(value, (numbers.Real, np.number)):
        return False
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(numeric)


def _is_valid_pitch(value) -> bool:
    """Return True if value is a finite positive pitch frequency in Hz."""
    if not _is_real_number(value):
        return False
    return float(value) > 0.0


def pitch_difference_cents(reference_pitch, user_pitch) -> float | None:
    """Compute signed pitch deviation in cents: 1200 * log2(user_pitch / reference_pitch)."""
    if not (_is_valid_pitch(reference_pitch) and _is_valid_pitch(user_pitch)):
        return None
    ref_hz = float(reference_pitch)
    user_hz = float(user_pitch)
    ratio = user_hz / ref_hz
    if ratio <= 0.0 or not math.isfinite(ratio):
        return None
    return 1200.0 * math.log2(ratio)


def get_pitch_autocorr(signal, sr) -> float:
    """Estimate fundamental frequency (Hz) via Hanning-windowed autocorrelation."""
    if not _is_real_number(sr):
        return 0.0
    sample_rate = float(sr)
    if sample_rate <= 0.0 or sample_rate < 2.0 * MIN_PITCH_HZ:
        return 0.0

    if signal is None:
        return 0.0
    try:
        arr = np.asarray(signal)
    except (TypeError, ValueError):
        return 0.0

    if arr.size == 0 or arr.dtype == np.bool_ or np.iscomplexobj(arr):
        return 0.0
    if not np.issubdtype(arr.dtype, np.number):
        return 0.0

    if arr.ndim == 0 or arr.ndim > 2:
        return 0.0
    if arr.ndim == 2:
        if arr.shape[0] == 0 or arr.shape[1] == 0:
            return 0.0
        if arr.shape[1] == 1:
            arr = arr[:, 0]
        elif arr.shape[0] == 1:
            arr = arr[0, :]
        else:
            arr = arr[:, 0]

    # Normalize integer PCM to [-1.0, 1.0] so silence thresholds behave consistently
    # across int16 WAV files and float32 microphone input, and avoid int16(-32768) overflow.
    if arr.dtype == np.uint8:
        samples = (arr.astype(np.float64) - 128.0) / 128.0
    elif np.issubdtype(arr.dtype, np.integer):
        scale = float(np.iinfo(arr.dtype).max) + 1.0
        samples = arr.astype(np.float64) / scale
    else:
        samples = arr.astype(np.float64, copy=False)

    if not np.all(np.isfinite(samples)):
        return 0.0

    min_lag = max(1, int(sample_rate / MAX_PITCH_HZ))
    min_samples = max(MIN_AUTOCORR_SAMPLES, 2 * min_lag)
    if len(samples) < min_samples:
        return 0.0

    samples = samples - np.mean(samples)
    peak_amp = float(np.max(np.abs(samples)))
    rms = float(np.sqrt(np.mean(samples * samples)))
    if peak_amp < SILENCE_PEAK_THRESHOLD or rms < SILENCE_RMS_THRESHOLD:
        return 0.0

    window = np.hanning(len(samples))
    windowed = samples * window

    corr = np.correlate(windowed, windowed, mode="full")
    corr = corr[len(corr) // 2:]
    if len(corr) < 2 or not np.all(np.isfinite(corr)) or corr[0] <= 0.0:
        return 0.0

    d_corr = np.diff(corr)
    start_search = np.where(d_corr > 0)[0]
    if len(start_search) == 0:
        return 0.0

    search_start = int(start_search[0])
    search_area = corr[search_start:]
    peak_idx = int(np.argmax(search_area)) + search_start
    if peak_idx <= 0 or corr[peak_idx] <= 0.0:
        return 0.0

    freq = float(sample_rate / peak_idx)
    max_detectable_hz = min(MAX_PITCH_HZ, sample_rate / 2.0)
    if freq > max_detectable_hz or freq < MIN_PITCH_HZ:
        return 0.0

    return freq


def calculate_final_score(
    ref_pitches: Iterable[float],
    user_pitches: Iterable[float],
    tolerance_cents: float = DEFAULT_CENTS_TOLERANCE,
) -> PitchScoreResult:
    """Compare reference and user pitch sequences in cents and return structured metrics."""
    if not _is_real_number(tolerance_cents) or float(tolerance_cents) < 0.0:
        raise ValueError(
            f"tolerance_cents must be a non-negative finite number, got {tolerance_cents!r}"
        )
    tolerance = float(tolerance_cents)

    total_frames = 0
    ignored_frames = 0
    valid_comparisons = 0
    accurate_comparisons = 0
    abs_cents_sum = 0.0

    for ref_pitch, user_pitch in zip(ref_pitches, user_pitches):
        total_frames += 1
        cents = pitch_difference_cents(ref_pitch, user_pitch)
        if cents is None:
            ignored_frames += 1
            continue

        valid_comparisons += 1
        abs_cents = abs(cents)
        abs_cents_sum += abs_cents
        if abs_cents <= tolerance + 1e-9:
            accurate_comparisons += 1

    if valid_comparisons == 0:
        return PitchScoreResult(
            accuracy_percent=None,
            mean_abs_cents_deviation=None,
            valid_comparisons=0,
            accurate_comparisons=0,
            total_frames=total_frames,
            ignored_frames=ignored_frames,
            tolerance_cents=tolerance,
        )

    accuracy_percent = (accurate_comparisons / valid_comparisons) * 100.0
    mean_abs_cents_deviation = abs_cents_sum / valid_comparisons
    return PitchScoreResult(
        accuracy_percent=accuracy_percent,
        mean_abs_cents_deviation=mean_abs_cents_deviation,
        valid_comparisons=valid_comparisons,
        accurate_comparisons=accurate_comparisons,
        total_frames=total_frames,
        ignored_frames=ignored_frames,
        tolerance_cents=tolerance,
    )
