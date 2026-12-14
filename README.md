# Real-Time Vocal Pitch Analyzer

A desktop Python application that tracks live vocal pitch from a microphone against a reference `.wav` track in real time, evaluates pitch accuracy in musical cents, and generates a post-session analysis report.

## Problem Solved

Comparing vocal pitch with a fixed Hertz threshold (for example, `±15 Hz`) is musically inconsistent across registers: a `10 Hz` difference at `100 Hz` is more than a semitone off (`~165 cents`), whereas `15 Hz` at `880 Hz` is barely noticeable (`~29 cents`).

This application evaluates pitch differences logarithmically in **cents**:

```text
cents = 1200 * log2(user_pitch / reference_pitch)
```

Using a `±50 cents` (half-semitone) accuracy tolerance gives consistent intonation feedback across low, mid, and high vocal registers while ignoring frames where pitch is undetected or silent.

## Main Features

- **WAV Reference Loading**: Loads mono or multi-channel `.wav` files, using the first channel (index 0), and validates sample rate and non-empty audio.
- **Autocorrelation Pitch Detection**: Estimates fundamental frequency ($f_0$) in the `50–1000 Hz` vocal range using Hanning-windowed autocorrelation with DC-offset removal, integer PCM normalization, and peak/RMS silence filtering.
- **Cents-Based Accuracy Scoring**: Computes accuracy percentage within `±50 cents`, mean absolute cents deviation, valid comparison count, and ignored frames (`PitchScoreResult`), avoiding misleading `0.0%` scores when no valid comparisons exist.
- **Live Recording Dashboard**: Dark-themed `CustomTkinter` interface displaying a scrolling real-time comparison of target (green) vs. user (red) pitch, with `Start Real-Time` and `Stop Recording` controls, automatic microphone sample-rate fallback, thread-safe queue updates, and clear error recovery.
- **Post-Session Analysis Report**: Opens a report window with session summary metrics, three Matplotlib plots (`Combined Pitch Comparison`, `Target Reference Pitch`, and `User Recorded Pitch`) that display undetected frames as gaps, and a time-series table sampled at `0.5s` intervals (or the nearest achievable interval for the chunk duration) showing `N/A` for undetected values.

## Technologies & Libraries

- **Python 3.10+** (tested on Python 3.14)
- **NumPy** & **SciPy** (`scipy.io.wavfile`) for signal normalization, autocorrelation, and WAV I/O
- **sounddevice** for live microphone capture
- **CustomTkinter** for the desktop GUI
- **Matplotlib** for live plotting and post-session multi-panel graphs
- **unittest** & **Ruff** for automated testing and linting

## Screenshots

### Main Application Window
![Main application window](docs/screenshots/main-window.png)

### Post-Session Analysis Report
![Post-session analysis report](docs/screenshots/analysis-report.png)

### Time-Series Data Table
![Time-series data table](docs/screenshots/time-series-table.png)

## Installation

### Prerequisites

- Python `3.10` or newer
- A working microphone for live recording (PortAudio is bundled with `sounddevice` on most macOS and Windows installations; on Debian/Ubuntu Linux, install `libportaudio2` / `portaudio19-dev` if needed)

### Setup

```bash
git clone https://github.com/unknownahmad/pitch_analyzer.git
cd pitch_analyzer
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Launching the Application

```bash
python3 gui.py
```

1. Click **Browse Reference** and select a `.wav` reference track.
2. Click **Start Real-Time** to begin capturing microphone audio in `0.1s` chunks.
3. Click **Stop Recording** at any time for a partial session report, or let recording run to the end of the reference track.
4. Review the **Post-Session Analysis Report** and click **Open Time-Series Data Table** to inspect sampled timestamps, frequencies, and cents deviations.

## Running Automated Tests

All 40 automated tests mock audio hardware (`sounddevice`) and can be run without a physical microphone:

```bash
python3 -m unittest discover -s tests -v
```

Optional lint check (requires `ruff`, e.g., `pip install ruff`):

```bash
python3 -m ruff check .
```

## Project Structure

```text
pitch_analyzer/
├── analyzer.py              # WAV loading, Hanning-windowed autocorrelation, cents scoring
├── gui.py                   # CustomTkinter main window, input stream fallback, worker queue
├── report_view.py           # Post-session summary, Matplotlib graphs, and time-series table
├── requirements.txt         # Runtime Python dependencies
├── pyproject.toml           # Ruff linter configuration
├── docs/
│   └── screenshots/         # Application screenshots referenced in README.md
└── tests/
    ├── __init__.py          # Shared withdrawn Tk root fixture for GUI tests
    ├── test_analyzer.py     # Unit tests for cents scoring, DSP edge cases, and WAV loading
    ├── test_recording.py    # Unit/GUI tests for stream fallback, stop control, and error recovery
    └── test_report_view.py  # Unit/GUI tests for summary metrics, graph gaps, and table intervals
```

## Limitations & Potential Improvements

- **Monophonic Input Assumption**: Autocorrelation expects a clean, single-voice reference track and vocal input; polyphonic backing tracks or loud background noise reduce pitch tracking reliability.
- **WAV Reference Format**: Only uncompressed `.wav` files are supported via `scipy.io.wavfile`.
- **No Simultaneous Reference Playback**: The app analyzes chunks of the reference `.wav` alongside live microphone capture without playing the reference audio back through speakers/headphones.
- **Possible Future Improvements**: Synchronized reference audio playback, selectable microphone input device in the GUI, and CSV export from the time-series report table.
