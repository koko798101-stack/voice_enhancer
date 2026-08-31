"""
speed_detector.py
------------------
Estimates whether a speaker is talking slowly, quickly, or at a natural pace,
and recommends a *gentle* playback-speed correction factor.

There is no ground-truth "words per minute" available without full ASR, so
this module uses a well-established proxy: the density of onset events
(consonant/vowel attacks) per second of active speech, measured via
spectral-flux onset detection.

IMPLEMENTATION NOTE (Windows / Python 3.14 compatibility):
This module intentionally avoids `librosa`. librosa pulls in `numba` and
`soxr` (compiled extensions) which are frequently unavailable or broken on
brand-new CPython versions before those projects ship matching wheels --
this is exactly what caused the "DLL load failed while importing soxr_ext"
error. Everything below is implemented with only `numpy`, `scipy`, and
`soundfile`, all of which have solid, actively-maintained Windows wheels.

This is a heuristic, not a transcription-based WPM counter. It is designed
to be robust to different voices and recording conditions while staying
conservative (never over-corrects) -- see _ratio_to_speed() for the hard
bounds.
"""

from __future__ import annotations

import numpy as np
import soundfile as sf
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import stft, find_peaks


# A speaking rate of ~4.0-4.5 onset-events/sec of *active* speech is a
# reasonable "natural" reference for conversational English speech.
REFERENCE_RATE = 4.3

# Ratio bounds used to build the interpolation curve below.
RATIO_SLOW_FLOOR = 0.55   # extremely slow speech ratio
RATIO_SLOW_CEIL = 0.95    # anything above this is considered "natural-ish"
RATIO_FAST_FLOOR = 1.05   # anything below this is considered "natural-ish"
RATIO_FAST_CEIL = 1.65    # extremely fast speech ratio

# Output speed limits, matching the spec.
SPEED_NORMAL = 1.00
SPEED_SLOW_MIN = 1.05     # slightly slow speech -> smallest speed-up
SPEED_SLOW_MAX = 1.20     # very slow speech -> largest speed-up
SPEED_FAST_MIN = 0.98     # slightly fast speech -> smallest slow-down
SPEED_FAST_MAX = 0.88     # very fast speech -> largest slow-down

_DEFAULT_RESULT = {
    "onsets_per_sec": 0.0,
    "rate_ratio": 1.0,
    "category": "normal",
    "recommended_speed": SPEED_NORMAL,
}


# --------------------------------------------------------------------------- #
# Audio loading (soundfile only -- no librosa/audioread/soxr involved)
# --------------------------------------------------------------------------- #

def _load_mono(path: str) -> tuple[np.ndarray, int]:
    """Load an audio file as mono float32 using soundfile. soundfile reads
    WAV/FLAC/OGG natively; for MP3/M4A/AAC that soundfile's libsndfile build
    can't decode, audio_processor.py pre-converts via ffmpeg to a temp WAV
    before this is ever called (see analyze_speech_speed in audio_processor.py)."""
    data, sr = sf.read(path, always_2d=False, dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1).astype(np.float32)
    return data, int(sr)


# --------------------------------------------------------------------------- #
# Framing / RMS helpers (vectorized replacements for librosa.feature.rms /
# librosa.effects.trim)
# --------------------------------------------------------------------------- #

def _frame_rms(y: np.ndarray, frame_length: int, hop_length: int) -> np.ndarray:
    if y.size < frame_length:
        if y.size == 0:
            return np.array([], dtype=np.float32)
        return np.array([np.sqrt(np.mean(y.astype(np.float64) ** 2) + 1e-12)],
                         dtype=np.float32)
    windows = sliding_window_view(y, frame_length)[::hop_length]
    rms = np.sqrt(np.mean(windows.astype(np.float64) ** 2, axis=1) + 1e-12)
    return rms.astype(np.float32)


def _trim_silence(y: np.ndarray, sr: int, top_db: float = 30.0,
                   frame_length: int = 2048, hop_length: int = 512) -> np.ndarray:
    """Trim leading/trailing near-silence, mirroring librosa.effects.trim's
    behaviour: frames more than top_db below the loudest frame are cut."""
    if y.size == 0:
        return y

    rms = _frame_rms(y, frame_length, hop_length)
    if rms.size == 0:
        return y

    rms_db = 20 * np.log10(rms + 1e-9)
    threshold = rms_db.max() - top_db
    active = np.where(rms_db > threshold)[0]
    if active.size == 0:
        return y

    start = active[0] * hop_length
    end = min(len(y), active[-1] * hop_length + frame_length)
    return y[start:end]


def _active_speech_duration(y: np.ndarray, sr: int) -> float:
    """Estimate total 'active speech' time by summing the duration of
    non-silent frames (RMS-based), excluding internal pauses too."""
    frame_length = 2048
    hop_length = 512
    rms = _frame_rms(y, frame_length, hop_length)

    if rms.size == 0:
        return 0.0

    ref_level = np.percentile(rms, 95)
    threshold = ref_level * 0.15
    active_frames = np.sum(rms > threshold)
    active_seconds = active_frames * hop_length / sr
    return float(active_seconds)


# --------------------------------------------------------------------------- #
# Onset detection (spectral-flux peak-picking -- replacement for
# librosa.onset.onset_detect)
# --------------------------------------------------------------------------- #

def _onset_count(y: np.ndarray, sr: int) -> int:
    """Count onset events using spectral flux + adaptive peak-picking.
    This is a standard, simple MIR technique: sum the frame-to-frame
    increase in magnitude spectrum energy, then pick local peaks above an
    adaptive threshold with a minimum spacing so rapid noise doesn't get
    counted as many onsets."""
    if y.size < 1024:
        return 0

    nperseg = 1024
    hop = 256
    noverlap = nperseg - hop

    try:
        _, _, Zxx = stft(y, fs=sr, nperseg=nperseg, noverlap=noverlap, window="hann")
    except ValueError:
        return 0

    mag = np.abs(Zxx)
    if mag.shape[1] < 2:
        return 0

    flux = np.sum(np.maximum(0.0, np.diff(mag, axis=1)), axis=0)

    if flux.size >= 3:
        kernel = np.ones(3) / 3.0
        flux = np.convolve(flux, kernel, mode="same")

    if flux.size == 0 or flux.std() == 0:
        return 0

    threshold = flux.mean() + 0.5 * flux.std()
    min_distance_frames = max(1, int(round(0.06 * sr / hop)))  # ~60ms min spacing

    peaks, _ = find_peaks(flux, height=threshold, distance=min_distance_frames)
    return int(len(peaks))


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def analyze_speech_speed(audio_path: str) -> dict:
    """
    Analyze an audio file and estimate a natural-sounding speed correction.

    Returns a dict:
        {
            "onsets_per_sec": float,
            "rate_ratio": float,       # relative to REFERENCE_RATE
            "category": str,           # "very_slow" | "slow" | "normal" | "fast" | "very_fast"
            "recommended_speed": float # e.g. 1.08 means play back 8% faster
        }
    """
    try:
        y, sr = _load_mono(audio_path)
    except Exception:
        # soundfile couldn't decode this container directly (e.g. MP3 on a
        # libsndfile build without MP3 support). audio_processor.py is
        # responsible for handing this function a WAV/FLAC path when that
        # happens; if we still land here, fail safe with no correction.
        return dict(_DEFAULT_RESULT)

    if y.size == 0:
        return dict(_DEFAULT_RESULT)

    y_trimmed = _trim_silence(y, sr)
    active_seconds = _active_speech_duration(y_trimmed, sr)

    if active_seconds <= 0.3:
        return dict(_DEFAULT_RESULT)

    onset_count = _onset_count(y_trimmed, sr)
    onsets_per_sec = onset_count / active_seconds
    rate_ratio = onsets_per_sec / REFERENCE_RATE

    recommended_speed = _ratio_to_speed(rate_ratio)
    category = _categorize(rate_ratio)

    return {
        "onsets_per_sec": round(onsets_per_sec, 3),
        "rate_ratio": round(rate_ratio, 3),
        "category": category,
        "recommended_speed": round(recommended_speed, 4),
    }


def _categorize(rate_ratio: float) -> str:
    if rate_ratio <= RATIO_SLOW_FLOOR:
        return "very_slow"
    if rate_ratio < RATIO_SLOW_CEIL:
        return "slow"
    if rate_ratio <= RATIO_FAST_FLOOR:
        return "normal"
    if rate_ratio < RATIO_FAST_CEIL:
        return "fast"
    return "very_fast"


def _ratio_to_speed(rate_ratio: float) -> float:
    """Map a rate ratio to a gentle, bounded playback-speed multiplier."""
    if RATIO_SLOW_CEIL <= rate_ratio <= RATIO_FAST_FLOOR:
        return SPEED_NORMAL

    if rate_ratio < RATIO_SLOW_CEIL:
        clamped = max(rate_ratio, RATIO_SLOW_FLOOR)
        t = (RATIO_SLOW_CEIL - clamped) / (RATIO_SLOW_CEIL - RATIO_SLOW_FLOOR)
        t = float(np.clip(t, 0.0, 1.0))
        return SPEED_SLOW_MIN + t * (SPEED_SLOW_MAX - SPEED_SLOW_MIN)

    clamped = min(rate_ratio, RATIO_FAST_CEIL)
    t = (clamped - RATIO_FAST_FLOOR) / (RATIO_FAST_CEIL - RATIO_FAST_FLOOR)
    t = float(np.clip(t, 0.0, 1.0))
    return SPEED_FAST_MIN + t * (SPEED_FAST_MAX - SPEED_FAST_MIN)
