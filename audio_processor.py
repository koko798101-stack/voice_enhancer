"""
audio_processor.py
-------------------
The core, GUI-independent audio processing engine.

Pipeline:
    load -> speed correction (ffmpeg atempo) -> noise reduction ->
    voice enhancement (EQ) -> compression -> optional effect ->
    optional background music -> loudness normalization -> limiting -> export

Every function here can be called and tested directly from a plain Python
script or the command line, with no GUI involved.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

# --------------------------------------------------------------------------- #
# pydub / audioop compatibility (Python 3.13+)
# --------------------------------------------------------------------------- #
# The stdlib `audioop` module was removed in Python 3.13 (PEP 594), but
# pydub imports it unconditionally at module load time. The fix is the
# `audioop-lts` backport package (see requirements.txt), which installs a
# drop-in `audioop` module. If it's missing, fail with a clear, actionable
# message instead of a confusing traceback.
try:
    from pydub import AudioSegment
except ModuleNotFoundError as exc:
    if "audioop" in str(exc):
        raise ModuleNotFoundError(
            "pydub requires the 'audioop' module, which was removed from the "
            "Python standard library in Python 3.13+.\n\n"
            "Fix: install the backport package, then re-run the app:\n"
            "    pip install audioop-lts\n"
        ) from exc
    raise

import effects as effects_module
import speed_detector
import music_mixer

SUPPORTED_INPUT_FORMATS = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg"}

# --------------------------------------------------------------------------- #
# FFmpeg / FFprobe location
# --------------------------------------------------------------------------- #
# If ffmpeg/ffprobe aren't on PATH, the user can point to them explicitly via
# environment variables (handy on Windows if they don't want to touch PATH).
_ffmpeg_env = os.environ.get("FFMPEG_BINARY")
_ffprobe_env = os.environ.get("FFPROBE_BINARY")
if _ffmpeg_env:
    AudioSegment.converter = _ffmpeg_env
if _ffprobe_env:
    AudioSegment.ffprobe = _ffprobe_env


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #

class AudioProcessingError(Exception):
    """Raised for any user-facing processing failure with a clear message."""


class FFmpegNotFoundError(AudioProcessingError):
    pass


class UnsupportedFormatError(AudioProcessingError):
    pass


class InvalidAudioError(AudioProcessingError):
    pass


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #

@dataclass
class ProcessingSettings:
    auto_speed_correction: bool = True
    speed_mode: str = "Auto"          # "Auto" | "Manual"
    manual_speed: float = 1.0
    clean_voice: bool = True
    voice_enhancement: bool = True
    effect_name: str = "None"
    background_music: bool = False
    music_path: Optional[str] = None
    music_volume_percent: float = 18.0
    music_ducking: bool = True
    output_format: str = "wav"        # "wav" | "mp3"
    output_folder: str = "output"


ProgressCallback = Callable[[int, str], None]  # (percent 0-100, status text)


def _noop_progress(percent: int, status: str) -> None:
    pass


# --------------------------------------------------------------------------- #
# Environment checks
# --------------------------------------------------------------------------- #

def _resolve_binary(name: str, env_value: Optional[str]) -> Optional[str]:
    if env_value and (os.path.isfile(env_value) or shutil.which(env_value)):
        return env_value
    return shutil.which(name)


def _ffmpeg_path() -> str:
    """Resolved ffmpeg executable path/name for direct subprocess calls,
    honoring FFMPEG_BINARY if it was set."""
    return _resolve_binary("ffmpeg", _ffmpeg_env) or "ffmpeg"


def check_ffmpeg_available() -> bool:
    """True only if both ffmpeg and ffprobe can be located (pydub needs
    both -- ffprobe is used to read duration/metadata)."""
    ffmpeg_ok = _resolve_binary("ffmpeg", _ffmpeg_env) is not None
    ffprobe_ok = _resolve_binary("ffprobe", _ffprobe_env) is not None
    return ffmpeg_ok and ffprobe_ok


def _require_ffmpeg() -> None:
    if not check_ffmpeg_available():
        raise FFmpegNotFoundError(
            "FFmpeg (and/or ffprobe) was not found on this system's PATH.\n\n"
            "Please install FFmpeg and make sure both 'ffmpeg' and 'ffprobe' "
            "are available from the command line, then restart the "
            "application. Alternatively, set the FFMPEG_BINARY and "
            "FFPROBE_BINARY environment variables to the full paths of "
            "ffmpeg.exe / ffprobe.exe.\n"
            "See README.md for step-by-step Windows instructions."
        )


def _validate_input_path(path: str) -> None:
    if not path:
        raise InvalidAudioError("No input audio file was selected.")
    if not os.path.isfile(path):
        raise InvalidAudioError(f"The selected file does not exist:\n{path}")
    ext = os.path.splitext(path)[1].lower()
    if ext not in SUPPORTED_INPUT_FORMATS:
        raise UnsupportedFormatError(
            f"Unsupported audio format '{ext}'.\n"
            f"Supported formats: {', '.join(sorted(SUPPORTED_INPUT_FORMATS))}"
        )


# --------------------------------------------------------------------------- #
# Loading / basic info
# --------------------------------------------------------------------------- #

def load_audio(path: str) -> AudioSegment:
    """Load any supported audio file into a pydub AudioSegment (mono, via
    ffmpeg under the hood). Raises InvalidAudioError on corrupt files."""
    _validate_input_path(path)
    _require_ffmpeg()
    try:
        seg = AudioSegment.from_file(path)
    except Exception as exc:  # pydub/ffmpeg raise generic errors
        raise InvalidAudioError(
            f"Could not read this audio file. It may be corrupt or invalid.\n"
            f"Details: {exc}"
        ) from exc

    if len(seg) == 0:
        raise InvalidAudioError("The selected audio file is empty.")

    return seg.set_channels(1)


def get_audio_duration_seconds(path: str) -> float:
    seg = load_audio(path)
    return len(seg) / 1000.0


# --------------------------------------------------------------------------- #
# Conversion helpers: pydub <-> numpy float32
# --------------------------------------------------------------------------- #

def segment_to_float_array(seg: AudioSegment) -> tuple[np.ndarray, int]:
    sr = seg.frame_rate
    samples = np.array(seg.get_array_of_samples()).astype(np.float32)
    max_val = float(1 << (8 * seg.sample_width - 1))
    samples = samples / max_val
    return samples, sr


def float_array_to_segment(samples: np.ndarray, sr: int, sample_width: int = 2) -> AudioSegment:
    samples = np.clip(samples, -1.0, 1.0)
    max_val = float((1 << (8 * sample_width - 1)) - 1)
    int_samples = (samples * max_val).astype(
        {1: np.int8, 2: np.int16, 4: np.int32}[sample_width]
    )
    return AudioSegment(
        int_samples.tobytes(),
        frame_rate=sr,
        sample_width=sample_width,
        channels=1,
    )


# --------------------------------------------------------------------------- #
# Pipeline steps
# --------------------------------------------------------------------------- #

def analyze_speech_speed(path: str) -> dict:
    """Wraps speed_detector.analyze_speech_speed for convenience/testing.

    speed_detector reads audio with `soundfile`, which reliably decodes WAV
    and FLAC but may not have MP3/AAC/M4A support depending on the local
    libsndfile build. To keep this robust across formats, we always hand it
    a freshly ffmpeg-transcoded WAV instead of the original file."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".wav":
        return speed_detector.analyze_speech_speed(path)

    _require_ffmpeg()
    with tempfile.TemporaryDirectory() as tmp:
        wav_path = os.path.join(tmp, "analysis.wav")
        cmd = [_ffmpeg_path(), "-y", "-i", path, "-ac", "1", "-vn", wav_path]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0 or not os.path.exists(wav_path):
            # Don't fail the whole pipeline over analysis -- just skip
            # correction (recommended_speed=1.0) and let the rest proceed.
            return dict(speed_detector._DEFAULT_RESULT)
        return speed_detector.analyze_speech_speed(wav_path)


def adjust_speed(seg: AudioSegment, speed: float) -> AudioSegment:
    """Change playback speed while preserving pitch, using ffmpeg's atempo
    filter (via a temp-file round trip). speed=1.0 is a no-op passthrough."""
    speed = float(np.clip(speed, 0.5, 2.0))
    if abs(speed - 1.0) < 1e-4:
        return seg

    _require_ffmpeg()

    with tempfile.TemporaryDirectory() as tmp:
        in_path = os.path.join(tmp, "in.wav")
        out_path = os.path.join(tmp, "out.wav")
        seg.export(in_path, format="wav")

        # atempo only accepts 0.5-2.0 per filter instance; our range fits.
        cmd = [
            _ffmpeg_path(), "-y", "-i", in_path,
            "-filter:a", f"atempo={speed:.5f}",
            "-vn", out_path,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0 or not os.path.exists(out_path):
            raise AudioProcessingError(
                f"Speed adjustment failed (ffmpeg atempo).\n{result.stderr[-800:]}"
            )
        return AudioSegment.from_file(out_path, format="wav")


def _fallback_denoise(samples: np.ndarray, sr: int) -> np.ndarray:
    """Simple spectral-gating noise reduction using only numpy/scipy.
    Used automatically if the 'noisereduce' package is unavailable or
    fails at runtime, so a single flaky dependency never breaks the app."""
    from scipy.signal import stft, istft

    if samples.size < 1024:
        return samples

    nperseg = 2048
    hop = nperseg // 4
    noverlap = nperseg - hop

    _, _, Zxx = stft(samples, fs=sr, nperseg=nperseg, noverlap=noverlap, window="hann")
    mag = np.abs(Zxx)
    phase = np.angle(Zxx)

    if mag.shape[1] < 4:
        return samples

    # Per-frequency-bin noise-floor estimate (minimum-statistics style):
    # the 10th percentile of each bin's magnitude across time is a robust
    # noise-floor proxy even for continuous speech, since most bins spend
    # most of their time near the noise floor except when that frequency
    # is actually part of the signal at that moment.
    noise_profile = np.percentile(mag, 10, axis=1, keepdims=True)

    gain = np.clip((mag - noise_profile * 1.5) / (mag + 1e-9), 0.1, 1.0)
    mag_clean = mag * gain
    Zxx_clean = mag_clean * np.exp(1j * phase)

    _, cleaned = istft(Zxx_clean, fs=sr, nperseg=nperseg, noverlap=noverlap, window="hann")
    cleaned = cleaned.astype(np.float32)

    if len(cleaned) > len(samples):
        cleaned = cleaned[: len(samples)]
    elif len(cleaned) < len(samples):
        cleaned = np.pad(cleaned, (0, len(samples) - len(cleaned)))

    return cleaned


def reduce_noise(samples: np.ndarray, sr: int) -> np.ndarray:
    """Reduce background noise/hiss using spectral-gating noise reduction.
    Prefers the 'noisereduce' package; falls back to a built-in
    numpy/scipy-only implementation if that package is missing or errors
    out (e.g. a broken dependency on an unusual platform)."""
    if samples.size == 0:
        return samples

    try:
        import noisereduce as nr
        reduced = nr.reduce_noise(y=samples, sr=sr, stationary=False, prop_decrease=0.75)
        return reduced.astype(np.float32)
    except ImportError:
        try:
            return _fallback_denoise(samples, sr)
        except Exception as exc:
            raise AudioProcessingError(
                f"Noise reduction failed (no working backend available): {exc}"
            ) from exc
    except Exception as exc:
        # noisereduce imported fine but failed at runtime -- fall back
        # rather than aborting the whole pipeline.
        try:
            return _fallback_denoise(samples, sr)
        except Exception as exc2:
            raise AudioProcessingError(
                f"Noise reduction failed: {exc}; fallback also failed: {exc2}"
            ) from exc2


def _highpass(samples: np.ndarray, sr: int, cutoff_hz: float = 80.0) -> np.ndarray:
    from scipy import signal
    sos = signal.butter(2, cutoff_hz / (sr / 2), btype="highpass", output="sos")
    return signal.sosfilt(sos, samples).astype(np.float32)


def enhance_voice(samples: np.ndarray, sr: int) -> np.ndarray:
    """Rumble removal + a gentle speech-clarity EQ curve. Conservative by
    design so the voice keeps sounding natural."""
    out = _highpass(samples, sr, cutoff_hz=80.0)
    # Slight presence boost for intelligibility, slight mud cut.
    out = effects_module._peaking_eq(out, sr, freq=3000, gain_db=2.0, q=1.0)
    out = effects_module._peaking_eq(out, sr, freq=250, gain_db=-1.5, q=1.0)
    return np.clip(out, -1.0, 1.0)


def compress_dynamic_range(seg: AudioSegment, threshold_db: float = -20.0,
                            ratio: float = 2.5) -> AudioSegment:
    """Mild compression using pydub's built-in compressor."""
    from pydub.effects import compress_dynamic_range as _pydub_compress
    try:
        return _pydub_compress(seg, threshold=threshold_db, ratio=ratio,
                                attack=5.0, release=50.0)
    except Exception as exc:
        raise AudioProcessingError(f"Compression failed: {exc}") from exc


def normalize_audio(seg: AudioSegment, target_dbfs: float = -16.0) -> AudioSegment:
    """Normalize loudness to a target dBFS, then peak-limit to avoid clipping."""
    change = target_dbfs - seg.dBFS if seg.dBFS != float("-inf") else 0.0
    normalized = seg.apply_gain(change)
    return _peak_limit(normalized, ceiling_db=-1.0)


def _peak_limit(seg: AudioSegment, ceiling_db: float = -1.0) -> AudioSegment:
    peak_dbfs = seg.max_dBFS
    if peak_dbfs == float("-inf"):
        return seg
    if peak_dbfs > ceiling_db:
        return seg.apply_gain(ceiling_db - peak_dbfs)
    return seg


def apply_effect(seg: AudioSegment, effect_name: str) -> AudioSegment:
    samples, sr = segment_to_float_array(seg)
    processed = effects_module.apply_effect(samples, sr, effect_name)
    return float_array_to_segment(processed, sr, sample_width=seg.sample_width)


def add_background_music(voice_seg: AudioSegment, music_path: str,
                          volume_percent: float = 18.0,
                          ducking: bool = True) -> AudioSegment:
    if not music_path or not os.path.isfile(music_path):
        raise AudioProcessingError(
            f"Background music file was not found:\n{music_path}"
        )
    try:
        return music_mixer.add_background_music(
            voice_seg, music_path, volume_percent=volume_percent, ducking=ducking
        )
    except AudioProcessingError:
        raise
    except Exception as exc:
        raise AudioProcessingError(f"Failed to mix background music: {exc}") from exc


# --------------------------------------------------------------------------- #
# Full pipeline
# --------------------------------------------------------------------------- #

def process_audio(input_path: str, settings: ProcessingSettings,
                   progress_cb: Optional[ProgressCallback] = None) -> str:
    """
    Runs the full processing pipeline and writes the result to
    <output_folder>/<originalname>_processed.<ext>

    Returns the output file path. Raises AudioProcessingError subclasses on
    any recoverable failure (never crashes the caller).
    """
    progress = progress_cb or _noop_progress

    progress(2, "Validating input...")
    _validate_input_path(input_path)
    _require_ffmpeg()

    progress(5, "Loading audio...")
    seg = load_audio(input_path)

    # --- Speed correction ----------------------------------------------- #
    if settings.auto_speed_correction:
        if settings.speed_mode == "Manual":
            speed = float(np.clip(settings.manual_speed, 0.5, 2.0))
            progress(15, f"Adjusting speed to {speed:.2f}x (manual)...")
        else:
            progress(10, "Analyzing speaking speed...")
            analysis = analyze_speech_speed(input_path)
            speed = analysis["recommended_speed"]
            progress(15, f"Adjusting speed to {speed:.2f}x "
                          f"({analysis['category'].replace('_', ' ')})...")
        seg = adjust_speed(seg, speed)
    else:
        progress(15, "Skipping speed correction...")

    # --- Clean voice (noise reduction) ----------------------------------- #
    if settings.clean_voice:
        progress(30, "Reducing background noise...")
        samples, sr = segment_to_float_array(seg)
        samples = reduce_noise(samples, sr)
        seg = float_array_to_segment(samples, sr, sample_width=seg.sample_width)

    # --- Voice enhancement (EQ) ------------------------------------------ #
    if settings.voice_enhancement:
        progress(45, "Enhancing voice clarity...")
        samples, sr = segment_to_float_array(seg)
        samples = enhance_voice(samples, sr)
        seg = float_array_to_segment(samples, sr, sample_width=seg.sample_width)

    # --- Compression ------------------------------------------------------ #
    progress(55, "Applying compression...")
    seg = compress_dynamic_range(seg)

    # --- Optional effect ---------------------------------------------------#
    if settings.effect_name and settings.effect_name != "None":
        progress(65, f"Applying effect: {settings.effect_name}...")
        seg = apply_effect(seg, settings.effect_name)

    # --- Loudness normalization + limiting -------------------------------- #
    progress(75, "Normalizing loudness...")
    seg = normalize_audio(seg)

    # --- Background music --------------------------------------------------#
    if settings.background_music:
        progress(85, "Mixing background music...")
        seg = add_background_music(
            seg, settings.music_path,
            volume_percent=settings.music_volume_percent,
            ducking=settings.music_ducking,
        )
        seg = _peak_limit(seg, ceiling_db=-1.0)

    # --- Export -------------------------------------------------------------#
    progress(95, "Exporting final audio...")
    out_path = _build_output_path(input_path, settings)
    _export(seg, out_path, settings.output_format)

    progress(100, "Done.")
    return out_path


def _build_output_path(input_path: str, settings: ProcessingSettings) -> str:
    os.makedirs(settings.output_folder, exist_ok=True)
    base = os.path.splitext(os.path.basename(input_path))[0]
    ext = "mp3" if settings.output_format.lower() == "mp3" else "wav"
    out_name = f"{base}_processed.{ext}"
    out_path = os.path.join(settings.output_folder, out_name)

    # Never overwrite an existing file (including the original).
    counter = 1
    final_path = out_path
    while os.path.exists(final_path):
        final_path = os.path.join(
            settings.output_folder, f"{base}_processed_{counter}.{ext}"
        )
        counter += 1
    return final_path


def _export(seg: AudioSegment, out_path: str, output_format: str) -> None:
    try:
        fmt = "mp3" if output_format.lower() == "mp3" else "wav"
        if fmt == "mp3":
            seg.export(out_path, format="mp3", bitrate="192k")
        else:
            seg.export(out_path, format="wav")
    except Exception as exc:
        raise AudioProcessingError(f"Failed to export output file: {exc}") from exc
