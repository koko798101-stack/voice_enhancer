"""
test_pipeline.py
-----------------
A simple, dependency-light test procedure for the audio engine that does NOT
require the GUI. It generates synthetic test recordings (since we can't ship
real voice samples), then runs each one through the pipeline and reports
pass/fail plus basic sanity checks.

Run with:
    python test_pipeline.py

For a real check of speed-detection quality, replace `make_synthetic_voice()`
calls with paths to your own recordings, e.g.:

    test_full_pipeline("input/my_slow_recording.wav")
"""

from __future__ import annotations

import os
import numpy as np
import soundfile as sf

import audio_processor as ap
import speed_detector

SR = 22050
TEST_DIR = "input"
OUT_DIR = "output"


def make_synthetic_voice(path: str, duration_s: float = 4.0, syllable_rate: float = 4.3,
                          noisy: bool = False) -> str:
    """Builds a crude synthetic 'speech-like' signal: bursts of modulated
    noise/tone at a controllable syllable rate, so the pipeline has
    something non-trivial to process without needing a real voice file."""
    t = np.linspace(0, duration_s, int(SR * duration_s), endpoint=False)

    # Carrier around typical voiced-speech pitch range.
    carrier = np.sin(2 * np.pi * 140 * t)

    # Amplitude envelope with periodic bursts to emulate syllables.
    burst_env = 0.5 * (1 + np.sign(np.sin(2 * np.pi * syllable_rate * t)))
    # Smooth the on/off transitions a bit.
    kernel = np.ones(200) / 200
    burst_env = np.convolve(burst_env, kernel, mode="same")

    signal = carrier * burst_env * 0.6

    if noisy:
        signal = signal + np.random.default_rng(0).normal(0, 0.05, size=signal.shape)

    signal = signal / (np.max(np.abs(signal)) + 1e-9) * 0.8

    os.makedirs(os.path.dirname(path), exist_ok=True)
    sf.write(path, signal.astype(np.float32), SR)
    return path


def test_speed_detection():
    print("\n--- Test: speed detection ---")
    slow_path = make_synthetic_voice(f"{TEST_DIR}/synthetic_slow.wav", syllable_rate=2.2)
    fast_path = make_synthetic_voice(f"{TEST_DIR}/synthetic_fast.wav", syllable_rate=7.0)
    normal_path = make_synthetic_voice(f"{TEST_DIR}/synthetic_normal.wav", syllable_rate=4.3)

    for label, path in [("slow", slow_path), ("fast", fast_path), ("normal", normal_path)]:
        result = speed_detector.analyze_speech_speed(path)
        print(f"  {label:8s} -> category={result['category']:10s} "
              f"recommended_speed={result['recommended_speed']}")
        assert 0.85 <= result["recommended_speed"] <= 1.20, "Speed correction out of safe bounds!"

    print("  PASS")


def test_full_pipeline(path: str | None = None, label: str = "normal", noisy: bool = False):
    print(f"\n--- Test: full pipeline ({label}) ---")
    if path is None:
        path = make_synthetic_voice(f"{TEST_DIR}/synthetic_{label}.wav",
                                     syllable_rate=4.3, noisy=noisy)

    settings = ap.ProcessingSettings(
        auto_speed_correction=True,
        speed_mode="Auto",
        clean_voice=True,
        voice_enhancement=True,
        effect_name="Studio Voice",
        background_music=False,
        output_format="wav",
        output_folder=OUT_DIR,
    )

    out_path = ap.process_audio(path, settings)
    assert os.path.isfile(out_path), "Output file was not created!"
    assert os.path.getsize(out_path) > 0, "Output file is empty!"
    print(f"  Output: {out_path}  ({os.path.getsize(out_path)} bytes)")
    print("  PASS")
    return out_path


def test_formats():
    print("\n--- Test: output formats (wav/mp3) ---")
    path = make_synthetic_voice(f"{TEST_DIR}/synthetic_formats.wav")
    for fmt in ["wav", "mp3"]:
        settings = ap.ProcessingSettings(output_format=fmt, output_folder=OUT_DIR,
                                          background_music=False)
        out_path = ap.process_audio(path, settings)
        assert out_path.lower().endswith(fmt), f"Expected .{fmt} output"
        print(f"  {fmt.upper()} export OK -> {out_path}")
    print("  PASS")


def test_background_music():
    print("\n--- Test: background music + ducking ---")
    voice_path = make_synthetic_voice(f"{TEST_DIR}/synthetic_music_voice.wav")
    music_path = make_synthetic_voice(f"{TEST_DIR}/synthetic_music_bed.wav",
                                       duration_s=2.0, syllable_rate=1.0)

    settings = ap.ProcessingSettings(
        background_music=True,
        music_path=music_path,
        music_volume_percent=18.0,
        music_ducking=True,
        output_format="wav",
        output_folder=OUT_DIR,
    )
    out_path = ap.process_audio(voice_path, settings)
    assert os.path.isfile(out_path)
    print(f"  Output with music: {out_path}")
    print("  PASS")


def test_error_handling():
    print("\n--- Test: error handling ---")

    # Missing file
    try:
        ap.process_audio("input/does_not_exist.wav", ap.ProcessingSettings())
        print("  FAIL: should have raised on missing file")
    except ap.AudioProcessingError:
        print("  Missing file -> raised AudioProcessingError as expected. PASS")

    # Unsupported format
    bad_path = f"{TEST_DIR}/not_audio.txt"
    os.makedirs(TEST_DIR, exist_ok=True)
    with open(bad_path, "w") as f:
        f.write("this is not audio")
    try:
        ap.process_audio(bad_path, ap.ProcessingSettings())
        print("  FAIL: should have raised on unsupported format")
    except ap.AudioProcessingError:
        print("  Unsupported format -> raised AudioProcessingError as expected. PASS")


def main():
    os.makedirs(TEST_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)

    if not ap.check_ffmpeg_available():
        print("FFmpeg not found on PATH - please install it before running tests.")
        return

    test_speed_detection()
    test_full_pipeline(label="normal")
    test_full_pipeline(label="slow_pitch_test", noisy=True)
    test_formats()
    test_background_music()
    test_error_handling()

    print("\nAll tests completed.")


if __name__ == "__main__":
    main()
