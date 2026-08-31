"""
effects.py
----------
Optional "flavor" effects applied after the core cleanup/enhancement chain.
Implemented with plain NumPy/SciPy DSP so no extra binary assets are needed.

Public function:
    apply_effect(samples, sr, effect_name) -> samples
"""

from __future__ import annotations

import numpy as np
from scipy import signal

EFFECT_NAMES = [
    "None",
    "Studio Voice",
    "Warm Voice",
    "Radio/Podcast",
    "Light Reverb",
    "Bass Boost",
]


def _peaking_eq(samples: np.ndarray, sr: int, freq: float, gain_db: float, q: float = 1.0) -> np.ndarray:
    """Apply a single peaking (bell) EQ band."""
    if gain_db == 0:
        return samples
    b, a = _peaking_coeffs(sr, freq, gain_db, q)
    return signal.lfilter(b, a, samples).astype(np.float32)


def _peaking_coeffs(sr, freq, gain_db, q):
    A = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * freq / sr
    alpha = np.sin(w0) / (2 * q)
    cos_w0 = np.cos(w0)

    b0 = 1 + alpha * A
    b1 = -2 * cos_w0
    b2 = 1 - alpha * A
    a0 = 1 + alpha / A
    a1 = -2 * cos_w0
    a2 = 1 - alpha / A

    b = np.array([b0, b1, b2]) / a0
    a = np.array([1.0, a1 / a0, a2 / a0])
    return b, a


def _shelf(samples: np.ndarray, sr: int, freq: float, gain_db: float, kind: str = "low") -> np.ndarray:
    """Low-shelf or high-shelf filter."""
    if gain_db == 0:
        return samples
    A = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * freq / sr
    alpha = np.sin(w0) / 2 * np.sqrt((A + 1 / A) * (1 / 0.9 - 1) + 2)
    cos_w0 = np.cos(w0)
    sqrt_A = np.sqrt(A)

    if kind == "low":
        b0 = A * ((A + 1) - (A - 1) * cos_w0 + 2 * sqrt_A * alpha)
        b1 = 2 * A * ((A - 1) - (A + 1) * cos_w0)
        b2 = A * ((A + 1) - (A - 1) * cos_w0 - 2 * sqrt_A * alpha)
        a0 = (A + 1) + (A - 1) * cos_w0 + 2 * sqrt_A * alpha
        a1 = -2 * ((A - 1) + (A + 1) * cos_w0)
        a2 = (A + 1) + (A - 1) * cos_w0 - 2 * sqrt_A * alpha
    else:  # high shelf
        b0 = A * ((A + 1) + (A - 1) * cos_w0 + 2 * sqrt_A * alpha)
        b1 = -2 * A * ((A - 1) + (A + 1) * cos_w0)
        b2 = A * ((A + 1) + (A - 1) * cos_w0 - 2 * sqrt_A * alpha)
        a0 = (A + 1) - (A - 1) * cos_w0 + 2 * sqrt_A * alpha
        a1 = 2 * ((A - 1) - (A + 1) * cos_w0)
        a2 = (A + 1) - (A - 1) * cos_w0 - 2 * sqrt_A * alpha

    b = np.array([b0, b1, b2]) / a0
    a = np.array([1.0, a1 / a0, a2 / a0])
    return signal.lfilter(b, a, samples).astype(np.float32)


def _bandlimit(samples: np.ndarray, sr: int, low_hz: float, high_hz: float) -> np.ndarray:
    nyq = sr / 2
    low = max(low_hz / nyq, 0.001)
    high = min(high_hz / nyq, 0.999)
    sos = signal.butter(4, [low, high], btype="band", output="sos")
    return signal.sosfilt(sos, samples).astype(np.float32)


def _soft_saturate(samples: np.ndarray, amount: float = 0.15) -> np.ndarray:
    """Very mild tanh-based saturation for warmth/character."""
    return np.tanh(samples * (1 + amount)) / (1 + amount * 0.6)


def _synth_impulse_response(sr: int, decay_seconds: float = 0.35) -> np.ndarray:
    """Synthesize a simple exponentially-decaying noise impulse response
    to emulate a small, natural-sounding room reverb (no external assets)."""
    length = int(sr * decay_seconds)
    t = np.linspace(0, decay_seconds, length)
    noise = np.random.default_rng(42).standard_normal(length)
    envelope = np.exp(-t / (decay_seconds / 4))
    ir = noise * envelope
    ir = ir / (np.max(np.abs(ir)) + 1e-9)
    return ir.astype(np.float32)


def _light_reverb(samples: np.ndarray, sr: int, wet: float = 0.12) -> np.ndarray:
    ir = _synth_impulse_response(sr)
    wet_signal = signal.fftconvolve(samples, ir)[: len(samples)]
    peak = np.max(np.abs(wet_signal)) + 1e-9
    wet_signal = wet_signal / peak * (np.max(np.abs(samples)) + 1e-9)
    mixed = samples * (1 - wet) + wet_signal * wet
    return mixed.astype(np.float32)


def apply_effect(samples: np.ndarray, sr: int, effect_name: str) -> np.ndarray:
    """Apply a named effect preset to a mono float32 numpy array in [-1, 1]."""
    samples = samples.astype(np.float32)

    if effect_name in (None, "None"):
        return samples

    if effect_name == "Studio Voice":
        out = _peaking_eq(samples, sr, freq=3200, gain_db=3.0, q=1.1)
        out = _peaking_eq(out, sr, freq=150, gain_db=-2.0, q=0.9)
        out = _shelf(out, sr, freq=9000, gain_db=1.5, kind="high")
        return np.clip(out, -1.0, 1.0)

    if effect_name == "Warm Voice":
        out = _shelf(samples, sr, freq=250, gain_db=3.0, kind="low")
        out = _peaking_eq(out, sr, freq=500, gain_db=1.5, q=1.0)
        out = _shelf(out, sr, freq=7000, gain_db=-2.5, kind="high")
        out = _soft_saturate(out, amount=0.08)
        return np.clip(out, -1.0, 1.0)

    if effect_name == "Radio/Podcast":
        out = _bandlimit(samples, sr, low_hz=180, high_hz=7500)
        out = _peaking_eq(out, sr, freq=2500, gain_db=2.5, q=1.2)
        out = _soft_saturate(out, amount=0.12)
        return np.clip(out, -1.0, 1.0)

    if effect_name == "Light Reverb":
        return np.clip(_light_reverb(samples, sr, wet=0.12), -1.0, 1.0)

    if effect_name == "Bass Boost":
        out = _shelf(samples, sr, freq=180, gain_db=5.0, kind="low")
        return np.clip(out, -1.0, 1.0)

    # Unknown effect name -> no-op, do not crash the app.
    return samples
