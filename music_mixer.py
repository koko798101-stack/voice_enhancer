"""
music_mixer.py
---------------
Loops/trims a background music track to match the voice duration, keeps it
quiet under the voice, adds fades, and (optionally) applies simple sidechain
-style ducking so the music dips slightly whenever speech is present.
"""

from __future__ import annotations

import os

from pydub import AudioSegment
from pydub.silence import detect_nonsilent


def _loop_or_trim(music: AudioSegment, target_ms: int) -> AudioSegment:
    if len(music) == 0:
        raise ValueError("Background music file appears to be empty.")

    if len(music) >= target_ms:
        return music[:target_ms]

    looped = music
    while len(looped) < target_ms:
        looped += music
    return looped[:target_ms]


def _percent_to_gain_db(volume_percent: float) -> float:
    """Convert a 0-100 'volume percent' into a dB gain applied to music that
    starts at its own native loudness. We treat 100% as roughly matching the
    voice bed level, so typical 10-25% settings end up well below it."""
    volume_percent = max(1.0, min(100.0, volume_percent))
    # Simple, perceptually reasonable mapping: 100% -> 0 dB change,
    # 25% -> ~-12 dB, 10% -> ~-20 dB.
    import math
    ratio = volume_percent / 100.0
    return 20 * math.log10(ratio)


def _apply_ducking(music: AudioSegment, voice: AudioSegment,
                    duck_db: float = -8.0) -> AudioSegment:
    """Lower the music underneath detected speech regions, and let it come
    back up during pauses, for a simple sidechain-compression effect."""
    nonsilent_ranges = detect_nonsilent(
        voice, min_silence_len=250, silence_thresh=voice.dBFS - 16
    )
    if not nonsilent_ranges:
        return music

    result = AudioSegment.silent(duration=len(music))
    cursor = 0

    for start_ms, end_ms in nonsilent_ranges:
        start_ms = max(0, min(start_ms, len(music)))
        end_ms = max(0, min(end_ms, len(music)))
        if start_ms > cursor:
            result = result.overlay(music[cursor:start_ms], position=cursor)
        if end_ms > start_ms:
            ducked_chunk = music[start_ms:end_ms].apply_gain(duck_db)
            # Short fades at the edges of the ducked region avoid clicks.
            fade_ms = min(60, max(0, (end_ms - start_ms) // 4))
            if fade_ms > 0:
                ducked_chunk = ducked_chunk.fade_in(fade_ms).fade_out(fade_ms)
            result = result.overlay(ducked_chunk, position=start_ms)
        cursor = end_ms

    if cursor < len(music):
        result = result.overlay(music[cursor:], position=cursor)

    return result


def add_background_music(voice: AudioSegment, music_path: str,
                          volume_percent: float = 18.0,
                          ducking: bool = True,
                          fade_ms: int = 800) -> AudioSegment:
    if not os.path.isfile(music_path):
        raise FileNotFoundError(f"Background music file not found: {music_path}")

    music = AudioSegment.from_file(music_path)
    music = music.set_channels(voice.channels).set_frame_rate(voice.frame_rate)

    target_ms = len(voice)
    music = _loop_or_trim(music, target_ms)

    gain_db = _percent_to_gain_db(volume_percent)
    music = music.apply_gain(gain_db)

    fade_ms = min(fade_ms, target_ms // 4) if target_ms > 0 else 0
    if fade_ms > 0:
        music = music.fade_in(fade_ms).fade_out(fade_ms)

    if ducking:
        music = _apply_ducking(music, voice, duck_db=-8.0)

    mixed = voice.overlay(music)
    return mixed
