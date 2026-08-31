# Voice Enhancer

A simple, local, offline Windows desktop app for cleaning up and lightly
enhancing recorded voice audio: automatic natural speed correction, noise
reduction, clarity EQ, compression, loudness normalization, optional
effects, and optional background music with ducking.

**Select Audio → Process Audio → Get Improved Audio.**

No cloud APIs, no accounts, no database, no web server. Everything runs
locally on CPU.

---

## 1. What it does

1. Detects whether you're speaking too slowly or too quickly (heuristic,
   based on onset/syllable density — see "How speed detection works" below).
2. Gently nudges the speed toward natural, within safe limits:
   - Normal → 1.00x
   - Slightly slow → ~1.05–1.12x
   - Very slow → up to ~1.20x
   - Slightly fast → ~0.95–0.98x
   - Very fast → down to ~0.88x
3. Cleans the voice: high-pass filter, noise reduction, clarity EQ, mild
   compression, loudness normalization, peak limiting.
4. Optional style effect: Studio Voice, Warm Voice, Radio/Podcast, Light
   Reverb, or Bass Boost.
5. Optional background music: loops/trims to match voice length, fades
   in/out, kept quiet (default ~18%), with optional automatic ducking so it
   dips slightly under your speech.
6. Exports to WAV or MP3 in an `output/` folder — it never overwrites your
   original file.

---

## 2. Project structure

```
voice_enhancer/
│
├── app.py               # Tkinter GUI
├── audio_processor.py    # Core processing engine (GUI-independent)
├── speed_detector.py     # Speaking-speed analysis
├── effects.py            # Style effect presets (DSP)
├── music_mixer.py        # Background music looping/mixing/ducking
├── test_pipeline.py      # Simple test procedure (no GUI needed)
├── requirements.txt
├── README.md
├── input/                 # Put source recordings here (optional)
├── output/                # Processed files land here
└── assets/effects/        # Reserved for future bundled assets
```

The audio engine (`audio_processor.py`, `speed_detector.py`, `effects.py`,
`music_mixer.py`) works completely standalone — you can call it from a
plain Python script with no GUI, which is exactly what `test_pipeline.py`
does.

---

## 3. Windows quick start (exact commands)

If you already have Python 3.9+ and FFmpeg installed and just want the
commands to get the app running from a fresh terminal:

```cmd
cd path\to\voice_enhancer
.venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

If `.venv` doesn't exist yet, create it first:

```cmd
cd path\to\voice_enhancer
python -m venv .venv
.venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
python app.py
```

To run the no-GUI test suite instead:

```cmd
.venv\Scripts\activate
python test_pipeline.py
```

### 3.0 Windows / Python 3.13+ compatibility notes (read this if you hit errors)

Two issues are common on newer Python versions on Windows, and both are
already fixed in this project's code + `requirements.txt` — this section
just explains what was done, in case you rebuild your environment later.

**"DLL load failed while importing soxr_ext"**
This came from `librosa`, which pulled in the compiled `soxr` and `numba`
packages for audio resampling/JIT. Those packages frequently lag behind
brand-new Python releases and ship broken or missing wheels, causing this
exact DLL error. **Fix applied:** `librosa` has been removed entirely.
`speed_detector.py` now does its own onset/RMS analysis using only
`numpy` + `scipy`, which have reliable prebuilt Windows wheels for current
Python versions. Functionality (speed detection, correction bounds) is
unchanged.

**pydub / `audioop` / `pyaudioop` import errors**
Python 3.13 removed the standard-library `audioop` module (PEP 594), but
`pydub` still imports it unconditionally. **Fix applied:**
`audioop-lts` is now in `requirements.txt` (a maintained backport that
reinstates the `audioop` module). `pip install -r requirements.txt` pulls
this in automatically on Python 3.13+; on older Python versions it's
skipped via the version marker. If you ever see this error after editing
dependencies yourself, the fix is:
```cmd
pip install audioop-lts
```

If FFmpeg/ffprobe aren't on your PATH, you can point the app at them
directly without touching PATH, by setting two environment variables
before launching (see section 3.2 for where to get ffmpeg.exe):
```cmd
set FFMPEG_BINARY=C:\ffmpeg\bin\ffmpeg.exe
set FFPROBE_BINARY=C:\ffmpeg\bin\ffprobe.exe
python app.py
```

---

## 4. Installation (detailed)

### 4.1 Install Python

Python 3.9–3.12 recommended. Get it from https://www.python.org/downloads/
and make sure "Add Python to PATH" is checked during setup on Windows.

### 4.2 Install FFmpeg (required)

The app uses FFmpeg for reading/writing audio formats and for
pitch-preserving speed changes.

**Windows:**
1. Download a build from https://www.gyan.dev/ffmpeg/builds/ (the
   "release essentials" zip is enough).
2. Extract it somewhere permanent, e.g. `C:\ffmpeg`.
3. Add `C:\ffmpeg\bin` to your Windows PATH:
   - Search "Edit the system environment variables" → Environment
     Variables → under "System variables" select `Path` → Edit → New →
     paste `C:\ffmpeg\bin` → OK on all dialogs.
4. Open a **new** terminal and confirm with:
   ```
   ffmpeg -version
   ```

**macOS:** `brew install ffmpeg`

**Linux:** `sudo apt install ffmpeg` (Debian/Ubuntu) or your distro's equivalent.

The app checks for FFmpeg on startup and shows a clear warning dialog if
it's missing, instead of crashing.

### 4.3 Install Python dependencies

From the `voice_enhancer/` folder:

```
pip install -r requirements.txt
```

This installs: `numpy`, `scipy`, `soundfile`, `pydub`, `audioop-lts`
(on Python 3.13+ only), and `noisereduce`. `tkinter` ships with standard
Python on Windows/macOS; on some Linux distros install it separately
(e.g. `sudo apt install python3-tk`).

---

## 5. Running the app

```
python app.py
```

This opens the GUI. Select an audio file, adjust the checkboxes/effect/
music options as desired, choose an output format and folder, and click
**PROCESS AUDIO**. Processing runs in a background thread so the window
stays responsive, with a progress bar and status text.

---

## 6. Testing

Run the built-in, GUI-free test procedure:

```
python test_pipeline.py
```

This generates synthetic speech-like test signals (slow / fast / normal /
noisy) since we can't ship real voice recordings, and runs them through:

1. Slow speech → speed detection + correction
2. Fast speech → speed detection + correction
3. Normal speech → speed detection (should stay near 1.0x)
4. Noisy recording → noise reduction
5. Background music mixing + ducking
6. Multiple input handling
7. WAV and MP3 export
8. Error handling (missing file, unsupported format)

For a real-world check, drop your own recordings into `input/` and call
`test_full_pipeline("input/your_file.wav")` from a Python shell, or just
use the GUI directly.

---

## 7. How the automatic speed-detection algorithm works

There's no reliable way to measure "words per minute" without a full
speech-to-text engine, so this app uses a lighter, offline-friendly proxy
that works well in practice:

1. **Trim silence** from the start/end of the recording (RMS-based, done
   with numpy/scipy).
2. **Estimate "active speech" time** — the total duration where the
   short-time RMS energy is above an adaptive threshold (i.e. excluding
   pauses/silence within the recording, not just the edges).
3. **Detect onset events** — spectral-flux based onset detection
   (short-time Fourier transform + adaptive peak-picking, implemented with
   `scipy.signal`), which fires roughly once per syllable attack/consonant
   transient. This is a standard, well-tested MIR technique, not something
   invented for this app.
4. **Compute a rate**: `onsets_per_second = onset_count / active_speech_seconds`.
5. **Compare to a reference rate** (~4.3 onsets/sec, typical of natural
   conversational pacing) to get a ratio.
6. **Map the ratio to a bounded, gentle speed multiplier** using linear
   interpolation within a "dead zone" (ratio 0.95–1.05 → no change at all)
   and clamped curves outside it, so the correction never exceeds the
   safe limits from the spec (1.20x fastest speed-up, 0.88x most
   slow-down).
7. **Apply the correction with FFmpeg's `atempo` filter**, which changes
   tempo while preserving pitch — this is what keeps the result sounding
   like a real voice instead of a chipmunk or a slow-motion recording.

Because this is a heuristic (not a transcription-based measurement), it's
intentionally conservative: the dead zone and capped correction range mean
it will never noticeably distort a recording that's already close to
natural pace, and even "very slow"/"very fast" recordings only get a
moderate nudge, not aggressive correction.

You can bypass this entirely by unchecking "Auto Speed Correction," or by
switching to "Manual" mode and picking your own multiplier with the slider.

---

## 8. Building a standalone Windows .exe

Once everything runs correctly with `python app.py`, you can package it
with PyInstaller:

```
pip install pyinstaller
pyinstaller --noconfirm --onefile --windowed ^
    --name VoiceEnhancer ^
    --add-data "assets;assets" ^
    app.py
```

(The `^` line continuations are for Windows `cmd`; use `` ` `` for
PowerShell or `\` for a Unix-style shell.)

Notes:
- `--windowed` suppresses the console window (GUI-only app).
- `--onefile` produces a single `VoiceEnhancer.exe` in `dist/`.
- **FFmpeg is not bundled** by this command — end users still need FFmpeg
  installed and on PATH (see section 4.2), or set `FFMPEG_BINARY` /
  `FFPROBE_BINARY` (see section 3.0), or extend the spec file to bundle a
  static `ffmpeg.exe`/`ffprobe.exe` next to the executable.
- If PyInstaller misses a module at runtime (rare with this trimmed
  dependency set, but `scipy`/`soundfile` occasionally need it), add
  `--collect-all <package>` for the offending package and rebuild.
- Test the built `.exe` on a clean machine (or a VM) before distributing,
  since PyInstaller sometimes misses platform-specific binary deps.

---

## 9. Error handling

The app is designed to never crash on bad input. It shows a clear message
box (instead of a traceback) for:

- Missing FFmpeg
- Unsupported audio format
- Invalid/corrupt audio file
- Missing/empty input selection
- Missing background music file
- Processing failures (noise reduction, speed change, mixing, etc.)
- Export/output failures

All of these are raised internally as `AudioProcessingError` (or a
subclass) with a human-readable message, caught by the GUI, and shown via
a message box while the app keeps running.

---

## 10. Notes & limitations

- Noise reduction (`noisereduce`) works well for steady hiss/hum/fan noise;
  it is not a substitute for a good microphone or a quiet room. If the
  `noisereduce` package is ever unavailable or fails on your system, the
  app automatically falls back to a built-in numpy/scipy spectral-gating
  denoiser (weaker, but keeps the app fully functional rather than
  crashing).
- Speed detection is a heuristic proxy, not a transcription-based WPM
  counter — for unusual voices or heavily accented/whispered speech it may
  be less accurate. Manual mode is always available as a fallback.
- "Light Reverb" is a synthesized impulse response (no external audio
  assets required) — subtle by design, not a full convolution reverb
  engine.
- The app processes one file at a time by design, per the "simple, not
  overloaded" spec.
- On very new Python releases (e.g. 3.14), some third-party packages may
  not have prebuilt Windows wheels yet, which can force `pip` to attempt a
  from-source build (requiring a C compiler) or fail outright. If
  `pip install -r requirements.txt` fails on `numpy`, `scipy`, or
  `soundfile` specifically, the most reliable fix is switching the virtual
  environment to a slightly older, still-supported Python (3.11 or 3.12)
  until those projects catch up — the app's own code has no dependency on
  any particular Python version.
