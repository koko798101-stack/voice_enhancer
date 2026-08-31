"""
app.py
------
Simple Tkinter desktop GUI for the Voice Enhancer.

Run with:
    python app.py
"""

from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import audio_processor as ap
from effects import EFFECT_NAMES

APP_TITLE = "Voice Enhancer"
INPUT_FORMATS = [
    ("Audio files", "*.wav *.mp3 *.m4a *.aac *.flac *.ogg"),
    ("All files", "*.*"),
]


class VoiceEnhancerApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(APP_TITLE)
        self.geometry("560x760")
        self.resizable(False, False)

        self.input_path: str | None = None
        self.music_path: str | None = None
        self.output_folder = os.path.abspath("output")
        self._progress_queue: "queue.Queue[tuple]" = queue.Queue()
        self._worker_thread: threading.Thread | None = None

        self._build_vars()
        self._build_ui()
        self._poll_queue()

        if not ap.check_ffmpeg_available():
            self.after(300, self._warn_ffmpeg_missing)

    # ------------------------------------------------------------------ #
    # State
    # ------------------------------------------------------------------ #

    def _build_vars(self):
        self.var_filename = tk.StringVar(value="No file selected")
        self.var_duration = tk.StringVar(value="Duration: --:--")

        self.var_auto_speed = tk.BooleanVar(value=True)
        self.var_speed_mode = tk.StringVar(value="Auto")
        self.var_manual_speed = tk.DoubleVar(value=1.0)

        self.var_clean_voice = tk.BooleanVar(value=True)
        self.var_voice_enh = tk.BooleanVar(value=True)

        self.var_effect = tk.StringVar(value="None")

        self.var_bg_music = tk.BooleanVar(value=False)
        self.var_music_filename = tk.StringVar(value="No music selected")
        self.var_music_volume = tk.DoubleVar(value=18.0)

        self.var_output_format = tk.StringVar(value="WAV")
        self.var_output_folder = tk.StringVar(value=self.output_folder)

        self.var_status = tk.StringVar(value="Ready.")
        self.var_progress = tk.DoubleVar(value=0.0)

    # ------------------------------------------------------------------ #
    # UI construction
    # ------------------------------------------------------------------ #

    def _build_ui(self):
        pad = {"padx": 10, "pady": 6}

        # --- Select audio ------------------------------------------------
        frm_select = ttk.LabelFrame(self, text="1. Select Audio")
        frm_select.pack(fill="x", **pad)

        ttk.Button(frm_select, text="Select Audio", command=self._on_select_audio) \
            .pack(side="left", padx=8, pady=8)
        info = ttk.Frame(frm_select)
        info.pack(side="left", fill="x", expand=True, padx=8)
        ttk.Label(info, textvariable=self.var_filename, wraplength=380).pack(anchor="w")
        ttk.Label(info, textvariable=self.var_duration).pack(anchor="w")

        # --- Speed ---------------------------------------------------------
        frm_speed = ttk.LabelFrame(self, text="2. Speed Correction")
        frm_speed.pack(fill="x", **pad)

        ttk.Checkbutton(frm_speed, text="Auto Speed Correction",
                         variable=self.var_auto_speed,
                         command=self._refresh_speed_controls).pack(anchor="w", padx=8, pady=(6, 0))

        mode_row = ttk.Frame(frm_speed)
        mode_row.pack(fill="x", padx=8, pady=4)
        ttk.Label(mode_row, text="Mode:").pack(side="left")
        self.cmb_speed_mode = ttk.Combobox(mode_row, textvariable=self.var_speed_mode,
                                            values=["Auto", "Manual"], state="readonly", width=10)
        self.cmb_speed_mode.pack(side="left", padx=6)
        self.cmb_speed_mode.bind("<<ComboboxSelected>>", lambda e: self._refresh_speed_controls())

        self.lbl_manual_speed = ttk.Label(frm_speed, text="Manual speed: 1.00x")
        self.lbl_manual_speed.pack(anchor="w", padx=8)
        self.scl_manual_speed = ttk.Scale(frm_speed, from_=0.85, to=1.20, orient="horizontal",
                                           variable=self.var_manual_speed,
                                           command=self._on_manual_speed_change)
        self.scl_manual_speed.pack(fill="x", padx=8, pady=(0, 8))

        # --- Voice quality ---------------------------------------------------
        frm_voice = ttk.LabelFrame(self, text="3. Voice Quality")
        frm_voice.pack(fill="x", **pad)
        ttk.Checkbutton(frm_voice, text="Clean Voice (noise reduction)",
                         variable=self.var_clean_voice).pack(anchor="w", padx=8, pady=4)
        ttk.Checkbutton(frm_voice, text="Voice Enhancement (clarity EQ)",
                         variable=self.var_voice_enh).pack(anchor="w", padx=8, pady=(0, 6))

        # --- Effects -----------------------------------------------------
        frm_fx = ttk.LabelFrame(self, text="4. Effects (optional)")
        frm_fx.pack(fill="x", **pad)
        row = ttk.Frame(frm_fx)
        row.pack(fill="x", padx=8, pady=8)
        ttk.Label(row, text="Effect:").pack(side="left")
        ttk.Combobox(row, textvariable=self.var_effect, values=EFFECT_NAMES,
                     state="readonly", width=20).pack(side="left", padx=6)

        # --- Background music ---------------------------------------------
        frm_music = ttk.LabelFrame(self, text="5. Background Music (optional)")
        frm_music.pack(fill="x", **pad)
        ttk.Checkbutton(frm_music, text="Background Music",
                         variable=self.var_bg_music,
                         command=self._refresh_music_controls).pack(anchor="w", padx=8, pady=(6, 0))

        music_row = ttk.Frame(frm_music)
        music_row.pack(fill="x", padx=8, pady=4)
        self.btn_select_music = ttk.Button(music_row, text="Select Music",
                                            command=self._on_select_music)
        self.btn_select_music.pack(side="left")
        ttk.Label(music_row, textvariable=self.var_music_filename, wraplength=380) \
            .pack(side="left", padx=8)

        ttk.Label(frm_music, text="Music volume:").pack(anchor="w", padx=8)
        self.scl_music_vol = ttk.Scale(frm_music, from_=5, to=40, orient="horizontal",
                                        variable=self.var_music_volume)
        self.scl_music_vol.pack(fill="x", padx=8, pady=(0, 8))

        # --- Output --------------------------------------------------------
        frm_out = ttk.LabelFrame(self, text="6. Output")
        frm_out.pack(fill="x", **pad)

        out_row = ttk.Frame(frm_out)
        out_row.pack(fill="x", padx=8, pady=6)
        ttk.Label(out_row, text="Format:").pack(side="left")
        ttk.Combobox(out_row, textvariable=self.var_output_format,
                     values=["WAV", "MP3"], state="readonly", width=8) \
            .pack(side="left", padx=6)

        folder_row = ttk.Frame(frm_out)
        folder_row.pack(fill="x", padx=8, pady=(0, 8))
        ttk.Button(folder_row, text="Output Folder...",
                   command=self._on_select_output_folder).pack(side="left")
        ttk.Label(folder_row, textvariable=self.var_output_folder, wraplength=380) \
            .pack(side="left", padx=8)

        # --- Process ---------------------------------------------------------
        frm_process = ttk.Frame(self)
        frm_process.pack(fill="x", **pad)

        self.btn_process = ttk.Button(frm_process, text="PROCESS AUDIO",
                                       command=self._on_process_clicked)
        self.btn_process.pack(fill="x", ipady=8)

        self.progress_bar = ttk.Progressbar(frm_process, variable=self.var_progress,
                                             maximum=100)
        self.progress_bar.pack(fill="x", pady=8)

        ttk.Label(frm_process, textvariable=self.var_status).pack(anchor="w")

        self.btn_open_output = ttk.Button(frm_process, text="Open Output Folder",
                                           command=self._on_open_output_folder)
        self.btn_open_output.pack(fill="x", pady=(8, 0))

        self._refresh_speed_controls()
        self._refresh_music_controls()

    # ------------------------------------------------------------------ #
    # UI state helpers
    # ------------------------------------------------------------------ #

    def _refresh_speed_controls(self):
        auto_on = self.var_auto_speed.get()
        state = "normal" if auto_on else "disabled"
        self.cmb_speed_mode.configure(state="readonly" if auto_on else "disabled")

        manual_selected = auto_on and self.var_speed_mode.get() == "Manual"
        self.scl_manual_speed.configure(state="normal" if manual_selected else "disabled")
        self.lbl_manual_speed.configure(
            state="normal" if manual_selected else "disabled")

    def _on_manual_speed_change(self, _value):
        self.lbl_manual_speed.configure(text=f"Manual speed: {self.var_manual_speed.get():.2f}x")

    def _refresh_music_controls(self):
        on = self.var_bg_music.get()
        state = "normal" if on else "disabled"
        self.btn_select_music.configure(state=state)
        self.scl_music_vol.configure(state=state)

    # ------------------------------------------------------------------ #
    # File selection
    # ------------------------------------------------------------------ #

    def _on_select_audio(self):
        path = filedialog.askopenfilename(title="Select Audio File",
                                           filetypes=INPUT_FORMATS)
        if not path:
            return
        self.input_path = path
        self.var_filename.set(os.path.basename(path))
        self.var_status.set("Reading audio info...")
        threading.Thread(target=self._load_duration_async, args=(path,), daemon=True).start()

    def _load_duration_async(self, path: str):
        try:
            duration = ap.get_audio_duration_seconds(path)
            mins, secs = divmod(int(duration), 60)
            self._progress_queue.put(("duration", f"Duration: {mins:02d}:{secs:02d}"))
            self._progress_queue.put(("status", "Ready."))
        except ap.AudioProcessingError as exc:
            self._progress_queue.put(("error", str(exc)))
        except Exception as exc:  # never crash on a bad file
            self._progress_queue.put(("error", f"Could not read audio file:\n{exc}"))

    def _on_select_music(self):
        path = filedialog.askopenfilename(
            title="Select Background Music",
            filetypes=[("Audio files", "*.mp3 *.wav"), ("All files", "*.*")],
        )
        if not path:
            return
        self.music_path = path
        self.var_music_filename.set(os.path.basename(path))

    def _on_select_output_folder(self):
        folder = filedialog.askdirectory(title="Select Output Folder")
        if not folder:
            return
        self.output_folder = folder
        self.var_output_folder.set(folder)

    def _on_open_output_folder(self):
        folder = self.output_folder
        os.makedirs(folder, exist_ok=True)
        try:
            if sys.platform.startswith("win"):
                os.startfile(folder)  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.run(["open", folder])
            else:
                subprocess.run(["xdg-open", folder])
        except Exception as exc:
            messagebox.showerror(APP_TITLE, f"Could not open output folder:\n{exc}")

    # ------------------------------------------------------------------ #
    # Processing
    # ------------------------------------------------------------------ #

    def _on_process_clicked(self):
        if self._worker_thread and self._worker_thread.is_alive():
            return

        if not self.input_path:
            messagebox.showwarning(APP_TITLE, "Please select an audio file first.")
            return

        if self.var_bg_music.get() and not self.music_path:
            messagebox.showwarning(APP_TITLE, "Please select a background music file, "
                                                "or turn off 'Background Music'.")
            return

        settings = ap.ProcessingSettings(
            auto_speed_correction=self.var_auto_speed.get(),
            speed_mode=self.var_speed_mode.get(),
            manual_speed=self.var_manual_speed.get(),
            clean_voice=self.var_clean_voice.get(),
            voice_enhancement=self.var_voice_enh.get(),
            effect_name=self.var_effect.get(),
            background_music=self.var_bg_music.get(),
            music_path=self.music_path,
            music_volume_percent=self.var_music_volume.get(),
            music_ducking=True,
            output_format="mp3" if self.var_output_format.get() == "MP3" else "wav",
            output_folder=self.output_folder,
        )

        self.btn_process.configure(state="disabled")
        self.var_progress.set(0)
        self.var_status.set("Starting...")

        self._worker_thread = threading.Thread(
            target=self._run_processing, args=(self.input_path, settings), daemon=True
        )
        self._worker_thread.start()

    def _run_processing(self, input_path: str, settings: ap.ProcessingSettings):
        def progress_cb(percent: int, status: str):
            self._progress_queue.put(("progress", percent, status))

        try:
            out_path = ap.process_audio(input_path, settings, progress_cb=progress_cb)
            self._progress_queue.put(("done", out_path))
        except ap.AudioProcessingError as exc:
            self._progress_queue.put(("error", str(exc)))
        except Exception as exc:  # absolute last resort: never crash the app
            self._progress_queue.put(("error", f"Unexpected error:\n{exc}"))

    # ------------------------------------------------------------------ #
    # Queue polling (keeps all Tk updates on the main thread)
    # ------------------------------------------------------------------ #

    def _poll_queue(self):
        try:
            while True:
                item = self._progress_queue.get_nowait()
                kind = item[0]

                if kind == "progress":
                    _, percent, status = item
                    self.var_progress.set(percent)
                    self.var_status.set(status)

                elif kind == "duration":
                    self.var_duration.set(item[1])

                elif kind == "status":
                    self.var_status.set(item[1])

                elif kind == "done":
                    out_path = item[1]
                    self.var_status.set(f"Done! Saved to: {out_path}")
                    self.btn_process.configure(state="normal")
                    messagebox.showinfo(APP_TITLE, f"Processing complete!\n\nSaved to:\n{out_path}")

                elif kind == "error":
                    message = item[1]
                    self.var_status.set("Error - see message.")
                    self.var_progress.set(0)
                    self.btn_process.configure(state="normal")
                    messagebox.showerror(APP_TITLE, message)

        except queue.Empty:
            pass

        self.after(100, self._poll_queue)

    def _warn_ffmpeg_missing(self):
        messagebox.showwarning(
            APP_TITLE,
            "FFmpeg was not found on your system PATH.\n\n"
            "This application requires FFmpeg to read/write audio files.\n"
            "Please install it and restart the app. See README.md for instructions."
        )


def main():
    app = VoiceEnhancerApp()
    app.mainloop()


if __name__ == "__main__":
    main()
