import av
import numpy as np
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox


SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"}
FILE_PATTERNS = ("*.wav", "*.mp3", "*.flac", "*.ogg", "*.m4a", "*.aac")


class AudioLoader:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Audio Data Loader")
        self.root.geometry("800x500")
        self.peaks: list[float] = []
        self.samples: np.ndarray | None = None
        self.sample_rate = 0

        toolbar = tk.Frame(root, padx=12, pady=12)
        toolbar.pack(fill=tk.X)

        tk.Button(toolbar, text="Load audio file", command=self.load_audio).pack(
            side=tk.LEFT
        )
        self.file_label = tk.Label(toolbar, text="No audio loaded", anchor="w")
        self.file_label.pack(side=tk.LEFT, padx=12, fill=tk.X, expand=True)

        self.details = tk.Label(root, text="", anchor="w", padx=12)
        self.details.pack(fill=tk.X)

        self.waveform = tk.Canvas(root, background="white", height=330)
        self.waveform.pack(fill=tk.BOTH, expand=True, padx=12, pady=12)
        self.waveform.bind("<Configure>", self.draw_waveform)

    def load_audio(self) -> None:
        file_path = filedialog.askopenfilename(
            title="Select an audio file",
            filetypes=[("Supported audio", FILE_PATTERNS)],
        )
        if not file_path:
            return
        if Path(file_path).suffix.lower() not in SUPPORTED_EXTENSIONS:
            messagebox.showerror(
                "Unable to load audio",
                "Choose a WAV, MP3, FLAC, OGG, M4A, or AAC file.",
            )
            return

        try:
            self.samples, self.sample_rate = self.read_audio(file_path)
            self.peaks = self.build_peaks(self.samples)
        except (av.error.FFmpegError, OSError, ValueError) as error:
            messagebox.showerror("Unable to load audio", str(error))
            return

        duration = len(self.samples) / self.sample_rate
        self.file_label.config(text=Path(file_path).name)
        self.details.config(
            text=f"{self.sample_rate:,} Hz  |  {duration:.2f} seconds"
        )
        self.draw_waveform()

    @staticmethod
    def read_audio(file_path: str) -> tuple[np.ndarray, int]:
        sample_blocks: list[np.ndarray] = []

        with av.open(file_path) as container:
            audio_stream = next(
                (stream for stream in container.streams if stream.type == "audio"),
                None,
            )
            if audio_stream is None:
                raise ValueError("The selected file contains no audio stream.")
            if not audio_stream.rate:
                raise ValueError("The audio stream has no sample-rate information.")

            resampler = av.AudioResampler(
                format="fltp", layout="mono", rate=audio_stream.rate
            )
            for frame in container.decode(audio_stream):
                sample_blocks.extend(
                    converted.to_ndarray().reshape(-1)
                    for converted in resampler.resample(frame)
                )
            sample_blocks.extend(
                converted.to_ndarray().reshape(-1)
                for converted in resampler.resample(None)
            )

        if not sample_blocks:
            raise ValueError("The selected file contains no audio samples.")

        samples = np.concatenate(sample_blocks).astype(np.float32, copy=False)
        return samples, audio_stream.rate

    @staticmethod
    def build_peaks(samples: np.ndarray) -> list[float]:
        sample_count = samples.size
        if sample_count == 0:
            return []

        peak_count = min(sample_count, 2000)
        return [
            float(
                np.max(
                    np.abs(
                        samples[
                            index * sample_count // peak_count :
                            (index + 1) * sample_count // peak_count
                        ]
                    )
                )
            )
            for index in range(peak_count)
        ]

    def draw_waveform(self, _event: tk.Event | None = None) -> None:
        self.waveform.delete("all")
        width = _event.width if _event is not None else self.waveform.winfo_width()
        height = _event.height if _event is not None else self.waveform.winfo_height()
        if not self.peaks or width <= 1 or height <= 1:
            return

        middle = height / 2
        self.waveform.create_line(0, middle, width, middle, fill="#cccccc")
        scale = height * 0.45
        peak_count = len(self.peaks)
        for x in range(width):
            start = x * peak_count // width
            end = max(start + 1, (x + 1) * peak_count // width)
            peak = max(self.peaks[start:end])
            amplitude = min(peak, 1.0) * scale
            self.waveform.create_line(
                x, middle - amplitude, x, middle + amplitude, fill="#2764c5"
            )


if __name__ == "__main__":
    app = tk.Tk()
    AudioLoader(app)
    app.mainloop()
