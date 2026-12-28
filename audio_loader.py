import math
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
        self.analyze_button = tk.Button(
            toolbar,
            text="Analyze",
            command=self.analyze_audio,
            state=tk.DISABLED,
        )
        self.analyze_button.pack(side=tk.LEFT, padx=(8, 0))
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
        self.analyze_button.config(state=tk.NORMAL)
        self.draw_waveform()

    def analyze_audio(self) -> None:
        if self.samples is None:
            return

        peak_amplitude, rms_amplitude = self.measure_amplitude(self.samples)
        dominant_frequency = self.find_dominant_frequency(
            self.samples, self.sample_rate
        )
        peak_level = 20 * math.log10(peak_amplitude) if peak_amplitude else -math.inf
        rms_level = 20 * math.log10(rms_amplitude) if rms_amplitude else -math.inf
        frequency_text = (
            f"{dominant_frequency:.2f} Hz"
            if dominant_frequency is not None
            else "Not detected (silence or too little data)"
        )

        messagebox.showinfo(
            "Audio analysis",
            f"Dominant frequency: {frequency_text}\n"
            f"Peak amplitude: {peak_amplitude:.4f} FS\n"
            f"RMS amplitude: {rms_amplitude:.4f} FS\n"
            f"Peak level: {peak_level:.2f} dBFS\n"
            f"RMS level: {rms_level:.2f} dBFS\n\n"
            "Amplitude is relative to digital full scale (FS).",
        )

    @staticmethod
    def measure_amplitude(samples: np.ndarray) -> tuple[float, float]:
        if samples.size == 0:
            return 0.0, 0.0

        peak_amplitude = 0.0
        sum_of_squares = 0.0
        chunk_size = 65536

        for start in range(0, samples.size, chunk_size):
            chunk = samples[start : start + chunk_size].astype(
                np.float64, copy=False
            )
            peak_amplitude = max(peak_amplitude, float(np.max(np.abs(chunk))))
            sum_of_squares += float(np.dot(chunk, chunk))

        rms_amplitude = math.sqrt(sum_of_squares / samples.size)
        return peak_amplitude, rms_amplitude

    @staticmethod
    def find_dominant_frequency(
        samples: np.ndarray, sample_rate: int
    ) -> float | None:
        window_size = min(samples.size, 65536)
        if window_size < 4:
            return None

        last_start = samples.size - window_size
        step = max(1, window_size // 2)
        starts = list(range(0, last_start + 1, step))
        if starts[-1] != last_start:
            starts.append(last_start)
        if len(starts) > 50:
            indices = np.linspace(0, len(starts) - 1, 50, dtype=int)
            starts = [starts[index] for index in indices]

        window = np.hanning(window_size)
        power = np.zeros(window_size // 2 + 1, dtype=np.float64)
        for start in starts:
            spectrum = np.fft.rfft(samples[start : start + window_size] * window)
            power += np.abs(spectrum) ** 2

        power[0] = 0
        if not np.any(power[1:]):
            return None

        peak_bin = 1 + int(np.argmax(power[1:]))
        return peak_bin * sample_rate / window_size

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
