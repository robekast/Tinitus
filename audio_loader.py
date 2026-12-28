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
        self.root.geometry("900x780")
        self.peaks: list[float] = []
        self.samples: np.ndarray | None = None
        self.sample_rate = 0
        self.fft_frequencies = np.array([], dtype=np.float64)
        self.fft_amplitudes = np.array([], dtype=np.float64)
        self.dominant_frequency: float | None = None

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
        self.file_label = tk.Label(
            toolbar,
            text="No audio loaded",
            anchor="w",
            justify=tk.LEFT,
            wraplength=650,
        )
        self.file_label.pack(side=tk.LEFT, padx=12, fill=tk.X, expand=True)

        self.details = tk.Label(root, text="", anchor="w", padx=12)
        self.details.pack(fill=tk.X)

        tk.Label(root, text="Waveform", anchor="w", padx=12).pack(fill=tk.X)
        self.waveform = tk.Canvas(root, background="white", height=260)
        self.waveform.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 8))
        self.waveform.bind("<Configure>", self.draw_waveform)

        tk.Label(root, text="FFT spectrum (dBFS)", anchor="w", padx=12).pack(
            fill=tk.X
        )
        self.spectrum = tk.Canvas(root, background="white", height=260)
        self.spectrum.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 12))
        self.spectrum.bind("<Configure>", self.draw_spectrum)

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
            samples, sample_rate = self.read_audio(file_path)
            peaks = self.build_peaks(samples)
            fft_frequencies, fft_amplitudes = self.calculate_spectrum(
                samples, sample_rate
            )
        except (av.error.FFmpegError, OSError, ValueError) as error:
            messagebox.showerror("Unable to load audio", str(error))
            return

        self.samples = samples
        self.sample_rate = sample_rate
        self.peaks = peaks
        self.fft_frequencies = fft_frequencies
        self.fft_amplitudes = fft_amplitudes
        self.dominant_frequency = self.find_dominant_frequency(
            fft_frequencies, fft_amplitudes
        )

        duration = len(samples) / sample_rate
        self.file_label.config(text=file_path)
        self.details.config(
            text=f"{sample_rate:,} Hz  |  {duration:.2f} seconds"
        )
        self.analyze_button.config(state=tk.NORMAL)
        self.draw_waveform()
        self.draw_spectrum()

    def analyze_audio(self) -> None:
        if self.samples is None:
            return

        peak_amplitude, rms_amplitude = self.measure_amplitude(self.samples)
        peak_level = 20 * math.log10(peak_amplitude) if peak_amplitude else -math.inf
        rms_level = 20 * math.log10(rms_amplitude) if rms_amplitude else -math.inf
        frequency_text = (
            f"{self.dominant_frequency:.2f} Hz"
            if self.dominant_frequency is not None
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
    def calculate_spectrum(
        samples: np.ndarray, sample_rate: int
    ) -> tuple[np.ndarray, np.ndarray]:
        window_size = min(samples.size, 65536)
        if window_size < 4 or sample_rate <= 0:
            empty = np.array([], dtype=np.float64)
            return empty, empty

        last_start = samples.size - window_size
        step = max(1, window_size // 2)
        starts = list(range(0, last_start + 1, step))
        if starts[-1] != last_start:
            starts.append(last_start)
        if len(starts) > 50:
            indices = np.linspace(0, len(starts) - 1, 50, dtype=int)
            starts = [starts[index] for index in indices]

        window = np.hanning(window_size)
        amplitudes = np.zeros(window_size // 2 + 1, dtype=np.float64)
        for start in starts:
            spectrum = np.fft.rfft(samples[start : start + window_size] * window)
            segment_amplitudes = 2 * np.abs(spectrum) / np.sum(window)
            segment_amplitudes[0] /= 2
            if window_size % 2 == 0:
                segment_amplitudes[-1] /= 2
            amplitudes += segment_amplitudes

        amplitudes /= len(starts)
        frequencies = np.fft.rfftfreq(window_size, d=1 / sample_rate)
        return frequencies, amplitudes

    @staticmethod
    def find_dominant_frequency(
        frequencies: np.ndarray, amplitudes: np.ndarray
    ) -> float | None:
        if amplitudes.size < 2 or not np.any(amplitudes[1:]):
            return None

        peak_bin = 1 + int(np.argmax(amplitudes[1:]))
        return float(frequencies[peak_bin])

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
            sample_rate = audio_stream.cctx.rate
            if not sample_rate:
                raise ValueError("The audio stream has no sample-rate information.")

            resampler = av.AudioResampler(
                format="fltp", layout="mono", rate=sample_rate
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
        return samples, sample_rate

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
        if (
            not self.peaks
            or self.samples is None
            or width <= 1
            or height <= 1
        ):
            return

        left, right, top, bottom = 64, 16, 14, 36
        plot_width = width - left - right
        plot_height = height - top - bottom
        if plot_width <= 1 or plot_height <= 1:
            return

        amplitude_scale = max(1.0, max(self.peaks))
        middle = top + plot_height / 2
        for value in (amplitude_scale, 0.0, -amplitude_scale):
            y = top + (amplitude_scale - value) / (2 * amplitude_scale) * plot_height
            self.waveform.create_line(
                left, y, width - right, y, fill="#dddddd"
            )
            label = "0" if value == 0 else f"{value:.1f}"
            self.waveform.create_text(
                left - 8, y, text=label, anchor=tk.E, fill="#555555"
            )

        duration = self.samples.size / self.sample_rate
        for fraction in (0.0, 0.5, 1.0):
            x = left + fraction * plot_width
            self.waveform.create_line(
                x, top, x, height - bottom, fill="#eeeeee"
            )
            self.waveform.create_text(
                x,
                height - bottom + 14,
                text=f"{duration * fraction:.2f}",
                anchor=tk.CENTER,
                fill="#555555",
            )
        self.waveform.create_text(
            left + plot_width / 2,
            height - 7,
            text="Time (s)",
            anchor=tk.CENTER,
            fill="#333333",
        )
        self.waveform.create_text(
            10,
            middle,
            text="Amplitude (FS)",
            angle=90,
            anchor=tk.CENTER,
            fill="#333333",
        )

        peak_count = len(self.peaks)
        for pixel in range(plot_width + 1):
            start = min(peak_count - 1, pixel * peak_count // plot_width)
            end = min(
                peak_count,
                max(start + 1, (pixel + 1) * peak_count // plot_width),
            )
            peak = max(self.peaks[start:end])
            amplitude = min(peak, amplitude_scale) / amplitude_scale * (
                plot_height / 2
            )
            x = left + pixel
            self.waveform.create_line(
                x,
                middle - amplitude,
                x,
                middle + amplitude,
                fill="#2764c5",
            )

    def draw_spectrum(self, _event: tk.Event | None = None) -> None:
        self.spectrum.delete("all")
        width = _event.width if _event is not None else self.spectrum.winfo_width()
        height = _event.height if _event is not None else self.spectrum.winfo_height()
        if self.fft_amplitudes.size == 0 or width <= 1 or height <= 1:
            return

        left, right, top, bottom = 64, 16, 16, 38
        plot_width = width - left - right
        plot_height = height - top - bottom
        if plot_width <= 1 or plot_height <= 1:
            return

        floor_db = -100.0
        amplitudes_db = 20 * np.log10(np.maximum(self.fft_amplitudes, 1e-5))
        for level in (0, -50, -100):
            y = top + (-level / -floor_db) * plot_height
            self.spectrum.create_line(
                left, y, width - right, y, fill="#dddddd"
            )
            self.spectrum.create_text(
                left - 8, y, text=str(level), anchor=tk.E, fill="#555555"
            )

        nyquist = self.sample_rate / 2
        for fraction in (0.0, 0.5, 1.0):
            x = left + fraction * plot_width
            frequency = fraction * nyquist
            self.spectrum.create_line(
                x, top, x, height - bottom, fill="#eeeeee"
            )
            self.spectrum.create_text(
                x,
                height - bottom + 16,
                text=f"{frequency:,.0f}",
                anchor=tk.CENTER,
                fill="#555555",
            )
        self.spectrum.create_text(
            left + plot_width / 2,
            height - 8,
            text="Frequency (Hz)",
            anchor=tk.CENTER,
            fill="#333333",
        )
        self.spectrum.create_text(
            8, top, text="dBFS", anchor=tk.NW, fill="#333333"
        )

        bin_count = amplitudes_db.size
        points: list[float] = []
        for pixel in range(plot_width + 1):
            start = min(bin_count - 1, pixel * bin_count // plot_width)
            end = min(
                bin_count,
                max(start + 1, (pixel + 1) * bin_count // plot_width),
            )
            level = float(np.max(amplitudes_db[start:end]))
            level = min(0.0, max(floor_db, level))
            x = left + pixel
            y = top + (-level / -floor_db) * plot_height
            points.extend((x, y))

        self.spectrum.create_line(*points, fill="#2764c5", width=2)


if __name__ == "__main__":
    app = tk.Tk()
    AudioLoader(app)
    app.mainloop()
