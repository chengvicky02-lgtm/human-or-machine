"""Window-level codec treatment recorded by the Pilot retraining experiment."""

from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import imageio_ffmpeg
import numpy as np
from scipy.signal import fftconvolve, firwin

from .audio import NATIVE, resample

TREATMENT = "mono16k_lowpass7k_mp3_64kbps"
RATE = 16000
FILTER = firwin(321, 7000, window=("kaiser", 8.6), fs=RATE).astype(np.float32)


def matched_windows(windows):
    """Apply the recorded treatment after native-rate segmentation and before padding."""
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-nostdin"]
    # A seekable MP3 preserves the delay and padding information used on decode.
    with TemporaryDirectory(prefix="music-detector-matched-") as folder:
        for index, wave in enumerate(windows):
            path = str(Path(folder) / f"{index}.mp3")
            filtered = fftconvolve(resample(wave, NATIVE, RATE), FILTER, mode="same")
            codec_input = np.asarray(filtered, dtype="<f4")
            subprocess.run(
                command + ["-f", "f32le", "-ar", str(RATE), "-ac", "1", "-i", "pipe:0",
                           "-map_metadata", "-1", "-c:a", "libmp3lame", "-b:a", "64k", path],
                input=codec_input.tobytes(), capture_output=True, check=True, timeout=12,
            )
            decoded = subprocess.run(
                command + ["-i", path, "-f", "f32le", "-ac", "1", "-ar", str(RATE), "pipe:1"],
                capture_output=True, check=True, timeout=12,
            )
            sample = np.frombuffer(decoded.stdout, dtype="<f4")
            if len(sample) != len(codec_input) or not np.isfinite(sample).all():
                raise ValueError("Matched audio processing produced an invalid MP3 round trip.")
            yield resample(sample, RATE, NATIVE)
