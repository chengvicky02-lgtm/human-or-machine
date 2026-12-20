"""Consistent clips, standards-based perturbations and model-specific features."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import json
from pathlib import Path
import subprocess
from time import perf_counter

import imageio_ffmpeg
import librosa
import numpy as np
import pandas as pd
import soundfile as sf

NATIVE = 24000
AST_RATE = 16000
CACHE_VERSION = 1
ORIGINAL = ("clean", 0)


def resample(wave, source_rate, rate):
    if rate == source_rate:
        return wave
    return librosa.resample(wave, orig_sr=source_rate, target_sr=rate, res_type="soxr_hq")


def load_audio(path):
    data, rate = sf.read(path, dtype="float32", always_2d=True)
    if data.size == 0 or not np.isfinite(data).all():
        raise ValueError("Audio is empty or has non-finite values")
    return data.mean(axis=1, dtype="float32"), rate


def segment_starts(length, size, limit=0):
    starts = list(range(0, max(1, length - size + 1), size))
    if length > size and len(starts) == 1:
        starts = [(length - size) // 2]
    if limit and len(starts) > limit:
        if limit == 1:
            return [(length - size) // 2]
        positions = np.linspace(0, len(starts) - 1, limit).round().astype(int)
        return [starts[i] for i in positions]
    return starts


def padded(data, size):
    data = data[:size]
    return np.pad(data, (0, size - len(data))).astype(np.float32, copy=False)


def mp3_roundtrip(wave, rate, bitrate):
    codec_input = resample(wave, rate, 44100).astype("<f4")
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    common = [ff, "-hide_banner", "-loglevel", "error", "-nostdin"]
    # A seekable temporary output allows FFmpeg to write encoder-delay metadata.
    import tempfile
    with tempfile.TemporaryDirectory() as temp:
        path = str(Path(temp) / "codec.mp3")
        subprocess.run(common + ["-f", "f32le", "-ar", "44100", "-ac", "1",
                       "-i", "pipe:0", "-c:a", "libmp3lame", "-b:a", f"{bitrate}k", path],
                       input=codec_input.tobytes(), capture_output=True, check=True)
        decoded = subprocess.run(common + ["-i", path, "-f", "f32le", "-ac", "1",
                                 "-ar", str(rate), "pipe:1"], capture_output=True, check=True)
    return np.frombuffer(decoded.stdout, dtype="<f4")[:len(wave)]


def perturb(wave, kind, amount, rng):
    if kind == "clean":
        return wave
    if kind == "mp3":
        return mp3_roundtrip(wave, NATIVE, int(amount))
    if kind == "noise":
        noise = rng.standard_normal(len(wave)).astype(np.float32)
        signal = np.mean(wave.astype(np.float64) ** 2)
        power = np.mean(noise.astype(np.float64) ** 2)
        return wave + noise * np.float32(np.sqrt(signal / (power * 10 ** (amount / 10))))
    if kind == "duration":
        center = max(0, (len(wave) - int(amount * NATIVE)) // 2)
        return wave[center:center + int(amount * NATIVE)]
    if kind == "stretch":
        return librosa.effects.time_stretch(wave, rate=amount) if amount != 1 else wave
    if kind == "pitch":
        return librosa.effects.pitch_shift(wave, sr=NATIVE, n_steps=amount) if amount else wave
    if kind == "gain":
        return wave * np.float32(10 ** (amount / 20))
    raise ValueError(f"Unknown perturbation {kind!r}")


def mel_and_mfcc(wave):
    power = np.abs(librosa.stft(wave, n_fft=1024, hop_length=240)) ** 2
    mel_power = librosa.feature.melspectrogram(S=power, sr=NATIVE, n_fft=1024, n_mels=64)
    mel = librosa.power_to_db(mel_power, ref=1.0, top_db=None)
    stats = [
        librosa.feature.mfcc(S=mel, n_mfcc=20),
        librosa.feature.spectral_centroid(S=power, sr=NATIVE),
        librosa.feature.spectral_bandwidth(S=power, sr=NATIVE),
        librosa.feature.spectral_rolloff(S=power, sr=NATIVE),
        librosa.feature.spectral_flatness(S=power, power=1),
        librosa.feature.rms(y=wave, frame_length=1024, hop_length=240),
        librosa.feature.zero_crossing_rate(wave, frame_length=1024, hop_length=240),
    ]
    vector = np.concatenate([np.concatenate((s.mean(axis=1), s.std(axis=1))) for s in stats])
    return mel.astype(np.float32), vector.astype(np.float32)


def stable_rng(seed, key):
    digest = hashlib.sha256(f"{seed}:{key}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def make_segments(wave, rate, seconds, count):
    data = resample(wave, rate, NATIVE)
    size = round(seconds * NATIVE)
    return [(start / NATIVE, data[start:start + size]) for start in segment_starts(len(data), size, count)]


def build_features(frame, cache, cfg, setting=ORIGINAL, need_ast=False, training_augment=False):
    identity = [(r.sample_id, r.checksum) for r in frame.itertuples()]
    metadata = dict(version=CACHE_VERSION, identity=identity, setting=setting,
                    seed=cfg["seed"], seconds=cfg["segment_seconds"], count=cfg["clips_per_track"],
                    ast=need_ast, training_augment=training_augment)
    key = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()[:24]
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    folder = cache / key
    if (folder / "index.csv").exists():
        return load_features(folder)
    started = perf_counter()
    size = cfg["segment_seconds"] * NATIVE

    def process(row):
        wave, rate = load_audio(row.file_path)
        records, spec, vectors, ast_audio = [], [], [], []
        for number, (start, samples) in enumerate(make_segments(wave, rate, cfg["segment_seconds"], cfg["clips_per_track"])):
            clip_id = f"{row.sample_id}/{number}"
            rng = stable_rng(cfg["seed"], (clip_id, setting))
            kind, amount = setting
            if training_augment:
                options = [("clean", 0), ("mp3", 64), ("mp3", 128), ("noise", 15),
                           ("noise", 25), ("stretch", .9), ("stretch", 1.1), ("gain", -4)]
                kind, amount = options[int(rng.integers(len(options)))]
            transformed = perturb(samples, kind, amount, rng)
            fixed = padded(transformed, size)
            mel, mfcc = mel_and_mfcc(fixed)
            records.append(dict(clip_id=clip_id, sample_id=row.sample_id, track_id=row.track_id,
                                offset_seconds=start, content_seconds=len(samples)/NATIVE))
            spec.append(mel)
            vectors.append(mfcc)
            if need_ast:
                ast_audio.append(resample(fixed, NATIVE, AST_RATE).astype(np.float32))
        return records, spec, vectors, ast_audio

    # Initialize lazily compiled filters before threads start.
    first = next(frame.itertuples(index=False))
    process(first)
    folder.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(cfg["workers"]) as pool:
        chunks = pool.map(process, frame.itertuples(index=False))
        clip_rows, mel, mfcc, ast_audio = [], [], [], []
        for rows, specs, vectors, audio in chunks:
            clip_rows.extend(rows)
            mel.extend(specs)
            mfcc.extend(vectors)
            ast_audio.extend(audio)
    np.save(folder / "mel.npy", np.stack(mel))
    np.save(folder / "mfcc.npy", np.stack(mfcc))
    if need_ast:
        np.save(folder / "ast_audio.npy", np.stack(ast_audio))
    (folder / "cache.json").write_text(json.dumps({"seconds": perf_counter() - started,
                                                 "version": CACHE_VERSION}), encoding="utf-8")
    index_tmp = folder / "index.part"
    pd.DataFrame(clip_rows).to_csv(index_tmp, index=False)
    index_tmp.replace(folder / "index.csv")
    print(f"Features {setting}: {len(clip_rows)} clips in {perf_counter() - started:.1f}s", flush=True)
    return load_features(folder)


def load_features(folder):
    cache = dict(index=pd.read_csv(folder / "index.csv"), folder=folder)
    for name in ("mel", "mfcc", "ast_audio"):
        path = folder / f"{name}.npy"
        if path.exists():
            cache[name] = np.load(path, mmap_mode="r")
    return cache
