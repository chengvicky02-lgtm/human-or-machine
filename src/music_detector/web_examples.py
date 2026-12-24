"""Serve example clips from the Pilot test set and its saved predictions."""

import base64
import csv
from dataclasses import dataclass, field
from io import BytesIO
import logging
import subprocess

import numpy as np
import soundfile as sf

from .audio import NATIVE, load_audio, make_segments, mel_and_mfcc, padded
from .data import file_digest
from .matched_audio import matched_windows

DEMO_CLIPS = {
    "human": ("Just Your Game — The Friendly Dimension", "FMA Small · CC BY-NC-SA 3.0 US", "fma:18159"),
    "ai": ("Acoustic folk vocals — Udio", "SONICS · CC BY-NC 4.0", "sonics:fake_52095_udio_0"),
}


@dataclass
class ExampleClip:
    title: str
    source: str
    track_id: str
    results: dict = field(default_factory=dict)
    audio: str = ""
    duration: float = 0
    source_offset: float = 0
    peaks: list = field(default_factory=list)
    mel: dict = field(default_factory=dict)


def read_evaluation_window(root, track, verified_window):
    start, end = verified_window
    frames = round((end - start) * NATIVE)
    audio_root = (root / "data/research/raw").resolve()
    path = (root / track["file_path"]).resolve()
    if not path.is_relative_to(audio_root) or track["split"] != "test":
        raise ValueError("Example audio must refer to a Pilot test track.")
    if path.is_file():
        if file_digest(path) != track["checksum"]:
            raise ValueError("Example audio differs from the verified Pilot test track.")
        audio, rate = load_audio(path)
        [(offset, wave)] = make_segments(audio, rate, 10, 1)
        if round(offset * NATIVE) != round(start * NATIVE) or len(wave) != frames:
            raise ValueError("Example window differs from its archived evaluation window.")
        return offset, wave

    bundled = (root / "data/demo_examples").resolve()
    rows = test_rows(bundled / "manifest.csv", {track["track_id"]})
    if not rows:
        return None
    [row] = rows
    excerpt = (bundled / row["file"]).resolve()
    if (not excerpt.is_relative_to(bundled) or row["source_sha256"] != track["checksum"]
            or int(row["start_sample"]) != round(start * NATIVE) or int(row["frames"]) != frames
            or file_digest(excerpt) != row["clip_sha256"]):
        raise ValueError("Packaged preview differs from the archived evaluation window.")
    wave, rate = sf.read(excerpt, dtype="float32")
    if rate != NATIVE or wave.shape != (frames,) or not np.isfinite(wave).all():
        raise ValueError("Packaged preview has an unexpected sample rate, shape, or duration.")
    return start, wave


def audio_preview(clip, root, track, verified_window):
    window = read_evaluation_window(root, track, verified_window)
    if window is None:
        return
    offset, wave = window
    with BytesIO() as handle:
        sf.write(handle, wave, NATIVE, format="WAV", subtype="PCM_16")
        clip.audio = "data:audio/wav;base64," + base64.b64encode(handle.getvalue()).decode("ascii")
    clip.duration = len(wave) / NATIVE
    clip.source_offset = offset
    clip.peaks = [[float(part.min()), float(part.max())] for part in np.array_split(wave, min(len(wave), 900))]
    for training in clip.results:
        sample = wave
        if training == "matched":
            [sample] = matched_windows([wave])
        clip.mel[training] = mel_and_mfcc(padded(sample, 10 * NATIVE))[0]


def test_rows(path, track_ids):
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as stream:
        return [row for row in csv.DictReader(stream) if row["split"] == "test" and row["track_id"] in track_ids]


def load_examples(root, detectors):
    candidates = {key: ExampleClip(*details) for key, details in DEMO_CLIPS.items()}
    by_id = {clip.track_id: clip for clip in candidates.values()}
    tracks = {row["track_id"]: row for row in test_rows(root / "data/research/manifest.csv", by_id)}
    windows = {}
    for row in test_rows(root / "results/pilot/predictions/cnn_clips.csv", by_id):
        start = float(row["offset_seconds"])
        windows.setdefault(row["track_id"], set()).add((start, start + float(row["content_seconds"])))

    source_profiles = {"original": "results/pilot", "matched": "results/codec_matched_training_pilot"}
    for training, detector in detectors.items():
        run = root / source_profiles[training]
        if detector.checkpoint.resolve() != (run / "checkpoints").resolve():
            continue
        suffix = "test_matched" if training == "matched" else "tracks"
        for name, info in detector.available.items():
            threshold = info["threshold"]
            for row in test_rows(run / "predictions" / f"{name}_{suffix}.csv", by_id):
                if "threshold" in row and float(row["threshold"]) != threshold:
                    continue
                score = float(row["score"])
                if name in {"cnn", "tuned_ast"}:
                    score = float(np.float32(score))
                classification = "AI-generated" if score >= threshold else "Human"
                clip = by_id[row["track_id"]]
                clip.results.setdefault(training, {})[name] = {
                    "score": score, "threshold": threshold, "classification": classification,
                }

    examples = {}
    for key, clip in candidates.items():
        saved_windows = windows.get(clip.track_id, set())
        if not clip.results or len(saved_windows) != 1:
            continue
        if clip.track_id in tracks:
            try:
                audio_preview(clip, root, tracks[clip.track_id], next(iter(saved_windows)))
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
                logging.exception("Could not prepare audio or plots for %s.", clip.track_id)
        examples[key] = clip
    return examples
