"""Local interface using explicit, locally trained model checkpoints."""
from functools import lru_cache
from hashlib import file_digest
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .audio import AST_RATE, NATIVE, load_audio, make_segments, mel_and_mfcc, padded, resample
from .matched_audio import TREATMENT, matched_windows
from .models import ASTDetector, AST_ID, AST_REV, ast_extractor, device_for, load_model, raw_predict

MODEL_FILES = {"mfcc": "mfcc.joblib", "cnn": "cnn.pt", "frozen_ast": "frozen_ast.joblib",
               "tuned_ast": "tuned_ast.pt"}


class LocalDetector:
    def __init__(self, checkpoint, ast_path, device, training="original"):
        self.checkpoint = Path(checkpoint)
        self.ast_path = ast_path
        self.device = device_for(device)
        self.training = training
        self.run = None
        if training == "matched":
            self.run = json.loads((self.checkpoint.parent / "run.json").read_text(encoding="utf-8"))
            if (self.run["status"], self.run["train_audio"], self.run["treatment"]) != ("complete", "matched", TREATMENT):
                raise ValueError("Matched Audio Training requires a complete run with the recorded codec treatment.")
            if self.run["pretrained"] != {"id": AST_ID, "revision": AST_REV}:
                raise ValueError("The matched run requires a different AST base.")
        elif training != "original":
            raise ValueError(f"Unknown training version: {training}")
        self.available = {}
        for name, weight in MODEL_FILES.items():
            descriptor = self.checkpoint / f"{name}.json"
            if descriptor.is_file():
                info = json.loads(descriptor.read_text(encoding="utf-8"))
                if (info["model"] != name or info["checkpoint"] != weight
                        or info.get("train_audio", "original") != training
                        or not math.isfinite(info["threshold"]) or not 0 <= info["threshold"] <= 1):
                    raise ValueError(f"Invalid {training} checkpoint descriptor: {descriptor}")
                if self.run and (info["config"] != self.run["config"]
                                 or info.get("threshold_data") != "matched validation only"
                                 or ("ast" in name and info.get("ast_revision") != AST_REV)):
                    raise ValueError(f"Matched checkpoint does not agree with its run: {descriptor}")
                if (self.checkpoint / weight).is_file():
                    self.available[name] = info
        if self.run and set(self.available) != set(self.run["models_completed"]):
            raise FileNotFoundError(f"Missing matched checkpoints in {checkpoint}")
        if not self.available:
            raise FileNotFoundError(f"No trained audio checkpoints found in {checkpoint}")

    @lru_cache(maxsize=8)
    def estimator(self, name):
        if "ast" in name:
            self.verify_ast_base()
        return load_model(name, self.checkpoint, self.device, self.ast_path)

    @lru_cache(maxsize=2)
    def verify_ast_base(self):
        if self.run and self.ast_path:
            local = Path(self.ast_path) / "model.safetensors"
            if local.is_file():
                with local.open("rb") as stream:
                    if file_digest(stream, "sha256").hexdigest() != self.run["pretrained_weight_sha256"]:
                        raise ValueError("Local AST base does not match the checkpoint recorded for Matched Audio Training.")

    @lru_cache(maxsize=2)
    def frozen_encoder(self):
        return ASTDetector(self.ast_path).to(self.device).eval()

    @lru_cache(maxsize=2)
    def extractor(self):
        return ast_extractor(self.ast_path)

    def infer(self, path, names, max_segments=60):
        if not names:
            raise ValueError("Select at least one trained model")
        wave, rate = load_audio(path)
        seconds_set = {self.available[name]["config"]["segment_seconds"] for name in names}
        counts = {self.available[name]["config"]["clips_per_track"] for name in names}
        if len(seconds_set) != 1 or len(counts) != 1:
            raise ValueError("The selected models use different evaluation-window protocols")
        seconds = seconds_set.pop()
        wave = resample(wave, rate, NATIVE)
        reference = dict(make_segments(wave, NATIVE, seconds, counts.pop()))
        all_windows = dict(make_segments(wave, NATIVE, seconds, max_segments)) if max_segments else {}
        all_windows.update(reference)
        segments = sorted(all_windows.items())
        if not segments:
            raise ValueError("No decoded audio")
        timeline = pd.DataFrame({
            "start_seconds": [x[0] for x in segments],
            "end_seconds": [x[0] + len(x[1]) / NATIVE for x in segments],
            "used_for_classification": [x[0] in reference for x in segments],
        })
        samples = [window for _, window in segments]
        if self.training == "matched":
            samples = matched_windows(samples)
        fixed = [padded(sample, seconds * NATIVE) for sample in samples]
        features = [mel_and_mfcc(sample) for sample in fixed]
        if any("ast" in name for name in names):
            extractor = self.extractor()
            samples = [resample(sample, NATIVE, AST_RATE) for sample in fixed]
            ast = extractor(samples, sampling_rate=AST_RATE, return_tensors="np")["input_values"].astype(np.float16)
        scores = []
        for name in names:
            estimator = self.estimator(name)
            if name == "mfcc":
                score = estimator.predict_proba(np.stack([x[1] for x in features]))[:, 1]
            elif name == "cnn":
                score = raw_predict(estimator, np.stack([x[0] for x in features]), self.device, 32)
            elif name == "frozen_ast":
                embeddings = raw_predict(self.frozen_encoder(), ast, self.device, 2, embed=True)
                score = estimator.predict_proba(embeddings)[:, 1]
            else:
                score = raw_predict(estimator, ast, self.device, 2)
            timeline[name] = score
            aggregate = float(np.mean(score[timeline.used_for_classification.to_numpy()]))
            threshold = self.available[name]["threshold"]
            label = "AI-generated" if aggregate >= threshold else "Human"
            scores.append({"Model": name, "AI-generation score": aggregate,
                           "Validation threshold": threshold, "Classification": label})
        return pd.DataFrame(scores), timeline, features[0][0]


def spectrogram_plot(mel, offset):
    fig, ax = plt.subplots(figsize=(8, 3))
    shown = ax.imshow(mel, origin="lower", aspect="auto", cmap="magma",
                      extent=(offset, offset + (mel.shape[1]-1)*.01, 0, mel.shape[0]))
    ax.set(xlabel="Track time (s)", ylabel="Mel band", title="First evaluated segment")
    fig.colorbar(shown, ax=ax, label="Power (dB)")
    fig.tight_layout()
    return fig


def timeline_plot(timeline, names):
    fig, ax = plt.subplots(figsize=(8, 3))
    midpoint = (timeline.start_seconds + timeline.end_seconds) / 2
    reference = timeline.used_for_classification
    for name in names:
        line, = ax.plot(midpoint, timeline[name], marker="o", label=name)
        ax.scatter(midpoint[reference], timeline.loc[reference, name], s=55, marker="D",
                   facecolors=line.get_color(), edgecolors="white", linewidth=.7, zorder=3)
    ax.set(xlabel="Segment midpoint (s)", ylabel="AI-generation score", ylim=(-.02, 1.02))
    ax.legend()
    fig.tight_layout()
    return fig


def make_app(checkpoint, ast_path, device, matched_out=None):
    import gradio as gr

    from .web_ui import build_app

    original = LocalDetector(checkpoint, ast_path, device)
    detectors = {"original": original}
    matched = Path(matched_out) if matched_out is not None else Path(checkpoint).parents[1] / "codec_matched_training_pilot"
    if matched_out is not None or matched.exists():
        detectors["matched"] = LocalDetector(matched / "checkpoints", ast_path, device, training="matched")

    def run(path, selected, compare):
        if path is None:
            raise gr.Error("Upload an MP3, WAV, or FLAC file.")
        if Path(path).suffix.lower() not in {".mp3", ".wav", ".flac"}:
            raise gr.Error("This demo accepts MP3, WAV, or FLAC.")
        models = list(original.available) if compare else [selected]
        table, timeline, mel = original.infer(path, models)
        return table, spectrogram_plot(mel, timeline.start_seconds.iloc[0]), timeline_plot(timeline, models)

    return build_app(detectors, run, Path.cwd())
