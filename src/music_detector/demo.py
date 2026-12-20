"""Local interface using explicit, locally trained model checkpoints."""
from functools import lru_cache
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .audio import AST_RATE, NATIVE, load_audio, make_segments, mel_and_mfcc, padded, resample
from .models import ASTDetector, ast_extractor, device_for, load_model, raw_predict


class LocalDetector:
    def __init__(self, checkpoint, ast_path, device):
        self.checkpoint = Path(checkpoint)
        self.ast_path = ast_path
        self.device = device_for(device)
        self.available = {}
        for name in ("mfcc", "cnn", "frozen_ast", "tuned_ast"):
            descriptor = self.checkpoint / f"{name}.json"
            if descriptor.is_file():
                info = json.loads(descriptor.read_text(encoding="utf-8"))
                if (self.checkpoint / info["checkpoint"]).is_file():
                    self.available[name] = info
        if not self.available:
            raise FileNotFoundError(f"No trained audio checkpoints found in {checkpoint}")

    @lru_cache(maxsize=4)
    def estimator(self, name):
        return load_model(name, self.checkpoint, self.device, self.ast_path)

    @lru_cache(maxsize=1)
    def frozen_encoder(self):
        return ASTDetector(self.ast_path).to(self.device).eval()

    @lru_cache(maxsize=1)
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
        fixed = [padded(x[1], seconds * NATIVE) for x in segments]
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


def make_app(checkpoint, ast_path, device):
    import gradio as gr
    detector = LocalDetector(checkpoint, ast_path, device)

    def run(path, selected, compare):
        if path is None:
            raise gr.Error("Upload an MP3, WAV, or FLAC file.")
        if Path(path).suffix.lower() not in {".mp3", ".wav", ".flac"}:
            raise gr.Error("This demo accepts MP3, WAV, or FLAC.")
        models = list(detector.available) if compare else [selected]
        table, timeline, mel = detector.infer(path, models)
        return table, spectrogram_plot(mel, timeline.start_seconds.iloc[0]), timeline_plot(timeline, models)

    style = """
    .gradio-container {max-width: 1050px !important}
    #detector-title {border-bottom: 2px solid #5d467c; margin-bottom: .75rem}
    """
    theme = gr.themes.Soft(primary_hue="violet", secondary_hue="pink")
    with gr.Blocks(title="Human or Machine?", theme=theme, css=style) as app:
        gr.Markdown("# Human or Machine?", elem_id="detector-title")
        with gr.Row():
            source = gr.Audio(sources=["upload"], type="filepath", label="Upload and play audio")
            with gr.Column():
                chosen = gr.Dropdown(list(detector.available), value=next(iter(detector.available)),
                                     label="Trained model")
                compare = gr.Checkbox(label="Compare all available models", value=False)
                analyze = gr.Button("Analyze audio", variant="primary")
        table = gr.Dataframe(label="Track results", interactive=False)
        with gr.Row():
            spec = gr.Plot(label="Mel-spectrogram")
            timeline = gr.Plot(label="Segment scores")
        gr.Markdown(
            "Scores are uncalibrated. The models may be unreliable on unfamiliar generators, "
            "mixed human and AI recordings, and heavily edited music. Pilot training sources "
            "differ by class. Diamond markers show the validation-matched windows used for the "
            "track result. The timeline samples up to 60 additional windows."
        )
        analyze.click(run, [source, chosen, compare], [table, spec, timeline], api_name="analyze")
    return app
