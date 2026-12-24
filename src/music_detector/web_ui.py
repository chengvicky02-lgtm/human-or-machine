"""Presentation and upload validation for the Gradio detector."""
import base64
from functools import partial
from html import escape
from io import BytesIO
import json
import logging
from pathlib import Path

from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from PIL import Image
import soundfile as sf

from .research_ui import about_page, research_page
from .web_examples import load_examples

ASSETS = Path(__file__).with_name("lab_assets")
MODEL_LABELS = {
    "mfcc": "MFCC + Logistic Regression",
    "cnn": "Log-Mel CNN",
    "frozen_ast": "Frozen AST + Logistic Regression",
    "tuned_ast": "Fine-tuned AST",
}
SHORT_LABELS = {
    "mfcc": "MFCC + LR",
    "cnn": "Log-Mel CNN",
    "frozen_ast": "Frozen AST",
    "tuned_ast": "Fine-tuned AST",
}
MODEL_COLORS = {"mfcc": "#8c4cd2", "cnn": "#ae347f", "frozen_ast": "#2e728c", "tuned_ast": "#5b6400"}
AUDIO_FORMATS = {".mp3": {"MP3", "MPEG"}, ".wav": {"WAV", "WAVEX", "RF64"}, ".flac": {"FLAC"}}
MEL_COLORS = LinearSegmentedColormap.from_list("lab_mel", ["#292430", "#633e8a", "#af75de", "#fac2f2", "#f0ee8b"])

BRAND = """
<header class="lab-header">
  <div class="lab-wordmark">
    <span class="lab-mark" aria-hidden="true">H<span>/</span>M</span>
    <span>Human or Machine?</span>
  </div>
</header>
"""

HERO = """
<section class="lab-hero">
  <div class="hero-copy">
    <h1>HUMAN OR<br>MACHINE?</h1>
    <p class="hero-subtitle">AI Music Detection Lab</p>
    <p class="hero-description">Upload a track, compare four models, and see which moments shaped the result.</p>
  </div>
  <div class="record-art" aria-hidden="true">
    <span class="hero-orbit"></span>
    <span class="record-sleeve"></span>
    <span class="record-vinyl"><span class="record-label"><b>H<span>/</span>M</b><i></i></span></span>
    <span class="record-star">✳</span><span class="record-pixel"></span><span class="record-cyan"></span>
  </div>
</section>
"""

EMPTY_SCORE = """
<div class="score-readout score-waiting">
  <span class="score-caption">AI-generation score</span>
  <div class="score-main"><strong class="score-number">—</strong><span class="result-chip">Awaiting audio</span></div>
  <div class="score-meter" aria-hidden="true"></div>
  <div class="meter-axis" aria-hidden="true"><span>0.00</span><span>0.50</span><span>1.00</span></div>
  <p>Upload a track and select Analyze Music.</p>
</div>
"""


class UploadError(ValueError):
    """A user-facing validation failure."""


def inspect_audio(path):
    if not path:
        raise UploadError("Upload an MP3, WAV, or FLAC track first.")
    suffix = Path(path).suffix.lower()
    if suffix not in AUDIO_FORMATS:
        raise UploadError("Choose an MP3, WAV, or FLAC file.")
    try:
        info = sf.info(path)
    except (OSError, RuntimeError, ValueError) as exc:
        raise UploadError("This file could not be decoded. Try another audio file.") from exc
    if info.format not in AUDIO_FORMATS[suffix]:
        raise UploadError("The file contents do not match its extension. Export it as MP3, WAV, or FLAC.")
    if info.frames <= 0 or info.samplerate <= 0:
        raise UploadError("This file does not contain playable audio.")
    return info


def waveform_preview(path, frames):
    """Keep min/max peaks from the actual audio without loading the whole file."""
    bins = min(900, frames)
    low = np.full(bins, np.inf, dtype=np.float32)
    high = np.full(bins, -np.inf, dtype=np.float32)
    offset = 0
    try:
        with sf.SoundFile(path) as handle:
            for block in handle.blocks(blocksize=65536, dtype="float32", always_2d=True):
                wave = block.mean(axis=1)
                if not np.isfinite(wave).all():
                    raise UploadError("This audio contains invalid sample values.")
                indexes = np.arange(offset, offset + len(wave), dtype=np.int64) * bins // frames
                indexes = np.minimum(indexes, bins - 1)
                np.minimum.at(low, indexes, wave)
                np.maximum.at(high, indexes, wave)
                offset += len(wave)
    except (OSError, RuntimeError) as exc:
        raise UploadError("The audio could not be read. Try exporting it again.") from exc
    if not offset:
        raise UploadError("This file does not contain playable audio.")
    present = np.isfinite(low)
    return np.column_stack((np.where(present, low, 0), np.where(present, high, 0))).round(4).tolist()


def json_attribute(value):
    return escape(json.dumps(value, allow_nan=False, separators=(",", ":")), quote=True)


def status_line(message="", state="idle"):
    semantics = 'role="alert"' if state == "error" else 'role="status" aria-live="polite"'
    return f'<div class="lab-status {state}" {semantics}>{escape(message)}</div>'


def window_title(title, tone="", icon="▦"):
    return (f'<div class="window-title {tone}"><span class="window-icon" aria-hidden="true">{icon}</span>'
            f'<h2>{escape(title)}</h2></div>')


def chart_markup(kind, title, payload):
    span = ("<p class='chart-key'><b>◆</b> Used for the track score <b class='key-dash'>- -</b> "
            "Selected model’s validation threshold</p>" if kind == "timeline" else "")
    return (f'<div class="chart-view" data-kind="{kind}" data-chart="{json_attribute(payload)}">'
            f'<canvas tabindex="0" role="img" aria-label="{escape(title, quote=True)}"></canvas>'
            '<div class="chart-tooltip" aria-hidden="true"></div></div>' + span)


def mel_image(mel, first, total, end):
    real_frames = min(mel.shape[1], round((end - first) * 100) + 1)
    mag = np.flip(np.clip((mel[:, :real_frames] + 80) / 80, 0, 1), axis=0)
    pixels = np.uint8(MEL_COLORS(mag)[..., :3] * 255)
    with BytesIO() as buffer:
        Image.fromarray(pixels).save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return {"duration": total, "start": first, "end": end, "bands": mel.shape[0],
            "image": f"data:image/png;base64,{encoded}"}


def model_record(name, score, threshold, classification):
    return {"id": name, "name": MODEL_LABELS[name], "color": MODEL_COLORS[name],
            "score": score, "threshold": threshold, "classification": classification}


def result_html(records, selected, training, example=None, paired_scores=None):
    active = next(record for record in records if record["id"] == selected)
    score = active["score"]
    threshold = active["threshold"]
    rows = []
    for record in records:
        name = escape(record["name"])
        pressed = str(record["id"] == selected).lower()
        if paired_scores:
            human_score, ai_score = paired_scores[record["id"]]
            rows.append(
                f'<button type="button" class="comparison-row paired-row" data-model="{record["id"]}" '
                f'aria-pressed="{pressed}" aria-label="{name}: Human {human_score:.3f}, AI {ai_score:.3f}">'
                f'<span>{name}</span><span class="compare-value">{human_score:.3f}</span>'
                f'<span class="compare-value">{ai_score:.3f}</span></button>'
            )
            continue
        row_threshold = record["threshold"] * 100
        row_score = record["score"] * 100
        rows.append(
            f'<button type="button" class="comparison-row" data-model="{record["id"]}" aria-pressed="{pressed}">'
            f'<span>{name}</span><span class="compare-value">{record["score"]:.3f}</span>'
            f'<span class="comparison-bar" title="Validation threshold {record["threshold"]:.3f}">'
            f'<i style="--score:{row_score:.5f}%;--model-color:{record["color"]}"></i>'
            f'<b style="--threshold:{row_threshold:.5f}%"></b></span></button>'
        )
    label_tone = "generated" if active["classification"] == "AI-generated" else "human"
    comparison = ""
    if paired_scores:
        comparison = ('<section class="comparison"><h3>Compare example scores</h3>'
                      '<div class="paired-head"><span>Model</span><span>Human</span><span>AI</span></div>'
                      + "".join(rows) + "</section>")
    elif len(rows) > 1:
        comparison = ('<section class="comparison"><h3>Model comparison</h3>'
                      '<p>Select a model to inspect its score and threshold.</p>' + "".join(rows) + "</section>")
    example_label = f'<p class="example-label">Example result · {escape(example)}</p>' if example else ""
    example_hint = '<p>Upload a track to run your own analysis.</p>' if example else ""
    return f"""
<div class="score-result" data-training="{training}" data-selected="{selected}" data-records="{json_attribute(records)}">
  <div class="score-readout" aria-live="polite">
    {example_label}
    <span class="score-caption">AI-generation score</span>
    <div class="score-main"><strong class="score-number">{score:.3f}</strong>
      <span class="result-chip {label_tone}">{escape(active["classification"])}</span></div>
    <div class="score-meter" style="--score:{score*100:.5f}%;--threshold:{threshold*100:.5f}%"
         aria-hidden="true"><span class="score-fill"></span><i class="score-tick"></i></div>
    <div class="meter-axis" aria-hidden="true"><span>0.00</span><span>0.50</span><span>1.00</span></div>
    <dl class="score-details">
      <div><dt>Model</dt><dd data-model-name>{escape(active["name"])}</dd></div>
      <div><dt>Validation threshold</dt><dd data-threshold>{threshold:.6f}</dd></div>
      <div><dt>Training version</dt><dd>{TRAINING_LABELS[training]}</dd></div>
    </dl>
    <p class="score-note">A research score. It is not a calibrated probability.</p>
    {example_hint}
  </div>
  {comparison}
</div>"""


def unavailable(message):
    return f'<p class="plot-empty">{escape(message)}</p>'


def segment_chart(records, chosen, duration, windows, scores_by_model):
    series = [{"id": row["id"], "name": SHORT_LABELS[row["id"]], "color": row["color"],
               "threshold": row["threshold"], "scores": scores_by_model[row["id"]]} for row in records]
    return chart_markup("timeline", "Segment AI-generation scores with validation threshold",
                        {"duration": duration, "windows": windows, "series": series, "active": chosen})


EMPTY_WAVE = unavailable("Upload a track to see its waveform.")
EMPTY_MEL = unavailable("Analyze a track to see its log-Mel spectrogram.")
EMPTY_TIMELINE = unavailable("Analyze a track to see scores over time.")
TRAINING_LABELS = {"original": "Original Training", "matched": "Matched Audio Training"}
TRAINING_DETAILS = {
    "original": '<p class="format-line">Original audio pipeline</p>',
    "matched": '<p class="format-line">16 kHz mono · 7 kHz low-pass · 64 kbps MP3 round trip</p>',
}
EXAMPLE_LABELS = {"human": "Human", "ai": "AI"}


def build_app(detectors, legacy_predict, root):
    import gradio as gr

    start_version = "matched" if "matched" in detectors else "original"
    examples = load_examples(root, detectors)
    initial_example = next(iter(examples), None)

    def model_choices(training):
        return [(SHORT_LABELS[name], name) for name in detectors[training].available]

    def default_model(training):
        models = detectors[training].available
        return "frozen_ast" if training == "matched" and "frozen_ast" in models else next(iter(models))

    def play_example(key):
        if key not in examples:
            return ""
        clip = examples[key]
        if not clip.audio:
            return '<p class="example-source">Restore the Pilot test audio to listen to this example.</p>'
        return (f'<p class="example-title">{escape(clip.title)}</p>'
                f'<audio controls preload="metadata" aria-label="{EXAMPLE_LABELS[key]} example audio" src="{clip.audio}"></audio>'
                f'<p class="example-source">{escape(clip.source)} · {clip.source_offset:.2f}–'
                f'{clip.source_offset + clip.duration:.2f} s of source audio</p>')

    def example_view(training, model, key):
        if key not in examples:
            return EMPTY_SCORE, EMPTY_WAVE, EMPTY_MEL, EMPTY_TIMELINE
        clip = examples[key]
        archived = clip.results.get(training, {})
        wave = (chart_markup("wave", "Example waveform by clip time", {"duration": clip.duration, "peaks": clip.peaks})
                if clip.audio else EMPTY_WAVE)
        if model not in archived:
            return EMPTY_SCORE, wave, EMPTY_MEL, EMPTY_TIMELINE
        records = [model_record(name, row["score"], row["threshold"], row["classification"])
                   for name, row in archived.items()]
        paired = None
        if all(key in examples for key in EXAMPLE_LABELS):
            human = examples["human"].results.get(training, {})
            ai = examples["ai"].results.get(training, {})
            if all(name in human and name in ai for name in archived):
                paired = {name: (human[name]["score"], ai[name]["score"]) for name in archived}
        summary = result_html(records, model, training, example=f"{EXAMPLE_LABELS[key]} · {clip.track_id}",
                              paired_scores=paired)
        if training not in clip.mel:
            return summary, wave, EMPTY_MEL, EMPTY_TIMELINE
        mel = chart_markup("mel", "Example log-Mel spectrogram by clip time",
                           mel_image(clip.mel[training], 0, clip.duration, clip.duration))
        mel += '<p class="chart-key">Model input · Time relative to listening excerpt</p>'
        timeline = segment_chart(records, model, clip.duration, [[0, clip.duration, True]],
                                 {row["id"]: [row["score"]] for row in records})
        timeline += '<p class="chart-key">One evaluation window covers the full example clip.</p>'
        return summary, wave, mel, timeline

    def change_training(training, model, path, key):
        available = detectors[training].available
        chosen = model if model in available else default_model(training)
        summary, wave, mel, timeline = (EMPTY_SCORE, gr.skip(), EMPTY_MEL, EMPTY_TIMELINE) if path else example_view(
            training, chosen, key)
        return (gr.update(choices=model_choices(training), value=chosen), TRAINING_DETAILS[training],
                summary, wave, mel, timeline, status_line())

    def change_model(training, model, path, key):
        return (gr.skip(),) * 4 if path else example_view(training, model, key)

    def change_example(key, training, model, path):
        return (gr.skip(),) * 5 if path else (play_example(key), *example_view(training, model, key))

    def show_example_player(path, key):
        return gr.update(visible=bool(examples) and not path), "" if path else play_example(key)

    def preview(path, training=start_version, chosen=None, key=initial_example):
        if not path:
            summary, wave, mel, timeline = example_view(training, chosen or default_model(training), key)
            return "", wave, summary, mel, timeline, status_line(), gr.update(interactive=False)
        try:
            info = inspect_audio(path)
            waveform = chart_markup("wave", "Audio waveform by track time",
                                    {"duration": info.duration, "peaks": waveform_preview(path, info.frames)})
        except UploadError as exc:
            return "", EMPTY_WAVE, EMPTY_SCORE, EMPTY_MEL, EMPTY_TIMELINE, status_line(str(exc), "error"), gr.update(interactive=False)
        minutes, tenths = divmod(round(info.duration * 10), 600)
        file_meta = (f'<div class="audio-file"><strong>{escape(Path(path).name)}</strong>'
                     f'<span>{minutes:02d}:{tenths/10:04.1f} · {info.samplerate/1000:g} kHz</span></div>')
        return file_meta, waveform, EMPTY_SCORE, EMPTY_MEL, EMPTY_TIMELINE, status_line(), gr.update(interactive=True)

    def analyze_audio(path, chosen, compare, training):
        yield (EMPTY_SCORE, EMPTY_MEL, EMPTY_TIMELINE, status_line("Analyzing track…", "busy"),
               *(gr.update(interactive=False) for _ in range(5)))
        try:
            info = inspect_audio(path)
            detector = detectors.get(training)
            if detector is None:
                raise UploadError("Select an available training version.")
            if chosen not in detector.available:
                raise UploadError("Select an available model.")
            names = list(detector.available) if compare else [chosen]
            table, timeline, mel = detector.infer(path, names)
            records = [
                model_record(row["Model"], row["AI-generation score"], row["Validation threshold"], row["Classification"])
                for row in table.to_dict("records")
            ]
            windows = timeline[["start_seconds", "end_seconds", "used_for_classification"]].values.tolist()
            first, end, _ = windows[0]
            spec = chart_markup("mel", "Log-Mel power from the first displayed analysis window",
                                mel_image(mel, first, info.duration, end))
            spec += f'<p class="chart-key">{first:.2f}–{end:.2f} s · First displayed window · Log power</p>'
            scores = segment_chart(records, chosen, info.duration, windows,
                                   {name: timeline[name].tolist() for name in names})
            result = (result_html(records, chosen, training), spec, scores, status_line("Analysis complete."))
        except UploadError as exc:
            result = (EMPTY_SCORE, EMPTY_MEL, EMPTY_TIMELINE, status_line(str(exc), "error"))
        except Exception:
            logging.exception("Audio analysis failed")
            result = (EMPTY_SCORE, EMPTY_MEL, EMPTY_TIMELINE,
                      status_line("Analysis could not finish. Try another audio file or select one model.", "error"))
        yield (*result, *(gr.update(interactive=True) for _ in range(5)))

    initial_summary, initial_wave, initial_mel, initial_timeline = example_view(
        start_version, default_model(start_version), initial_example)
    html_block = partial(gr.HTML, padding=False, container=False)
    theme = gr.themes.Base(font=["Segoe UI", "Arial", "sans-serif"], font_mono=["Consolas", "monospace"])
    with gr.Blocks(title="Human or Machine?", theme=theme,
                   css=(ASSETS / "lab.css").read_text(encoding="utf-8"),
                   js=(ASSETS / "charts.js").read_text(encoding="utf-8"), analytics_enabled=False) as app:
        html_block(BRAND, elem_id="lab-top")
        with gr.Tabs(elem_id="lab-tabs"):
            with gr.Tab("Detector", id="detector"):
                html_block(HERO, elem_id="lab-intro")
                with gr.Row(elem_id="detector-workspace"):
                    with gr.Column(scale=11, min_width=0, elem_id="import-panel", elem_classes=["lab-window"]):
                        html_block(window_title("Import audio", "pink", "♫"))
                        with gr.Group(elem_classes=["panel-content"]):
                            example_choice = gr.Radio([(EXAMPLE_LABELS[key], key) for key in examples],
                                                      value=initial_example, label="Listen to an example",
                                                      container=False, visible=bool(examples), elem_id="example-choice")
                            player = html_block(play_example(initial_example), elem_id="example-player")
                            source = gr.Audio(sources=["upload"], type="filepath", label="Upload and play audio",
                                              show_label=False, container=False, min_width=0,
                                              show_download_button=False, show_share_button=False,
                                              elem_id="audio-source", waveform_options=gr.WaveformOptions(
                                                  waveform_color="#97BAC9", waveform_progress_color="#852f9e"))
                            metadata = html_block("", elem_id="file-details")
                            html_block('<p class="format-line">MP3 <span>·</span> WAV <span>·</span> FLAC</p>')
                            html_block('<p class="field-caption">Training version</p>')
                            version = gr.Dropdown([(TRAINING_LABELS[key], key) for key in detectors],
                                                  value=start_version, label="Training version",
                                                  container=False, elem_id="training-select")
                            treatment = html_block(TRAINING_DETAILS[start_version])
                            html_block('<p class="field-caption">Classification model</p>')
                            with gr.Row(elem_id="model-options"):
                                selected = gr.Dropdown(model_choices(start_version),
                                                       value=default_model(start_version), label="Model", container=False, scale=3,
                                                       min_width=0, elem_id="model-select")
                                compare = gr.Checkbox(label="Compare all models", value=False, container=False,
                                                      scale=2, min_width=0, elem_id="compare-models")
                            analyze = gr.Button("Analyze Music", variant="primary", interactive=False, elem_id="run-analysis")
                            status = html_block(status_line(), elem_id="upload-status")
                    with gr.Column(scale=9, min_width=0, elem_id="result-panel", elem_classes=["lab-window"]):
                        html_block(window_title("Detection result", "blue", "▦"))
                        with gr.Group(elem_classes=["panel-content"]):
                            summary = html_block(initial_summary, elem_id="result-summary")

                html_block('<h2 class="section-title">Audio analysis</h2>')
                with gr.Column(elem_id="analysis-workspace", elem_classes=["lab-window"]):
                    html_block(window_title("Track waveform", "cream", "∿"))
                    waveform = html_block(initial_wave, elem_classes=["lab-chart"])
                with gr.Row(elem_id="analysis-grid"):
                    with gr.Column(min_width=0, elem_classes=["lab-window"]):
                        html_block(window_title("Log-Mel spectrogram", "lavender", "▥"))
                        spectrogram = html_block(initial_mel, elem_classes=["lab-chart"])
                    with gr.Column(min_width=0, elem_classes=["lab-window"]):
                        html_block(window_title("Segment scores", "blue", "▤"))
                        timeline_chart = html_block(initial_timeline, elem_classes=["lab-chart"])
                html_block('<p class="scope-note">Research prototype. A detection result cannot establish who created a track.</p>')

            with gr.Tab("Research", id="research"):
                html_block(research_page(root))
            with gr.Tab("About", id="about"):
                html_block(about_page(root))

        views = [summary, waveform, spectrogram, timeline_chart]
        upload_event = source.change(preview, [source, version, selected, example_choice],
                                     [metadata, waveform, summary, spectrogram, timeline_chart, status, analyze],
                                     show_progress="hidden", api_name="inspect_track")
        upload_event.then(show_example_player, [source, example_choice], [example_choice, player],
                          show_progress="hidden", api_name=False)
        version.change(change_training, [version, selected, source, example_choice],
                       [selected, treatment, *views, status],
                       show_progress="hidden", api_name=False)
        selected.input(change_model, [version, selected, source, example_choice], views,
                       show_progress="hidden", api_name=False)
        example_choice.input(change_example, [example_choice, version, selected, source], [player, *views],
                             show_progress="hidden", api_name=False)
        analyze.click(analyze_audio, [source, selected, compare, version],
                      [summary, spectrogram, timeline_chart, status, analyze, source, version, selected, compare],
                      show_progress="hidden", api_name="analyze_track")

        # Keep the original interface contract for gradio_client users.
        previous_button = gr.Button(visible=False)
        previous_model = gr.Dropdown(list(detectors["original"].available), value=default_model("original"),
                                     label="Trained model", visible=False)
        previous_compare = gr.Checkbox(label="Compare all available models", visible=False)
        previous_button.click(
            legacy_predict, [source, previous_model, previous_compare],
            [gr.Dataframe(label="Track results", visible=False),
             gr.Plot(label="Mel-spectrogram", visible=False), gr.Plot(label="Segment scores", visible=False)],
            api_name="analyze",
        )
    return app
