"""Read existing experiment artifacts for the lab's research and about tabs."""
import base64
from html import escape
from pathlib import Path
import subprocess
from urllib.parse import urlparse

import pandas as pd

DISPLAY = {"human": "Human", "suno": "Suno", "udio": "Udio", "mfcc": "MFCC + LR",
           "cnn": "Log-Mel CNN", "metadata": "Metadata-only LR",
           "frozen_ast": "Frozen AST + LR", "tuned_ast": "Fine-tuned AST"}
DATASETS = [
    ("FMA", "FMA Small", "Human", "https://github.com/mdeff/fma"),
    ("SONICS", "SONICS", "AI · Suno and Udio", "https://proceedings.iclr.cc/paper_files/paper/2025/hash/36e2967f87c3362e37cf988781a887ad-Abstract-Conference.html"),
    ("FakeMusicCaps", "FakeMusicCaps", "AI · five generators", "https://doi.org/10.5281/zenodo.15063698"),
]
MODEL_INFO = [
    ("MFCC + LR", "52 acoustic summary features → standardized logistic regression."),
    ("Log-Mel CNN", "64-band log-Mel input → four convolution blocks → one detection score."),
    ("Frozen AST + LR", "Fixed AudioSet AST → 768-dimensional embedding → logistic regression."),
    ("Fine-tuned AST", "AudioSet AST → update the last encoder block and binary head."),
]


def csv_file(root, path):
    source = root / path
    return pd.read_csv(source, float_precision="round_trip") if source.is_file() else pd.DataFrame()


def study_table(headers, rows, label):
    heading = "".join(f"<th scope='col'>{escape(name)}</th>" for name in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in row) + "</tr>" for row in rows)
    return (f'<table class="study-table" aria-label="{escape(label, quote=True)}">'
            f"<thead><tr>{heading}</tr></thead><tbody>{body}</tbody></table>")


def research_panel(title, content, tone="cream"):
    return (f'<section class="lab-window study-panel"><div class="window-title {tone}">'
            f'<span class="window-icon" aria-hidden="true">▦</span><h2>{escape(title)}</h2></div>'
            f'<div class="study-content">{content}</div></section>')


def study_image(root, paths, alt, caption):
    for name in paths:
        path = root / name
        if path.is_file():
            encoded = base64.b64encode(path.read_bytes()).decode("ascii")
            return (f'<figure class="study-figure"><img loading="lazy" decoding="async" '
                    f'src="data:image/png;base64,{encoded}" alt="{escape(alt, quote=True)}">'
                    f"<figcaption>{escape(caption)}</figcaption></figure>")
    return ""


def performance_rows(pilot, expanded):
    if pilot.empty or expanded.empty:
        return []
    ordered = ["mfcc", "cnn", "frozen_ast", "tuned_ast", "metadata"]
    heads = [pilot.set_index("model"), expanded.set_index("model")]
    return [[DISPLAY[name], *[f"{head.at[name, 'roc_auc']:.3f} / {head.at[name, 'f1']:.3f}" for head in heads]]
            for name in ordered if all(name in head.index for head in heads)]


def model_list():
    return '<dl class="study-definitions">' + "".join(
        f"<div><dt>{escape(name)}</dt><dd>{escape(detail)}</dd></div>" for name, detail in MODEL_INFO) + "</dl>"


def codec_comparison(root):
    results = "results/codec_matched_training_pilot"
    comparison = csv_file(root, f"{results}/four_way_comparison.csv")
    if comparison.empty:
        return "<p>The saved four-way comparison CSV is unavailable.</p>"
    panels = []
    for train in ("original", "matched"):
        for test in ("original", "matched"):
            direction = f"{train.title()} → {test.title()}"
            rows = comparison.loc[comparison.train_audio.eq(train) & comparison.test_audio.eq(test)]
            table = study_table(
                ["Model", "ROC-AUC", "F1", "FPR"],
                [(DISPLAY[row.model], f"{row.roc_auc:.3f}", f"{row.f1:.3f}", f"{row.false_positive_rate:.3f}")
                 for row in rows.itertuples(index=False)],
                direction,
            )
            panels.append(f"<section><h3>{direction}</h3>{table}</section>")
    return (
        "<p>All four conditions use the same 207 held-out Pilot tracks. Each training version uses its own "
        "validation threshold for both test conditions. FPR is the fraction of human tracks flagged as AI-generated.</p>"
        '<div class="study-columns codec-comparison">' + "".join(panels) + "</div>"
        "<p>Matched audio uses 16 kHz mono, a 7 kHz low-pass filter, and a 64 kbps MP3 round trip. "
        "The treatment controls these properties while prior encoding history and dataset source remain confounded.</p>"
    )


def research_page(root):
    pilot = csv_file(root, "results/pilot/metrics/performance.csv")
    expanded = csv_file(root, "results/standard/metrics/performance.csv")
    distribution = csv_file(root, "results/standard/figures/dataset_distribution.csv")
    pilot_distribution = csv_file(root, "results/pilot/figures/dataset_distribution.csv")
    cross = csv_file(root, "results/standard/metrics/cross_generator.csv")
    robust = csv_file(root, "results/pilot/metrics/robustness.csv")

    titles = []
    summary = performance_rows(pilot, expanded)
    if summary and "metadata" in pilot.model.values:
        value = pilot.loc[pilot.model.eq("metadata"), "roc_auc"].iloc[0]
        titles.append(("Source-bias control", f"{value:.3f}", "Metadata-only ROC-AUC in the Pilot. The dataset source is strongly coupled to the label."))

    cross_rows = []
    if not cross.empty:
        for train, test in [("suno", "udio"), ("udio", "suno")]:
            chosen = cross.loc[cross.model.eq("frozen_ast") & cross.scenario.eq(train) & cross.test_generator.eq(test)]
            if len(chosen) == 1:
                row = chosen.iloc[0]
                cross_rows.append((f"{DISPLAY[train]} → {DISPLAY[test]}", f"{row.roc_auc:.6f}",
                                   f"{row.f1:.3f}", f"{row.threshold:.4f}"))
    if len(cross_rows) == 2:
        titles.append(("Generator transfer", f"{cross_rows[0][2]} ↔ {cross_rows[1][2]}",
                       "Expanded Frozen AST F1 for Suno → Udio and Udio → Suno, respectively."))

    duration_rows = []
    if not robust.empty:
        conditions = [("clean", 0, "Clean 10 s"), ("duration", 1, "Center crop to 1 s"),
                      ("mp3", 64, "MP3 at 64 kbps"), ("noise", 5, "White noise at 5 dB SNR")]
        for condition, level, label in conditions:
            chosen = robust.loc[robust.model.eq("cnn") & robust.condition.eq(condition) & robust.level.eq(level)]
            if len(chosen) == 1:
                row = chosen.iloc[0]
                duration_rows.append((label, f"{row.roc_auc:.3f}", f"{row.f1:.3f}", f"{row.threshold:.6f}"))
    cropped = next((row for row in duration_rows if row[0] == "Center crop to 1 s"), None)
    if cropped:
        titles.append(("Threshold transfer", f"{cropped[1]} / {cropped[2]}",
                       "Pilot CNN ROC-AUC / F1 after a 1 s crop, using the original threshold."))

    finding_grid = '<div class="study-findings">' + "".join(
        f'<section><h2>{escape(topic)}</h2><strong>{escape(value)}</strong><p>{escape(detail)}</p></section>'
        for topic, value, detail in titles) + "</div>"

    if distribution.empty or pilot_distribution.empty:
        composition = "<p>Dataset distribution CSVs are unavailable. Restore the archived results to view the counts.</p>"
    else:
        counts = [data.groupby("dataset_source").tracks.sum() for data in (pilot_distribution, distribution)]
        rows = [(name, role, *[f"{series.get(key, 0):,}" for series in counts]) for key, name, role, _ in DATASETS]
        composition = study_table(["Dataset", "Role", "Pilot", "Expanded"], rows, "Dataset composition")
        composition += "<p>Splits were assigned before segmentation using track and source groups. All Pilot tracks were reused in the Expanded sample.</p>"

    scores = (study_table(["Model", "Pilot AUC / F1", "Expanded AUC / F1"], summary, "Clean test performance")
              if summary else "<p>Performance CSVs are unavailable.</p>")
    generalization = (study_table(["Direction", "ROC-AUC", "F1", "Threshold"], cross_rows, "Expanded Frozen AST transfer")
                      if cross_rows else "<p>Cross-generator CSV is unavailable.</p>")
    generalization += study_image(
        root, ["docs/figures/frozen-ast-cross-generator.png", "results/standard/figures/cross_generator.png"],
        "Frozen AST performance for the two held-out Suno and Udio directions",
        "Direction changes F1 at thresholds selected on the training generator’s validation data.",
    )

    duration = (study_table(["Pilot CNN", "ROC-AUC", "F1", "Threshold"], duration_rows, "Temporal robustness")
                if duration_rows else "<p>Pilot robustness CSV is unavailable.</p>")
    duration += study_image(root, ["docs/figures/cnn-score-distributions.png", "../cnn-score-distributions.png",
                                  "results/pilot/figures/robustness_duration.png"],
                            "Pilot CNN score distributions or metrics by audio duration",
                            "The 1 s crop preserves the ranking while lowering scores below the operating threshold.")

    return ('<div class="study-page"><header class="study-heading"><h1>Research</h1>'
            '<p>Saved track-level results for the Pilot, Expanded, and codec-matched experiments.</p></header>'
            f"{finding_grid}"
            + research_panel("Codec-matched training and test comparison", codec_comparison(root), "lavender")
            + "<div class='study-columns'>"
            + research_panel("Dataset composition", composition, "pink")
            + research_panel("Model architectures", model_list(), "blue")
            + "</div>"
            + research_panel("Clean test performance", scores, "lavender")
            + "<div class='study-columns'>"
            + research_panel("Cross-generator generalization", generalization, "blue")
            + research_panel("Robustness and threshold transfer", duration, "pink")
            + "</div></div>")


def repository_link(root):
    try:
        git = subprocess.run(["git", "config", "--get", "remote.origin.url"], cwd=root,
                             capture_output=True, text=True, timeout=3)
        url = git.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        url = ""
    if url.startswith("git@github.com:"):
        url = "https://github.com/" + url.removeprefix("git@github.com:")
    parsed = urlparse(url)
    if parsed.scheme == "https" and parsed.netloc == "github.com" and parsed.path.count("/") >= 2:
        clean = "https://github.com" + parsed.path.removesuffix(".git")
        return f'<a href="{escape(clean, quote=True)}">Open the project repository on GitHub</a>'
    return "This project currently uses a local Git repository. A GitHub remote has not been configured."


def about_page(root):
    datasets = "".join(f'<li><a href="{escape(url, quote=True)}">{escape(title)}</a> · {escape(role)}</li>'
                       for _, title, role, url in DATASETS)
    limitations = """
<ul class="limitation-list">
  <li><b>Dataset-source confounding.</b> Human and AI tracks come from different corpora. Recording and encoding attributes can act as shortcuts.</li>
  <li><b>Generator transfer.</b> Detection performance can change sharply on a generator absent from training.</li>
  <li><b>Threshold transfer.</b> A validation threshold can fail on shortened, filtered, or newly encoded audio even when ranking stays strong.</li>
  <li><b>Authorship.</b> The AI-generation score is uncalibrated. Results cannot establish who created a piece of music.</li>
</ul>"""
    references = """
<ul class="reference-list">
 <li><a href="https://archives.ismir.net/ismir2017/paper/000075.pdf">FMA · Defferrard et al., ISMIR 2017</a></li>
 <li><a href="https://arxiv.org/abs/2408.14080">SONICS · Rahman et al., ICLR 2025</a></li>
 <li><a href="https://doi.org/10.3390/jimaging11070242">FakeMusicCaps · Comanducci, Bestagini &amp; Tubaro, 2025</a></li>
 <li><a href="https://www.isca-archive.org/interspeech_2021/gong21b_interspeech.html">AST · Gong, Chung &amp; Glass, Interspeech 2021</a></li>
 <li><a href="https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593/tree/f826b80d28226b62986cc218e5cec390b1096902">Pinned AudioSet AST checkpoint</a></li>
 <li><a href="https://ieeexplore.ieee.org/document/10890655/">AI-Generated Music Detection and its Challenges · Afchar et al., ICASSP 2025</a></li>
</ul>"""
    model_card = root / "docs/model_card.md"
    if model_card.is_file():
        sections = model_card.read_text(encoding="utf-8").strip().split("\n\n")
        notes = "".join(f"<p>{escape(part)}</p>" for part in sections[1:] if not part.startswith("See "))
        limitations += f'<details class="model-card"><summary>Read the model card</summary>{notes}</details>'
    return ('<div class="study-page"><header class="study-heading"><h1>About the lab</h1>'
            '<p>Columbia University Deep Learning Final Project</p></header>'
            '<div class="study-columns">'
            + research_panel("Research objective",
                             "<p>Compare acoustic features, a convolutional network, and pretrained speech/audio representations "
                             "for AI-generated music detection. Evaluate behavior under source changes and audio transformations.</p>"
                             f"<h3>Datasets</h3><ul>{datasets}</ul>", "pink")
            + research_panel("Model architectures", model_list(), "blue")
            + "</div>"
            + research_panel("Known limitations", limitations, "lavender")
            + '<div class="study-columns">'
            + research_panel("References", references, "cream")
            + research_panel("Project repository", f"<p>{repository_link(root)}</p>", "blue")
            + "</div></div>")
