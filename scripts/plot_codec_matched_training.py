"""Verify and plot the saved four-way codec-matched comparison."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd

from music_detector.metrics import metrics, threshold_for

MODELS = {"mfcc": "MFCC + LR", "cnn": "Log-Mel CNN",
          "frozen_ast": "Frozen AST + LR", "tuned_ast": "Fine-tuned AST"}
CONDITIONS = [
    ("original", "original", "#a3b4c1", "Original → Original"),
    ("original", "matched", "#a04625", "Original → Matched"),
    ("matched", "original", "#82759d", "Matched → Original"),
    ("matched", "matched", "#17687d", "Matched → Matched"),
]
METRICS = [("roc_auc", "ROC-AUC"), ("f1", "AI-class F1"), ("precision", "AI precision"),
           ("recall", "AI recall"), ("false_positive_rate", "Human false positive rate")]


def read_scores(path, model):
    frame = pd.read_csv(path, float_precision="round_trip")
    if model in {"cnn", "tuned_ast"}:
        frame["score"] = frame.score.astype(np.float32)
    return frame


def verify_rows(run, comparison, manifest, models):
    keys = ["track_id", "label", "generator", "dataset_source", "group_id", "split"]
    for model in models:
        saved = json.loads((run / "checkpoints" / f"{model}.json").read_text(encoding="utf-8"))
        assert (run / "checkpoints" / saved["checkpoint"]).is_file()
        valid = read_scores(run / "predictions" / f"{model}_matched_validation.csv", model)
        assert valid[keys].equals(manifest.loc[manifest.split.eq("validation"), keys].reset_index(drop=True))
        assert threshold_for(valid) == saved["threshold"], model
        for test in ("original", "matched"):
            frame = read_scores(run / "predictions" / f"{model}_test_{test}.csv", model)
            assert frame[keys].equals(manifest.loc[manifest.split.eq("test"), keys].reset_index(drop=True))
            row = comparison.loc[(model, "matched", test)]
            actual = metrics(frame, saved["threshold"])
            assert np.array_equal(frame.prediction, frame.score.ge(saved["threshold"]).astype(int))
            for field in ["threshold", "tn", "fp", "fn", "tp", *(metric for metric, _ in METRICS)]:
                assert np.isclose(row[field], actual[field], atol=1e-12, rtol=0), (model, test, field)


def save(fig, path):
    for extension in ("pdf", "png"):
        fig.savefig(path.with_suffix(f".{extension}"), dpi=280, facecolor="white")
    plt.close(fig)


def plot_performance(comparison, models, out):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), sharey=True)
    positions = np.arange(len(models))
    for axis, (metric, title) in zip(axes.flat, METRICS, strict=False):
        for offset, (trained, tested, color, label) in zip((-.30, -.10, .10, .30), CONDITIONS, strict=True):
            values = [comparison.loc[(model, trained, tested), metric] for model in models]
            axis.bar(positions + offset, values, width=.18, color=color, label=label, zorder=3)
        axis.set(ylim=(0, 1.04), yticks=[0, .25, .5, .75, 1.0], xticks=positions)
        axis.set_xticklabels([MODELS[model].replace(" AST", "\nAST") for model in models], fontsize=8)
        axis.set_title(title, loc="left", fontweight="bold", fontsize=11)
        axis.grid(axis="y", color="#dce3eb", linewidth=.7, zorder=0)
        axis.tick_params(axis="x", length=0)
    legend_axis = axes.flat[-1]
    legend_axis.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    legend_axis.legend(handles, labels, loc="center", frameon=False, fontsize=10, title="Training audio → Test audio")
    fig.suptitle("Pilot performance before and after training on matched audio", x=.055, ha="left",
                 fontsize=16, fontweight="bold")
    fig.text(.055, .915, "207 held-out tracks · Original or matched validation thresholds, according to training audio",
             fontsize=10, color="#45546a")
    fig.subplots_adjust(left=.055, right=.98, top=.85, bottom=.10, wspace=.25, hspace=.6)
    save(fig, out / "four_way_performance")


def plot_confusions(comparison, models, out):
    fig, axes = plt.subplots(len(models), len(CONDITIONS), figsize=(9.8, 2.1 * len(models) + .9),
                             squeeze=False)
    spectra = plt.get_cmap("Blues")
    norm = Normalize(vmin=0, vmax=104)
    for row, model in enumerate(models):
        for col, (train, test, _, title) in enumerate(CONDITIONS):
            axis = axes[row, col]
            result = comparison.loc[(model, train, test)]
            counts = np.array([[result.tn, result.fp], [result.fn, result.tp]], dtype=int)
            axis.imshow(counts, cmap=spectra, norm=norm)
            for i, j in np.ndindex(2, 2):
                cell = int(counts[i, j])
                axis.text(j, i, str(cell), ha="center", va="center", fontweight="bold",
                          color="white" if cell > 60 else "#202838", fontsize=11)
            axis.set_xticks([0, 1], ["Human", "AI"] if row == len(models) - 1 else ["", ""])
            axis.set_yticks([0, 1], ["Human", "AI"] if col == 0 else ["", ""])
            axis.tick_params(length=0, labelsize=8)
            for spine in axis.spines.values():
                spine.set_visible(False)
            if row == 0:
                axis.set_title(title, fontweight="bold", fontsize=9)
            if col == 0:
                axis.set_ylabel(MODELS[model], fontweight="bold", fontsize=9, labelpad=10)
    fig.suptitle("Pilot test confusion matrices", x=.075, ha="left", fontweight="bold", fontsize=16)
    fig.text(.075, .928, "Rows are true classes · Columns are predicted classes · AI is positive",
             fontsize=10, color="#45546a")
    fig.subplots_adjust(left=.12, right=.96, top=.87, bottom=.065, hspace=.2, wspace=.26)
    save(fig, out / "four_way_confusion_matrices")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("results/codec_matched_training_pilot"))
    parser.add_argument("--manifest", type=Path, default=Path("data/research/manifest.csv"))
    args = parser.parse_args()
    run = json.loads((args.run / "run.json").read_text(encoding="utf-8"))
    models = run["models_completed"]
    comparison = pd.read_csv(args.run / "four_way_comparison.csv", float_precision="round_trip")
    comparison = comparison.set_index(["model", "train_audio", "test_audio"], verify_integrity=True)
    manifest = pd.read_csv(args.manifest, keep_default_na=False)
    verify_rows(args.run, comparison, manifest, models)

    rows = []
    for model in models:
        before = comparison.loc[(model, "original", "matched")]
        after = comparison.loc[(model, "matched", "matched")]
        rows.append(dict(model=model, **{name: float(after[name] - before[name]) for name, _ in METRICS},
                         **{name: int(after[name] - before[name]) for name in ("tn", "fp", "fn", "tp")}))
    pd.DataFrame(rows).to_csv(args.run / "matched_test_retraining_delta.csv", index=False)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlecolor": "#202838", "axes.edgecolor": "#8792a3",
                         "text.color": "#202838", "xtick.color": "#202838", "ytick.color": "#202838"})
    out = args.run / "figures"
    out.mkdir(exist_ok=True)
    plot_performance(comparison, models, out)
    plot_confusions(comparison, models, out)
    print(f"Verified {len(models) * 2} new test prediction files and {len(models)} validation thresholds.")


if __name__ == "__main__":
    main()
